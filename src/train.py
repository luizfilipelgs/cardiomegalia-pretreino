import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchxrayvision as xrv
from sklearn.metrics import roc_auc_score, roc_curve

from src.models import IMAGENET_MEAN, IMAGENET_STD


def build_model(init):
    if init == "humana":
        model = xrv.models.DenseNet(weights="densenet121-res224-chex")
        model.op_threshs = None
    elif init == "imagenet":
        model = torchvision.models.densenet121(weights="IMAGENET1K_V1")
    else:
        raise ValueError(init)
    model.classifier = torch.nn.Linear(model.classifier.in_features, 1)
    return model


def normalize(x01, init):
    # x01: (N, 1, H, W) em [0, 1]
    if init == "humana":
        return (2 * x01 - 1) * 1024
    return (x01.repeat(1, 3, 1, 1) - IMAGENET_MEAN.to(x01.device)) / IMAGENET_STD.to(x01.device)


def augment(x01, aug, gen):
    """Rotação, zoom, brilho e contraste aleatórios por imagem, na GPU. Sem espelhamento."""
    n, dev = x01.shape[0], x01.device
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=gen, device="cpu").to(dev)
    ang = u(-aug["rotacao_graus"], aug["rotacao_graus"]) * math.pi / 180
    scale = u(*aug["zoom"])
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], 1),
                         torch.stack([sin, cos, torch.zeros_like(cos)], 1)], 1)
    grid = F.affine_grid(theta, x01.shape, align_corners=False)
    x = F.grid_sample(x01, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    brightness = u(1 - aug["brilho"], 1 + aug["brilho"]).view(n, 1, 1, 1)
    contrast = u(1 - aug["contraste"], 1 + aug["contraste"]).view(n, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * contrast + mean).mul(brightness).clamp(0, 1)


@torch.no_grad()
def predict_scores(model, images_u8, init, batch_size=64):
    model.eval()
    out = []
    for i in range(0, len(images_u8), batch_size):
        x = images_u8[i:i + batch_size].float().unsqueeze(1) / 255
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            out.append(model(normalize(x, init)).float().squeeze(1))
    return torch.cat(out)


def youden_threshold(labels, scores):
    fpr, tpr, thr = roc_curve(labels, scores)
    return float(thr[np.argmax(tpr - fpr)])


def threshold_metrics(labels, scores, thr):
    labels, pred = np.asarray(labels), np.asarray(scores) >= thr
    tp, tn = (pred & (labels == 1)).sum(), (~pred & (labels == 0)).sum()
    return {"acc": float((pred == labels).mean()), "sens": float(tp / (labels == 1).sum()),
            "espec": float(tn / (labels == 0).sum())}


def batch_indices(n, bs, gen):
    """Lotes embaralhados sem fim; reembaralha a cada volta pelos dados."""
    while True:
        perm = torch.randperm(n, generator=gen)
        if n % bs == 1:
            perm = perm[:-1]  # evita lote de 1 imagem na normalização em lote
        for i in range(0, len(perm), bs):
            yield perm[i:i + bs]


def train_run(init, train_x, train_y, val_x, val_y, cfg, seed, device, max_steps=None, log=print):
    """Treina a rede inteira por um orçamento de passos e devolve os pesos com a melhor AUC de validação."""
    t, aug = cfg["treino"], cfg["aumento"]
    max_steps = max_steps or t["max_passos"]
    eval_every = t["avaliar_a_cada_passos"]
    torch.manual_seed(seed)
    model = build_model(init).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=t["precisao_mista"] and device == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    yv = val_y.cpu().numpy()
    n, bs = len(train_x), t["batch_size"]

    best_auc, best_state, best_step, wait, curve = -1.0, None, 0, 0, []
    total, seen, t0 = 0.0, 0, time.time()
    model.train()
    for step, idx in enumerate(batch_indices(n, bs, gen), start=1):
        idx = idx.to(device)
        x = augment(train_x[idx].float().unsqueeze(1) / 255, aug, gen)
        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            loss = loss_fn(model(normalize(x, init)).squeeze(1), train_y[idx].float())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        total += loss.item() * len(idx)
        seen += len(idx)

        if step % eval_every and step != max_steps:
            continue
        train_loss = total / seen
        assert math.isfinite(train_loss), "perda de treino NaN/inf"
        logits = predict_scores(model, val_x, init)
        model.train()
        val_loss = loss_fn(logits, val_y.float()).item()
        val_auc = roc_auc_score(yv, logits.cpu().numpy())
        curve.append({"passo": step, "epoca": round(step * bs / n, 2), "perda_treino": train_loss,
                      "perda_val": val_loss, "auc_val": val_auc, "tempo_s": round(time.time() - t0, 1)})
        log(f"  passo {step:4d} (época {step * bs / n:6.1f}) | perda treino {train_loss:.4f} | "
            f"perda val {val_loss:.4f} | AUC val {val_auc:.4f}")
        total, seen = 0.0, 0

        if val_auc > best_auc:
            best_auc, best_step, wait = val_auc, step, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            wait += 1
        if wait >= t["paciencia"] or step >= max_steps:
            break

    model.load_state_dict(best_state)
    return model, best_step, step, curve
