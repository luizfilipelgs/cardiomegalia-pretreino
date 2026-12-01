import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.results import RESULTS, append_row, has_row, save_preds
from src.train import predict_scores, threshold_metrics, train_run, youden_threshold
from src.utils import PROCESSED, ROOT, git_commit, load_config, n_for_fraction, set_seed

parser = argparse.ArgumentParser()
parser.add_argument("--fumaca", action="store_true",
                    help="teste rápido: grava em results/fumaca/, sem tocar em runs.csv")
parser.add_argument("--passos", type=int, help="limite de passos (só para teste)")
parser.add_argument("--sementes", type=int, nargs="+")
parser.add_argument("--fracoes", type=float, nargs="+")
parser.add_argument("--inits", nargs="+")
args = parser.parse_args()

cfg = load_config()
exp = cfg["experimento"]
seeds = args.sementes if args.sementes is not None else exp["sementes"]
fractions = args.fracoes or exp["fracoes"]
inits = args.inits or exp["inicializacoes"]
if args.passos and not args.fumaca:
    sys.exit("--passos só pode ser usado com --fumaca")

out_dir = RESULTS / "fumaca" if args.fumaca else RESULTS
runs_csv = out_dir / "runs.csv"
curves_dir = out_dir / "curves"
preds_dir = out_dir / "preds"

commit = git_commit()
device = "cuda"
assert torch.cuda.is_available(), "E3 precisa da GPU"
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

splits = pd.read_csv(PROCESSED / "splits.csv", dtype={"image_id": str})
orders = pd.read_csv(PROCESSED / "ordem_treino.csv", dtype={"image_id": str})
cache = np.load(PROCESSED / f"cache_{cfg['dados']['imagem']}.npz")
row_of = {iid: i for i, iid in enumerate(cache["image_id"])}
images = torch.as_tensor(cache["imagens"]).to(device)
label_of = splits.set_index("image_id")["rotulo"]

def tensors(ids):
    idx = torch.as_tensor([row_of[i] for i in ids], device=device)
    return images[idx], torch.as_tensor(label_of[ids].to_numpy(), device=device)

val_ids = splits.loc[splits["conjunto"] == "validacao", "image_id"].tolist()
test_ids = splits.loc[splits["conjunto"] == "teste", "image_id"].tolist()
val_x, val_y = tensors(val_ids)
test_x, test_y = tensors(test_ids)
yv, yt = val_y.cpu().numpy(), test_y.cpu().numpy()

gpu = torch.cuda.get_device_name(0)
keep_w = cfg["treino"]["salvar_pesos"]

for seed in seeds:
    order = orders[orders["semente"] == seed].sort_values("posicao")["image_id"].tolist()
    for frac in fractions:
        n_train = n_for_fraction(frac, len(order))
        train_ids = order[:n_train]
        train_x, train_y = tensors(train_ids)
        for init in inits:
            run_id = f"e3_{init}_{frac:.2f}_{seed}"
            if has_row(runs_csv, run_id=run_id):
                print(f"{run_id}: já existe, pulando")
                continue
            print(f"{run_id}: {n_train} imagens de treino")
            set_seed(seed)
            t0 = time.time()
            model, best_step, steps_run, curve = train_run(init, train_x, train_y, val_x, val_y, cfg, seed,
                                                           device, max_steps=args.passos)
            elapsed = time.time() - t0

            sv = torch.sigmoid(predict_scores(model, val_x, init)).cpu().numpy()
            st = torch.sigmoid(predict_scores(model, test_x, init)).cpu().numpy()
            thr = youden_threshold(yv, sv)
            m = threshold_metrics(yt, st, thr)

            preds = pd.DataFrame({"image_id": val_ids + test_ids,
                                  "conjunto": ["validacao"] * len(val_ids) + ["teste"] * len(test_ids),
                                  "rotulo": np.concatenate([yv, yt]), "score": np.concatenate([sv, st])})
            save_preds(run_id, preds, preds_dir)
            curves_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(curve).to_csv(curves_dir / f"{run_id}.csv", index=False)
            if not args.fumaca and seed in keep_w["sementes"] and round(frac, 2) in keep_w["fracoes"]:
                (ROOT / "checkpoints").mkdir(exist_ok=True)
                torch.save(model.state_dict(), ROOT / "checkpoints" / f"{run_id}.pt")

            row = {"run_id": run_id, "init": init, "fracao": f"{frac:.2f}", "semente": seed,
                   "n_treino": n_train, "melhor_passo": best_step, "passos_rodados": steps_run,
                   "auc_val": round(roc_auc_score(yv, sv), 4), "auc_teste": round(roc_auc_score(yt, st), 4),
                   "limiar_val": round(thr, 4), "acc_teste": round(m["acc"], 4),
                   "sens_teste": round(m["sens"], 4), "espec_teste": round(m["espec"], 4),
                   "tempo_s": round(elapsed, 1), "data_hora": datetime.now().isoformat(timespec="seconds"),
                   "commit_git": commit, "gpu": gpu, "versao_torch": torch.__version__}
            append_row(runs_csv, row)
            print(f"{run_id}: melhor passo {best_step}/{steps_run} | AUC val {row['auc_val']} | "
                  f"AUC teste {row['auc_teste']} | {elapsed:.0f}s")
            del model
            torch.cuda.empty_cache()
