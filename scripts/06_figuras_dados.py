"""Figuras da Seção IV (método): desenho experimental, exemplos do dataset e pré-processamento.

Lê data/raw/, data/processed/splits.csv e configs/experimento.yaml. Grava PNG (300 dpi) e PDF em
results/figures/. Não treina nada nem usa o conjunto de teste para escolher nada.
"""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import preprocess
from src.train import augment
from src.utils import FIGURES, PROCESSED, ROOT, load_config, n_for_fraction

cfg = load_config()
d, exp, aug = cfg["dados"], cfg["experimento"], cfg["aumento"]
raw = ROOT / d["raiz"]
size = d["imagem"]
FIGURES.mkdir(parents=True, exist_ok=True)

# Times New Roman do Windows (WSL), se existir; senão o matplotlib cai na próxima fonte da lista
from matplotlib import font_manager

for f in Path("/mnt/c/Windows/Fonts").glob("times*.ttf"):
    font_manager.fontManager.addfont(str(f))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8,
    "savefig.dpi": 300,
})
COL = 3.5  # largura de uma coluna IEEE, em polegadas
HUMANA, IMAGENET = "#0072B2", "#D55E00"


def fmt(n):
    return f"{n:,}".replace(",", ".")


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("gravado:", FIGURES / f"{name}.png")


splits = pd.read_csv(PROCESSED / "splits.csv", dtype={"image_id": str})
pattern = re.compile(d["excluir_nome_regex"])
excluded = sorted(f for f in raw.glob("*/*/*") if f.parent.parent.name in ("Train", "Valid") and pattern.match(f.name))
n_total = len(splits) + len(excluded)
by_set = splits.groupby("conjunto").size()
n_pos = int(splits["rotulo"].sum())
n_train = int(by_set["treino"])
frac_sizes = [n_for_fraction(f, n_train) for f in exp["fracoes"]]


# ---------------------------------------------------------------- Fig. 1: desenho experimental
def box(ax, x, y, w, h, title, sub=None, fc="#EEF2F7", ec="#333333", lw=0.8, ls="-", tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw, ls=ls))
    if sub is None:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", weight="bold", color=tc, fontsize=7.5)
    else:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", weight="bold", color=tc, fontsize=7.5)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", color=tc, fontsize=6.5)


def arrow(ax, x0, y0, x1, y1, ls="-"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333",
                                                        linestyle=ls, shrinkA=0, shrinkB=0, mutation_scale=7))


H = 4.50
fig, ax = plt.subplots(figsize=(COL, H))
ax.set_xlim(0, COL)
ax.set_ylim(0, H)
ax.axis("off")
m, W = 0.03, COL - 0.06
counts = splits["classe_original"].value_counts()
raw_counts = counts.add(pd.Series([f.parent.name.lower() for f in excluded]).value_counts(), fill_value=0)

y = H - 0.52
box(ax, m, y, W, 0.48, f"DogHeart [21]: {fmt(n_total)} radiografias rotuladas",
    f"large {fmt(int(raw_counts['large']))} · normal {fmt(int(raw_counts['normal']))} · "
    f"small {fmt(int(raw_counts['small']))}")
arrow(ax, COL / 2, y, COL / 2, y - 0.16)
y -= 0.16 + 0.48
box(ax, m, y, W, 0.48, f"Exclusão de {len(excluded)} imagens (ids 1 a 80)",
    "medidas do VHS desenhadas e valor no nome do arquivo", fc="#F6E3E1", ec="#8A3B32")
arrow(ax, COL / 2, y, COL / 2, y - 0.16)
y -= 0.16 + 0.48
pct_pos = f"{100 * n_pos / len(splits):.1f}".replace(".", ",")
box(ax, m, y, W, 0.48, f"{fmt(len(splits))} imagens · tarefa binária",
    f"large {fmt(n_pos)} ({pct_pos}%) contra normal + small {fmt(len(splits) - n_pos)}")
arrow(ax, COL / 2, y, COL / 2, y - 0.16)
y -= 0.16 + 0.50
gap = 0.06
w3 = (W - 2 * gap) / 3
roles = {"treino": "ajuste dos pesos", "validacao": "parada, C e limiar", "teste": "só avaliação final"}
names = {"treino": "Treino", "validacao": "Validação", "teste": "Teste"}
for i, k in enumerate(("treino", "validacao", "teste")):
    box(ax, m + i * (w3 + gap), y, w3, 0.50, f"{names[k]} {fmt(int(by_set[k]))}", roles[k],
        fc="#FFFFFF" if k != "teste" else "#F2F2F2")
ax.text(COL / 2 + 0.06, y + 0.58, "divisão estratificada", ha="left",
        va="center", fontsize=6, style="italic", color="#444444")
arrow(ax, m + w3 / 2, y, m + w3 / 2, y - 0.16)
y -= 0.16 + 0.48
box(ax, m, y, W, 0.48, "Frações aninhadas do treino (uma ordem por semente)",
    " · ".join(f"{int(f * 100)}% ({fmt(n)})" for f, n in zip(exp["fracoes"], frac_sizes)), fc="#F2F2F2")
y_frac = y
y -= 0.16 + 0.46
w2 = (W - gap) / 2
box(ax, m, y, w2, 0.46, "DenseNet121", "pesos humanos (CheXpert)", fc="#DCEAF5", ec=HUMANA)
box(ax, m + w2 + gap, y, w2, 0.46, "DenseNet121", "pesos ImageNet", fc="#F8E2D6", ec=IMAGENET)
arrow(ax, m + w2 / 2, y_frac, m + w2 / 2, y + 0.46)
arrow(ax, m + w2 + gap + w2 / 2, y_frac, m + w2 + gap + w2 / 2, y + 0.46)
y_mod = y
y -= 0.16 + 0.62
box(ax, m, y, W, 0.62, "E1 sem adaptação · E2 sonda linear · E3 ajuste fino",
    f"E2 com 100% do treino · E3 em cada fração, {len(exp['sementes'])} sementes\n"
    "AUC no teste com IC 95% por bootstrap")
arrow(ax, m + w2 / 2, y_mod, m + w2 / 2, y + 0.62)
arrow(ax, m + w2 + gap + w2 / 2, y_mod, m + w2 + gap + w2 / 2, y + 0.62)
save(fig, "fig1_desenho")


# ---------------------------------------------------------------- Fig. 2: exemplos por classe e excluídas
rng = np.random.default_rng(d["semente_divisao"])
per_class = 4
rows = [("small", "small\n(VHS < 8,2)"), ("normal", "normal\n(8,2 a 10)"), ("large", "large\n(VHS > 10)")]
excl_show = ["Train/Large/1_12.3_1.png", "Train/Normal/46_9.4_0.png",
             "Train/Large/61_12.8_1.png", "Train/Normal/7_9.8_0.png"]

fig, axes = plt.subplots(4, per_class, figsize=(COL, COL * 1.04),
                         gridspec_kw=dict(wspace=0.04, hspace=0.06, left=0.13, right=1, top=1, bottom=0.05))
treino = splits[splits["conjunto"] == "treino"]
for r, (cls, label) in enumerate(rows):
    pool = treino[treino["classe_original"] == cls]["caminho"].to_numpy()
    for c, path in enumerate(rng.choice(pool, per_class, replace=False)):
        axes[r, c].imshow(preprocess(raw / path, size), cmap="gray", vmin=0, vmax=255)
    axes[r, 0].set_ylabel(label, fontsize=7)
for c, path in enumerate(excl_show):
    axes[3, c].imshow(preprocess(raw / path, size), cmap="gray", vmin=0, vmax=255)
    axes[3, c].set_xlabel(Path(path).name, fontsize=6)
axes[3, 0].set_ylabel("excluídas\n(ids 1 a 80)", fontsize=7, color="#8A3B32")
for a in axes.flat:
    a.set_xticks([])
    a.set_yticks([])
for a in axes[3]:
    for s in a.spines.values():
        s.set_edgecolor("#8A3B32")
        s.set_linewidth(1.2)
for r, tag in ((0, "(a)"), (3, "(b)")):
    fig.text(0.0, axes[r, 0].get_position().y1, tag, weight="bold", va="top")
save(fig, "fig2_exemplos")


# ---------------------------------------------------------------- Fig. 3: pré-processamento e aumento
# primeira imagem large do treino com proporção largura/altura >= 1,35, para o preenchimento aparecer
example = next(p for p in treino[treino["classe_original"] == "large"]["caminho"]
               if (lambda im: im.width / im.height >= 1.35)(Image.open(raw / p)))
orig = Image.open(raw / example).convert("L")
x = preprocess(raw / example, size)
gen = torch.Generator().manual_seed(0)
batch = torch.as_tensor(x, dtype=torch.float32).view(1, 1, size, size).repeat(3, 1, 1, 1) / 255
augs = augment(batch, aug, gen).squeeze(1).numpy()

# uma coluna: em cima o original e o 224 x 224; embaixo os três sorteios do aumento
ratio = orig.width / orig.height
fig = plt.figure(figsize=(COL, COL * 0.80))
outer = fig.add_gridspec(2, 1, height_ratios=[1 / (ratio + 1), 1 / 3], hspace=0.22)
top = outer[0].subgridspec(1, 2, width_ratios=[ratio, 1], wspace=0.05)
bottom = outer[1].subgridspec(1, 3, wspace=0.05)
axes = [fig.add_subplot(top[0]), fig.add_subplot(top[1])] + [fig.add_subplot(bottom[i]) for i in range(3)]
axes[0].imshow(np.asarray(orig), cmap="gray")
axes[0].set_title(f"(a) original, {orig.width} × {orig.height} px", fontsize=7)
axes[1].imshow(x, cmap="gray", vmin=0, vmax=255)
axes[1].set_title(f"(b) {size} × {size} px", fontsize=7)
for i in range(3):
    axes[2 + i].imshow(augs[i], cmap="gray", vmin=0, vmax=1)
    axes[2 + i].set_title(f"({'cde'[i]}) sorteio {i + 1}", fontsize=7)
for a in axes:
    a.set_xticks([])
    a.set_yticks([])
save(fig, "fig3_preprocessamento")
print("exemplo da Fig. 3:", example)
