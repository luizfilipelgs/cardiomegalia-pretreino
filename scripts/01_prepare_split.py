import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data import list_labeled_images, preprocess, stratified_order, stratified_split
from src.utils import FIGURES, PROCESSED, ROOT, load_config, n_for_fraction

cfg = load_config()
d, exp = cfg["dados"], cfg["experimento"]
raw_root = ROOT / d["raiz"]

df, excluded = list_labeled_images(raw_root, d["excluir_nome_regex"])
counts = df["classe_original"].value_counts().to_dict()
print(f"excluídas pelo nome: {len(excluded)} | restantes: {len(df)} | por classe: {counts}")
assert counts == d["contagens_esperadas"], f"contagens diferentes de configs: {counts}"

df = stratified_split(df, d["prop_teste"], d["prop_validacao"], d["semente_divisao"])

n = len(df)
n_test = int(np.ceil(d["prop_teste"] * n))
n_val = int(np.ceil(d["prop_validacao"] * (n - n_test)))
sizes = df["conjunto"].value_counts().to_dict()
assert sizes == {"teste": n_test, "validacao": n_val, "treino": n - n_test - n_val}, sizes
assert df["image_id"].is_unique

pos = df.groupby("conjunto")["rotulo"].mean()
assert pos.max() - pos.min() < d["tolerancia_estratificacao"], pos.to_dict()

train = df[df["conjunto"] == "treino"]
order_rows = []
for seed in exp["sementes"]:
    order = stratified_order(train["image_id"].to_numpy(), train["rotulo"].to_numpy(), seed)
    assert set(order) == set(train["image_id"]) and len(order) == len(train)
    order_rows += [{"semente": seed, "posicao": i, "image_id": iid} for i, iid in enumerate(order)]
orders = pd.DataFrame(order_rows)

label_of = train.set_index("image_id")["rotulo"]
train_pos = train["rotulo"].mean()
for seed, g in orders.groupby("semente"):
    ids = g.sort_values("posicao")["image_id"].to_numpy()
    prev = set()
    for frac in exp["fracoes"]:
        k = n_for_fraction(frac, len(ids))
        cur = set(ids[:k])
        assert prev <= cur
        # com k pequeno a proporção só pode variar em passos de 1/k
        assert abs(label_of[ids[:k]].mean() - train_pos) <= 1 / k + 1e-9, (seed, frac)
        prev = cur

PROCESSED.mkdir(parents=True, exist_ok=True)
df[["image_id", "caminho", "classe_original", "rotulo", "conjunto"]].to_csv(PROCESSED / "splits.csv", index=False)
orders.to_csv(PROCESSED / "ordem_treino.csv", index=False)

size = d["imagem"]
images = np.stack([preprocess(raw_root / p, size) for p in tqdm(df["caminho"], desc="cache")])
np.savez_compressed(PROCESSED / f"cache_{size}.npz", image_id=df["image_id"].to_numpy().astype("U"), imagens=images)

per_class = {"large": 7, "normal": 7, "small": 6}
sample = pd.concat([df[df["classe_original"] == c].sample(k, random_state=d["semente_divisao"])
                    for c, k in per_class.items()])
idx = {iid: i for i, iid in enumerate(df["image_id"])}
FIGURES.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(4, 5, figsize=(10, 8.4))
for ax, (_, r) in zip(axes.flat, sample.iterrows()):
    ax.imshow(images[idx[r["image_id"]]], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{r['image_id']} · {r['classe_original']}", fontsize=8)
    ax.axis("off")
fig.tight_layout()
fig.savefig(FIGURES / "amostra_preprocessamento.png", dpi=150)

summary = df.pivot_table(index="conjunto", columns="classe_original", values="image_id", aggfunc="count")
summary["total"] = summary.sum(axis=1)
summary["prop_large"] = (df.groupby("conjunto")["rotulo"].mean()).round(4)
print(summary.loc[["treino", "validacao", "teste"]].to_string())
fr = {f: n_for_fraction(f, len(train)) for f in exp["fracoes"]}
print(f"frações do treino: {fr}")
print(f"cache: {images.shape} {images.dtype}")
