import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.models import load_human_zero_shot, predict, to_xrv_input
from src.results import E1_E2, append_row, has_row, save_preds
from src.stats import bootstrap_auc_ci, stratified_bootstrap_indices
from src.utils import PROCESSED, git_commit, load_config, set_seed

cfg = load_config()
a = cfg["analise"]

if has_row(E1_E2, experimento="E1", init="humana"):
    sys.exit(f"E1 já está em {E1_E2}; apague a linha para refazer.")

commit = git_commit()
set_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

splits = pd.read_csv(PROCESSED / "splits.csv", dtype={"image_id": str})
cache = np.load(PROCESSED / f"cache_{cfg['dados']['imagem']}.npz")
pos = {iid: i for i, iid in enumerate(cache["image_id"])}

df = splits[splits["conjunto"].isin(["validacao", "teste"])].reset_index(drop=True)
x = to_xrv_input(cache["imagens"][[pos[i] for i in df["image_id"]]])

model = load_human_zero_shot(device)
print("patologias do modelo:", model.pathologies)
assert "Cardiomegaly" in model.pathologies
k = model.pathologies.index("Cardiomegaly")
df["score"] = predict(model, x, device)[:, k]

assert df["score"].nunique() > 1, "todas as notas iguais"
assert df["score"].between(0, 1).all()

auc = {c: roc_auc_score(g["rotulo"], g["score"]) for c, g in df.groupby("conjunto")}
test = df[df["conjunto"] == "teste"]
resamples = stratified_bootstrap_indices(test["rotulo"], a["bootstrap_reamostragens"], a["semente_bootstrap"])
lo, hi = bootstrap_auc_ci(test["rotulo"], test["score"], resamples, a["nivel_confianca"])

save_preds("e1_humana_na_na", df)
append_row(E1_E2, {"experimento": "E1", "init": "humana", "auc_val": round(auc["validacao"], 4),
                   "auc_teste": round(auc["teste"], 4), "ic95_inf": round(lo, 4), "ic95_sup": round(hi, 4),
                   "C_escolhido": "", "commit_git": commit, "data_hora": datetime.now().isoformat(timespec="seconds")})

for c, g in df.groupby("conjunto"):
    print(f"{c}: n={len(g)} | AUC={auc[c]:.4f} | nota média positivos={g.loc[g.rotulo == 1, 'score'].mean():.3f} "
          f"negativos={g.loc[g.rotulo == 0, 'score'].mean():.3f}")
print(f"IC 95% (teste, bootstrap {a['bootstrap_reamostragens']}x): {lo:.4f} a {hi:.4f}")
