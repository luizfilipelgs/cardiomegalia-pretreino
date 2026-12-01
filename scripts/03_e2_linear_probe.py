import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.models import extract, load_feature_extractor
from src.results import E1_E2, append_row, has_row, save_preds
from src.stats import bootstrap_auc_ci, stratified_bootstrap_indices
from src.utils import PROCESSED, git_commit, load_config, set_seed

cfg = load_config()
a, probe = cfg["analise"], cfg["sonda_linear"]
inits = cfg["experimento"]["inicializacoes"]
todo = [i for i in inits if not has_row(E1_E2, experimento="E2", init=i)]
if not todo:
    sys.exit(f"E2 já está em {E1_E2} para {inits}; apague as linhas para refazer.")

commit = git_commit()
device = "cuda" if torch.cuda.is_available() else "cpu"

splits = pd.read_csv(PROCESSED / "splits.csv", dtype={"image_id": str})
cache = np.load(PROCESSED / f"cache_{cfg['dados']['imagem']}.npz")
pos = {iid: i for i, iid in enumerate(cache["image_id"])}
images = cache["imagens"][[pos[i] for i in splits["image_id"]]]
is_set = {c: (splits["conjunto"] == c).to_numpy() for c in ("treino", "validacao", "teste")}
y = splits["rotulo"].to_numpy()

test_y = y[is_set["teste"]]
resamples = stratified_bootstrap_indices(test_y, a["bootstrap_reamostragens"], a["semente_bootstrap"])

for init in todo:
    set_seed(0)
    forward, prep = load_feature_extractor(init, device)
    feats = extract(forward, prep(images), device)
    assert feats.shape == (len(splits), 1024), feats.shape
    assert np.isfinite(feats).all(), "características com NaN ou infinito"

    scaler = StandardScaler().fit(feats[is_set["treino"]])
    z = scaler.transform(feats)

    val_auc = {}
    for C in probe["grade_C"]:
        clf = LogisticRegression(C=C, max_iter=probe["max_iter"]).fit(z[is_set["treino"]], y[is_set["treino"]])
        val_auc[C] = roc_auc_score(y[is_set["validacao"]], clf.predict_proba(z[is_set["validacao"]])[:, 1])
    best_C = max(val_auc, key=val_auc.get)
    clf = LogisticRegression(C=best_C, max_iter=probe["max_iter"]).fit(z[is_set["treino"]], y[is_set["treino"]])

    keep = is_set["validacao"] | is_set["teste"]
    out = splits.loc[keep, ["image_id", "conjunto", "rotulo"]].copy()
    out["score"] = clf.predict_proba(z[keep])[:, 1]
    assert out["score"].nunique() > 1

    test = out[out["conjunto"] == "teste"]
    auc_test = roc_auc_score(test["rotulo"], test["score"])
    lo, hi = bootstrap_auc_ci(test["rotulo"], test["score"], resamples, a["nivel_confianca"])

    save_preds(f"e2_{init}_1.00_na", out)
    append_row(E1_E2, {"experimento": "E2", "init": init, "auc_val": round(val_auc[best_C], 4),
                       "auc_teste": round(auc_test, 4), "ic95_inf": round(lo, 4), "ic95_sup": round(hi, 4),
                       "C_escolhido": best_C, "commit_git": commit,
                       "data_hora": datetime.now().isoformat(timespec="seconds")})

    print(f"[{init}] AUC de validação por C: " + ", ".join(f"{c:g}={v:.3f}" for c, v in val_auc.items()))
    print(f"[{init}] C escolhido={best_C:g} | AUC teste={auc_test:.4f} | IC 95% {lo:.4f} a {hi:.4f}")
