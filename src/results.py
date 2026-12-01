import pandas as pd

from src.utils import ROOT

RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
E1_E2 = RESULTS / "e1_e2.csv"


def has_row(path, **keys):
    if not path.exists():
        return False
    df = pd.read_csv(path)
    mask = pd.Series(True, index=df.index)
    for k, v in keys.items():
        mask &= df[k].astype(str) == str(v)
    return bool(mask.any())


def append_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def save_preds(name, df, folder=PREDS):
    folder.mkdir(parents=True, exist_ok=True)
    df[["image_id", "conjunto", "rotulo", "score"]].to_csv(folder / f"{name}.csv", index=False)
