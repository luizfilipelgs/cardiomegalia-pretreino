import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

CLASSES = ("large", "normal", "small")
LABELED_SPLITS = ("Train", "Valid")


def list_labeled_images(raw_root, exclude_regex):
    raw_root = Path(raw_root)
    pattern = re.compile(exclude_regex)
    rows, excluded = [], []
    for split in LABELED_SPLITS:
        for cls in CLASSES:
            folder = raw_root / split / cls.capitalize()
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                    continue
                rel = f.relative_to(raw_root).as_posix()
                if pattern.match(f.name):
                    excluded.append(rel)
                    continue
                rows.append({"image_id": f.stem, "caminho": rel, "classe_original": cls,
                             "rotulo": int(cls == "large")})
    df = pd.DataFrame(rows)
    if df["image_id"].duplicated().any():
        raise ValueError("image_id repetido entre pastas")
    return df, excluded


def stratified_split(df, prop_test, prop_val, seed):
    rest, test = train_test_split(df, test_size=prop_test, stratify=df["rotulo"], random_state=seed)
    train, val = train_test_split(rest, test_size=prop_val, stratify=rest["rotulo"], random_state=seed)
    out = df.copy()
    out["conjunto"] = ""
    out.loc[train.index, "conjunto"] = "treino"
    out.loc[val.index, "conjunto"] = "validacao"
    out.loc[test.index, "conjunto"] = "teste"
    return out


def stratified_order(image_ids, labels, seed):
    """Ordem do treino em que qualquer prefixo mantém a proporção de classes."""
    rng = np.random.default_rng(seed)
    image_ids, labels = np.asarray(image_ids), np.asarray(labels)
    keys, ids = [], []
    for c in np.unique(labels):
        members = rng.permutation(image_ids[labels == c])
        n = len(members)
        keys.append((np.arange(n) + 0.5) / n)
        ids.append(members)
    keys, ids = np.concatenate(keys), np.concatenate(ids)
    tiebreak = rng.random(len(ids))
    return ids[np.lexsort((tiebreak, keys))]


def preprocess(path, size):
    # imagem inteira, proporção preservada, preenchimento preto até size x size
    img = Image.open(path).convert("L")
    img = ImageOps.pad(img, (size, size), method=Image.Resampling.LANCZOS, color=0)
    return np.asarray(img, dtype=np.uint8)
