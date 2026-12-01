import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.data import stratified_order
from src.utils import PROCESSED, load_config, n_for_fraction

CFG = load_config()


def test_order_is_permutation_and_reproducible():
    ids = np.array([f"i{k}" for k in range(100)])
    labels = np.array([1] * 30 + [0] * 70)
    a = stratified_order(ids, labels, seed=3)
    b = stratified_order(ids, labels, seed=3)
    assert sorted(a) == sorted(ids)
    assert (a == b).all()
    assert not (a == stratified_order(ids, labels, seed=4)).all()


def test_order_prefixes_keep_class_proportion():
    ids = np.array([f"i{k}" for k in range(1000)])
    labels = np.array([1] * 430 + [0] * 570)
    lab = dict(zip(ids, labels))
    order = stratified_order(ids, labels, seed=0)
    for k in (20, 50, 100, 250, 500):
        assert abs(np.mean([lab[i] for i in order[:k]]) - 0.43) <= 1 / k + 1e-9


@pytest.fixture(scope="module")
def splits():
    path = PROCESSED / "splits.csv"
    if not path.exists():
        pytest.skip("rode scripts/01_prepare_split.py antes")
    return pd.read_csv(path, dtype={"image_id": str})


def test_no_image_in_two_sets(splits):
    assert splits["image_id"].is_unique
    assert splits["caminho"].is_unique
    sets = {c: set(g["image_id"]) for c, g in splits.groupby("conjunto")}
    assert not (sets["treino"] & sets["validacao"])
    assert not (sets["treino"] & sets["teste"])
    assert not (sets["validacao"] & sets["teste"])


def test_excluded_images_absent(splits):
    assert not splits["caminho"].str.split("/").str[-1].str.match(CFG["dados"]["excluir_nome_regex"]).any()


def test_stratification(splits):
    pos = splits.groupby("conjunto")["rotulo"].mean()
    assert pos.max() - pos.min() < CFG["dados"]["tolerancia_estratificacao"]


def test_train_order_nested(splits):
    orders = pd.read_csv(PROCESSED / "ordem_treino.csv", dtype={"image_id": str})
    train = set(splits.loc[splits["conjunto"] == "treino", "image_id"])
    for _, g in orders.groupby("semente"):
        ids = g.sort_values("posicao")["image_id"].tolist()
        assert set(ids) == train and len(ids) == len(train)
        prev = set()
        for frac in CFG["experimento"]["fracoes"]:
            cur = set(ids[:n_for_fraction(frac, len(ids))])
            assert prev <= cur
            prev = cur
