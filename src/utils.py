import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "results" / "figures"


def load_config(path=ROOT / "configs" / "experimento.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def n_for_fraction(fraction, n_total):
    # arredondamento "meio para cima", explícito para não depender do round() bancário
    return int(np.floor(fraction * n_total + 0.5))


def git_commit():
    import subprocess
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    sha = run("rev-parse", "--short", "HEAD") or "sem_git"
    if run("status", "--porcelain", "--untracked-files=no"):
        print("aviso: há alterações não commitadas; o resultado será marcado como 'sujo'")
        sha += "-sujo"
    return sha
