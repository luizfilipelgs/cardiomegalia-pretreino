from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

from src.utils import FIGURES

COL, COL2 = 3.5, 7.16  # larguras IEEE (uma e duas colunas), em polegadas
COLORS = {"humana": "#0072B2", "imagenet": "#D55E00"}
MARKERS = {"humana": "o", "imagenet": "s"}
LINES = {"humana": "-", "imagenet": "--"}
LABELS = {"humana": "Humana (CheXpert)", "imagenet": "ImageNet"}

for f in Path("/mnt/c/Windows/Fonts").glob("times*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,  # TrueType embutida; o PDF eXpress do IEEE rejeita fontes Type 3
    "ps.fonttype": 42,
})


def num(nd):
    """Rótulos de eixo com `nd` casas fixas, vírgula decimal e sinal de menos tipográfico."""
    return FuncFormatter(lambda v, _: f"{v:.{nd}f}".replace(".", ",").replace("-", "\u2212"))


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("gravado:", FIGURES / f"{name}.pdf")
