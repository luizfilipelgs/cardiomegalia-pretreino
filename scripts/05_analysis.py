import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.plots import COL, COLORS, LABELS, LINES, MARKERS, num, plt, save
from src.results import E1_E2, PREDS, RESULTS
from src.stats import auc_rows, delong_test, stratified_bootstrap_indices
from src.train import youden_threshold
from src.utils import PROCESSED, load_config

cfg = load_config()
a, exp = cfg["analise"], cfg["experimento"]
inits, fractions, seeds = exp["inicializacoes"], exp["fracoes"], exp["sementes"]
level = a["nivel_confianca"]
q = [(1 - level) / 2, 1 - (1 - level) / 2]
OUT = RESULTS / "analise"
OUT.mkdir(parents=True, exist_ok=True)

splits = pd.read_csv(PROCESSED / "splits.csv", dtype={"image_id": str})
test_ids = splits.loc[splits["conjunto"] == "teste", "image_id"].tolist()
val_ids = splits.loc[splits["conjunto"] == "validacao", "image_id"].tolist()
y = splits.set_index("image_id").loc[test_ids, "rotulo"].to_numpy()


def load_preds(name):
    p = pd.read_csv(PREDS / f"{name}.csv", dtype={"image_id": str}).set_index("image_id")
    return p.loc[val_ids, "score"].to_numpy(), p.loc[test_ids, "score"].to_numpy()


def br(x, nd=3):
    return f"{x:.{nd}f}".replace(".", ",")


# ------------------------------------------------------------------ conferências
runs = pd.read_csv(RESULTS / "runs.csv")
runs["fracao"] = runs["fracao"].round(2)
assert len(runs) == len(inits) * len(fractions) * len(seeds), len(runs)
assert (runs.groupby(["init", "fracao"]).size() == len(seeds)).all()

key = lambda init, frac, seed: f"e3_{init}_{frac:.2f}_{seed}"
val_s, test_s = {}, {}
for r in runs.itertuples():
    val_s[r.run_id], test_s[r.run_id] = load_preds(r.run_id)
    diff = abs(roc_auc_score(y, test_s[r.run_id]) - r.auc_teste)
    assert diff <= 5e-5 + 1e-9, (r.run_id, diff)  # runs.csv guarda 4 casas
e12 = pd.read_csv(E1_E2)
e12_names = {(r.experimento, r.init): f"{r.experimento.lower()}_{r.init}_{'na' if r.experimento == 'E1' else '1.00'}_na"
             for r in e12.itertuples()}
for k, name in e12_names.items():
    val_s[name], test_s[name] = load_preds(name)
print(f"conferido: {len(runs)} treinos do E3, AUC recalculada = runs.csv; {len(e12)} linhas de E1/E2")

# ------------------------------------------------------------------ bootstrap (mesmas reamostras para todos)
names = list(test_s)
M = np.vstack([test_s[n] for n in names])
resamples = stratified_bootstrap_indices(y, a["bootstrap_reamostragens"], a["semente_bootstrap"])
boot = np.array([auc_rows(M[:, i], y[i]) for i in resamples])  # (B, modelos)
col = {n: j for j, n in enumerate(names)}

for k, name in e12_names.items():
    lo, hi = np.quantile(boot[:, col[name]], q)
    row = e12[(e12.experimento == k[0]) & (e12.init == k[1])].iloc[0]
    assert abs(lo - row.ic95_inf) < 1e-3 and abs(hi - row.ic95_sup) < 1e-3, (k, lo, hi)

# ------------------------------------------------------------------ resumo por fração e inicialização
summary, diffs, delong_rows = [], [], []
mean_boot = {}
for frac in fractions:
    for init in inits:
        ids = [key(init, frac, s) for s in seeds]
        g = runs.set_index("run_id").loc[ids]
        mean_boot[init, frac] = boot[:, [col[i] for i in ids]].mean(axis=1)
        lo, hi = np.quantile(mean_boot[init, frac], q)
        summary.append({"fracao": frac, "init": init, "n_treino": int(g["n_treino"].iloc[0]),
                        "auc_media": g["auc_teste"].mean(), "auc_dp": g["auc_teste"].std(ddof=1),
                        "auc_min": g["auc_teste"].min(), "auc_max": g["auc_teste"].max(),
                        "ic95_inf": lo, "ic95_sup": hi,
                        "acc_media": g["acc_teste"].mean(), "acc_dp": g["acc_teste"].std(ddof=1),
                        "sens_media": g["sens_teste"].mean(), "sens_dp": g["sens_teste"].std(ddof=1),
                        "espec_media": g["espec_teste"].mean(), "espec_dp": g["espec_teste"].std(ddof=1),
                        "melhor_passo_medio": g["melhor_passo"].mean()})
    h = runs.set_index("run_id").loc[[key("humana", frac, s) for s in seeds], "auc_teste"].to_numpy()
    i = runs.set_index("run_id").loc[[key("imagenet", frac, s) for s in seeds], "auc_teste"].to_numpy()
    d = mean_boot["humana", frac] - mean_boot["imagenet", frac]
    p_delong = []
    for s in seeds:
        ah, ai, se, p = delong_test(y, test_s[key("humana", frac, s)], test_s[key("imagenet", frac, s)])
        p_delong.append(p)
        delong_rows.append({"fracao": frac, "semente": s, "auc_humana": ah, "auc_imagenet": ai,
                            "dif": ah - ai, "erro_padrao": se, "p_delong": p})
    diffs.append({"fracao": frac, "dif_media": h.mean() - i.mean(),
                  "ic95_inf": np.quantile(d, q[0]), "ic95_sup": np.quantile(d, q[1]),
                  "p_wilcoxon": wilcoxon(h, i, method="exact").pvalue,
                  "n_sementes_delong_sig": int(sum(p < 0.05 for p in p_delong)),
                  "p_delong_mediana": float(np.median(p_delong))})

summary, diffs = pd.DataFrame(summary), pd.DataFrame(diffs)
summary.round(4).to_csv(OUT / "resumo_por_fracao.csv", index=False)
diffs.round(4).to_csv(OUT / "diferenca_por_fracao.csv", index=False)
pd.DataFrame(delong_rows).round(4).to_csv(OUT / "delong_por_semente.csv", index=False)

# validação do DeLong contra o bootstrap em um par (semente 0, menor fração)
f0 = fractions[0]
dl = [r for r in delong_rows if r["fracao"] == f0 and r["semente"] == seeds[0]][0]
sd_boot = np.std(boot[:, col[key("humana", f0, seeds[0])]] - boot[:, col[key("imagenet", f0, seeds[0])]])
print(f"DeLong x bootstrap (fração {f0}, semente {seeds[0]}): erro-padrão {dl['erro_padrao']:.4f} x {sd_boot:.4f}")
assert abs(dl["erro_padrao"] - sd_boot) / sd_boot < 0.15

# ------------------------------------------------------------------ número-resumo
ref = summary[(summary.init == "imagenet") & (summary.fracao == max(fractions))]["auc_media"].item()
hum = summary[summary.init == "humana"].sort_values("fracao")
hit = hum[hum["auc_media"] >= ref]
numero = {"auc_imagenet_100": round(float(ref), 4)}
if hit.empty:
    numero.update({"menor_fracao": "não atingida",
                   "maior_auc_humana": round(float(hum["auc_media"].max()), 4)})
else:
    first = hit.iloc[0]
    numero.update({"menor_fracao": float(first["fracao"]), "n_treino": int(first["n_treino"]),
                   "auc_humana": round(first["auc_media"], 4)})
(OUT / "numero_resumo.json").write_text(json.dumps(numero, ensure_ascii=False, indent=2), encoding="utf-8")

# ------------------------------------------------------------------ tabelas
init_pt = {"humana": "Humana (CheXpert)", "imagenet": "ImageNet"}
t1 = pd.DataFrame([{"Experimento": {"E1": "E1 · sem adaptação", "E2": "E2 · sonda linear"}[r.experimento],
                    "Inicialização": init_pt[r.init], "AUC teste": br(r.auc_teste),
                    "IC 95%": f"{br(r.ic95_inf)} a {br(r.ic95_sup)}"} for r in e12.itertuples()])
t2 = []
for frac in fractions:
    s = summary[summary.fracao == frac].set_index("init")
    d = diffs[diffs.fracao == frac].iloc[0]
    t2.append({"Fração (imagens)": f"{int(round(frac * 100))}% ({int(s.loc['humana', 'n_treino']):,})".replace(",", "."),
               "Humana": f"{br(s.loc['humana', 'auc_media'])} ± {br(s.loc['humana', 'auc_dp'])}",
               "ImageNet": f"{br(s.loc['imagenet', 'auc_media'])} ± {br(s.loc['imagenet', 'auc_dp'])}",
               "Diferença [IC 95%]": f"{br(d.dif_media)} [{br(d.ic95_inf)}; {br(d.ic95_sup)}]",
               "p Wilcoxon": br(d.p_wilcoxon, 4),
               "DeLong p<0,05": f"{int(d.n_sementes_delong_sig)}/{len(seeds)}",
               "DeLong p mediano": br(d.p_delong_mediana, 4)})
t2 = pd.DataFrame(t2)
for name, t in (("tabela_I", t1), ("tabela_II", t2)):
    t.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.md").write_text(t.to_markdown(index=False), encoding="utf-8")
    print(f"\n{name}\n{t.to_markdown(index=False)}")

# ------------------------------------------------------------------ figuras
x_n = summary[summary.init == "humana"].sort_values("fracao")["n_treino"].to_numpy()
xticks = [f"{int(round(f * 100))}%\n{n:,}".replace(",", ".") for f, n in zip(sorted(fractions), x_n)]


def x_axis(ax, label=True):
    ax.set_xscale("log")
    ax.set_xticks(x_n)
    ax.set_xticklabels(xticks if label else [])
    ax.minorticks_off()
    if label:
        ax.set_xlabel("Fração do treino (número de imagens)")


# curva de eficiência de dados + diferença
fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL, 4.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1], hspace=0.08))
offset = {"humana": 0.97, "imagenet": 1.03}
for init in inits:
    s = summary[summary.init == init].sort_values("fracao")
    for frac, n in zip(s.fracao, s.n_treino):
        pts = runs[(runs.init == init) & (runs.fracao == frac)]["auc_teste"]
        ax.scatter([n * offset[init]] * len(pts), pts, s=9, color=COLORS[init], alpha=0.35,
                   marker=MARKERS[init], linewidths=0)
    ax.plot(s.n_treino * offset[init], s.auc_media, LINES[init], marker=MARKERS[init], color=COLORS[init],
            ms=4, lw=1.2, label=LABELS[init])
ax.axhline(ref, color="#555555", ls=":", lw=0.8)
ax.text(x_n[0] * 0.95, ref + 0.005, "ImageNet com 100%", fontsize=7, color="#555555", va="bottom")
ax.set_ylabel("AUC no teste")
ax.set_ylim(0.6, 0.95)
ax.set_yticks(np.arange(0.60, 0.951, 0.05))
ax.yaxis.set_major_formatter(num(2))
ax.legend(loc="lower right", frameon=False)
ax.text(-0.25, 1.02, "(a)", transform=ax.transAxes, weight="bold", va="top")
x_axis(ax, label=False)
dd = diffs.sort_values("fracao")
bx.errorbar(x_n, dd.dif_media, yerr=[dd.dif_media - dd.ic95_inf, dd.ic95_sup - dd.dif_media],
            fmt="o", color="black", ms=3.5, capsize=2.5, lw=0.9)
bx.axhline(0, color="#555555", lw=0.8)
bx.set_ylabel("Diferença de AUC\n(humana − ImageNet)")
bx.set_ylim(-0.09, 0.03)
bx.set_yticks(np.arange(-0.08, 0.021, 0.02))
bx.yaxis.set_major_formatter(num(2))
bx.text(-0.25, 1.02, "(b)", transform=bx.transAxes, weight="bold", va="top")
x_axis(bx)
save(fig, "curva_eficiencia")

# curvas ROC (média vertical entre as sementes) e E1
grid = np.linspace(0, 1, 201)


def mean_roc(ids):
    tprs = []
    for i in ids:
        fpr, tpr, _ = roc_curve(y, test_s[i])
        tprs.append(np.interp(grid, fpr, tpr))
    return np.r_[0, grid], np.r_[0, np.mean(tprs, axis=0)]  # a curva parte da origem


roc_fracs = [min(fractions), max(fractions)]
auc_e1 = e12[(e12.experimento == "E1") & (e12.init == "humana")]["auc_teste"].item()
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.95), sharey=True, gridspec_kw=dict(wspace=0.08))
e1_fpr, e1_tpr, _ = roc_curve(y, test_s[e12_names["E1", "humana"]])
for ax, frac in zip(axes, roc_fracs):
    ax.plot([0, 1], [0, 1], color="#BBBBBB", lw=0.6)
    ax.plot(e1_fpr, e1_tpr, ":", color="#555555", lw=0.9, label="E1 (sem adaptação)")
    aucs = [("E1", auc_e1)]
    for init in inits:
        auc_m = summary[(summary.init == init) & (summary.fracao == frac)]["auc_media"].item()
        aucs.append((LABELS[init].split(" ")[0], auc_m))
        ax.plot(*mean_roc([key(init, frac, s) for s in seeds]), LINES[init], color=COLORS[init], lw=1.1,
                label=LABELS[init])
    ax.text(0.97, 0.03, "AUC\n" + "\n".join(f"{n} {br(v)}" for n, v in aucs), transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7, linespacing=1.15)
    ax.set_title(f"{int(round(frac * 100))}% do treino")
    ax.set_xlabel("1 − especificidade")
    ax.set_aspect("equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(num(1))
    ax.yaxis.set_major_formatter(num(2))
axes[0].set_ylabel("Sensibilidade")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3,
           frameon=False, fontsize=7, handlelength=2, columnspacing=1.2)
save(fig, "curvas_roc")

# matriz de confusão no limiar de Youden da validação (média das sementes)
fig, axes = plt.subplots(2, 2, figsize=(COL, 3.3), gridspec_kw=dict(wspace=0.35, hspace=0.45))
yv = splits.set_index("image_id").loc[val_ids, "rotulo"].to_numpy()
for r, init in enumerate(inits):
    for c, frac in enumerate(roc_fracs):
        cms = []
        for s in seeds:
            i = key(init, frac, s)
            thr = youden_threshold(yv, val_s[i])
            cms.append(confusion_matrix(y, (test_s[i] >= thr).astype(int), labels=[0, 1]))
        cm = np.mean(cms, axis=0)
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax = axes[r, c]
        ax.imshow(pct, cmap="Blues" if init == "humana" else "Oranges", vmin=0, vmax=1)
        for (ii, jj), v in np.ndenumerate(cm):
            ax.text(jj, ii, f"{br(v, 1)}\n({br(100 * pct[ii, jj], 0)}%)", ha="center", va="center", fontsize=7,
                    color="white" if pct[ii, jj] > 0.6 else "black")
        ax.set_xticks([0, 1], ["Sem", "Com"])
        ax.set_yticks([0, 1], ["Sem", "Com"])
        ax.set_title(f"{LABELS[init].split(' ')[0]}, {int(round(frac * 100))}%")
        if c == 0:
            ax.set_ylabel("Cardiomegalia real")
        if r == 1:
            ax.set_xlabel("Cardiomegalia prevista")
save(fig, "matriz_confusao")

# distribuição das notas no teste por classe: E1 e E2
panels = [("E1", "humana"), ("E2", "humana"), ("E2", "imagenet")]
fig, axes = plt.subplots(1, 3, figsize=(COL, 1.8), sharey=True, gridspec_kw=dict(wspace=0.1))
for ax, k in zip(axes, panels):
    sc = test_s[e12_names[k]]
    parts = ax.violinplot([sc[y == 0], sc[y == 1]], showmedians=True, showextrema=False, widths=0.8)
    for body in parts["bodies"]:
        body.set_facecolor(COLORS[k[1]] if k[0] == "E2" else "#888888")
        body.set_edgecolor("none")
        body.set_alpha(0.5)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(1.2)
    auc = e12[(e12.experimento == k[0]) & (e12.init == k[1])]["auc_teste"].item()
    ax.set_title(f"{k[0]} · {LABELS[k[1]].split(' ')[0]}\nAUC {br(auc)}")
    ax.set_xticks([1, 2], ["Sem", "Com"])
    ax.set_ylim(0, 1)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.yaxis.set_major_formatter(num(1))
axes[0].set_ylabel("Probabilidade prevista")
axes[1].set_xlabel("Cardiomegalia real")
save(fig, "distribuicao_notas")

# curvas de treino: AUC de validação por passo; o ponto marca o melhor passo (checkpoint avaliado no teste)
fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True, gridspec_kw=dict(wspace=0.12))
for ax, frac in zip(axes, roc_fracs):
    for init in inits:
        for s in seeds:
            c = pd.read_csv(RESULTS / "curves" / f"{key(init, frac, s)}.csv")
            best = c.loc[c.auc_val.idxmax()]
            ax.plot(c.passo, c.auc_val, LINES[init], color=COLORS[init], lw=0.7, alpha=0.55,
                    label=LABELS[init].split(" ")[0] if s == seeds[0] else None)
            ax.plot(best.passo, best.auc_val, MARKERS[init], color=COLORS[init], ms=3.5, mec="white", mew=0.5)
    ax.set_title(f"{int(round(frac * 100))}% do treino")
    ax.set_xlabel("Passo de otimização")
    ax.set_xlim(0, cfg["treino"]["max_passos"])
    ax.set_xticks([0, 1000, 2000], ["0", "1.000", "2.000"])
    ax.yaxis.set_major_formatter(num(1))
axes[0].set_ylabel("AUC na validação")
handles, labels = axes[1].get_legend_handles_labels()
handles.append(plt.Line2D([], [], marker="o", ls="", color="#555555", ms=3.5))
labels.append("melhor passo")
axes[1].legend(handles, labels, loc="lower right", frameon=False, fontsize=7, handlelength=1.6, borderaxespad=0.2)
save(fig, "curvas_treino")

print("\nnúmero-resumo:", numero)
