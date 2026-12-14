"""
04_figures.py -- publication figures (300 dpi, Elsevier geometry).

fig1  structure of the corpus          fig4  SHAP summary, rejection model
fig2  validation scheme                fig5  dependence + design grid
fig3  CP identity                      fig6  non-identifiability of the split
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BASE = Path(__file__).resolve().parents[1]
DATA, RES, FIG = BASE / "data", BASE / "results", BASE / "figures"
FIG.mkdir(exist_ok=True)

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "axes.grid": False, "legend.frameon": False,
})

C = {"operation": "#3B6EA5", "polarization": "#DD8452", "chemistry": "#55A868",
     "structure": "#8172B3", "modification": "#C44E52", "recording": "#8C7B6B"}
LBL = {"operation": "operation", "polarization": "polarisation (CP)",
       "chemistry": "chemistry", "structure": "structure",
       "modification": "modification", "recording": "recording metadata"}

df = pd.read_csv(DATA / "omd_v2.csv", encoding="utf-8-sig")
meta = json.load(open(DATA / "dataset_meta.json", encoding="utf-8"))
GROUPS, FEATURES = meta["groups"], meta["features"]
ex = json.load(open(RES / "explain.json", encoding="utf-8"))
vd = json.load(open(RES / "variance_decomp.json", encoding="utf-8"))
idc = json.load(open(RES / "identity_check.json", encoding="utf-8"))
tp = pd.read_csv(RES / "target_probe2.csv")
cv = pd.read_csv(RES / "cv_results.csv")
dm = np.load(RES / "design_map.npz")
idn = np.load(RES / "identity.npz")
sh = np.load(RES / "shap_Robs.npz")
y = df["Robs"].to_numpy(float)


def letter(ax, s, dx=-0.17, dy=1.13):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", va="top", ha="left")


# ------------------------------------------------------------------ fig 1
fig = plt.figure(figsize=(190 * MM, 150 * MM))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.30)

ax = fig.add_subplot(gs[0, 0])
sz = df.groupby("ref").size().sort_values(ascending=False).to_numpy()
ax.plot(np.arange(1, len(sz) + 1), sz, color="#2B2B2B", lw=0.9)
ax.fill_between(np.arange(1, len(sz) + 1), 1, sz, color="#2B2B2B", alpha=0.12, lw=0)
for i in range(3):
    ax.annotate(f"{sz[i]}", (i + 1, sz[i]), textcoords="offset points",
                xytext=(4, 3), fontsize=6)
ax.set_yscale("log"), ax.set_xscale("log")
ax.set_xlim(0.8, 220), ax.set_ylim(0.8, 80)
ax.set_xlabel("study rank"), ax.set_ylabel("records per study")
ax.set_title(f"{len(sz)} studies, {len(df)} records", pad=3)
ax.axhline(1, color="0.7", lw=0.5, ls=":")
ax.text(1.5, 1.25, "one record", fontsize=5.8, color="0.45")
letter(ax, "a")

ax = fig.add_subplot(gs[0, 1])
names = [("Robs", "rejection\n$R_{obs}$"), ("log10A", "water perm.\n$\\log_{10}A$"),
         ("log10B", "salt perm.\n$\\log_{10}B$")]
btw = [vd[k]["between_share"] for k, _ in names]
wth = [1 - b for b in btw]
xp = np.arange(len(names))
ax.bar(xp, btw, 0.52, color="#3B6EA5", label="between studies")
ax.bar(xp, wth, 0.52, bottom=btw, color="#C9D6E4", label="within studies")
for i, b in enumerate(btw):
    ax.text(i, b / 2, f"{b*100:.0f}%", ha="center", va="center",
            color="white", fontsize=7, fontweight="bold")
    ax.text(i, b + wth[i] / 2, f"{wth[i]*100:.0f}%", ha="center", va="center",
            color="#444", fontsize=6.5)
ax.set_xticks(xp), ax.set_xticklabels([n for _, n in names])
ax.set_ylabel("share of total sum of squares"), ax.set_ylim(0, 1.32)
ax.set_yticks([0, .25, .5, .75, 1])
ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1"])
ax.legend(loc="upper center", ncol=2, handlelength=1.0, columnspacing=1.0,
          borderpad=0.2)
ax.set_title("variance decomposition", pad=3)
letter(ax, "b")

ax = fig.add_subplot(gs[1, 0])
ax.hist(df["Robs"], bins=np.arange(0, 102, 2), color="#8FB0CE",
        edgecolor="white", lw=0.4)
ax.axvline(98, color="#C44E52", lw=1.0, ls="--")
ax.annotate(f"cut at $R_{{obs}}$ < 98% would\ndiscard {(df['Robs'] >= 98).sum()} records", (98, 300),
            xytext=(3, 318), fontsize=6, color="#C44E52", ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color="#C44E52", lw=0.6,
                            shrinkA=0, shrinkB=2))
ax.annotate(f"{(df['Robs'] > 99).sum()} records above 99%,\ninvisible to a two-digit\nrejection criterion",
            (99.2, 226), xytext=(4, 215), fontsize=6, color="0.35",
            ha="left", va="center",
            arrowprops=dict(arrowstyle="->", color="0.45", lw=0.6,
                            shrinkA=0, shrinkB=2))
ax.set_xlabel("salt rejection $R_{obs}$ (%)"), ax.set_ylabel("records")
ax.set_xlim(0, 101), ax.set_ylim(0, 340)
ax.set_title(f"median {np.median(df['Robs']):.1f}%,  IQR "
             f"{np.percentile(df['Robs'],25):.1f}\u2013{np.percentile(df['Robs'],75):.1f}%", pad=3)
letter(ax, "c")

ax = fig.add_subplot(gs[1, 1])
pe = np.array([0, 10, 15, 18, 22, 30, 45, 60, 105])
ne = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.6])
Pv, Nv = df["hydraulicP"].to_numpy(float), df["NaCl_M"].to_numpy(float)
cnt = np.histogram2d(Pv, Nv, bins=[pe, ne])[0]
im = ax.pcolormesh(ne, pe, np.ma.masked_less(cnt, 0.5), cmap="viridis",
                   norm=matplotlib.colors.LogNorm(1, 600),
                   shading="flat", edgecolors="white", linewidth=0.3)

ax.axhline(20, color="white", lw=0.6, ls=":")
ax.text(0.985, 0.03, "colour = records per cell", transform=ax.transAxes, fontsize=5.2, color="0.35", ha="right")
ax.set_xlabel("NaCl concentration (M)"), ax.set_ylabel("hydraulic pressure (bar)")
ax.set_xlim(0, 0.62), ax.set_ylim(0, 105)
cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.045)
cb.set_label("records", fontsize=6), cb.ax.tick_params(labelsize=5.5)
ax.set_title(f"design space: {int((df['hydraulicP'] == 20).sum())} records at exactly 20 bar", pad=3)
letter(ax, "d")

fig.savefig(FIG / "fig1_corpus.png")
plt.close(fig)

# ------------------------------------------------------------------ fig 2
fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 82 * MM), gridspec_kw=dict(wspace=0.28))

# (a) four model classes, rejection, random vs grouped
ax = axes[0]
models = ["XGBoost", "RandomForest", "Ridge", "Median-baseline"]
shorts = ["XGBoost", "Random\nforest", "Ridge", "Median\nbaseline"]
vals_r, vals_g = [], []
for m in models:
    v = cv[(cv.model == m) & (cv.subset == "full")]
    vals_r.append(float(v[v.scheme == "random_"].r2_mean.iloc[0]))
    vals_g.append(float(v[v.scheme == "grouped"].r2_mean.iloc[0]))
xs = np.arange(len(models))
ax.bar(xs - 0.19, vals_r, 0.36, color="#C44E52", label="random 5-fold")
ax.bar(xs + 0.19, vals_g, 0.36, color="#3B6EA5", label="study-grouped 5-fold")
for i, (a, b) in enumerate(zip(vals_r, vals_g)):
    ax.text(i - 0.19, a + 0.015, f"{a:.2f}", ha="center", fontsize=5.8)
    ax.text(i + 0.19, b + 0.015, f"{b:.2f}", ha="center", fontsize=5.8)
ax.axhline(0, color="0.4", lw=0.5)


ax.set_xticks(xs), ax.set_xticklabels(shorts)
ax.set_ylabel("$R^2$ (pooled out-of-fold)")
ax.set_ylim(-0.22, 0.74)
ax.legend(loc="upper left", handlelength=1.1, fontsize=5.8, borderpad=0.2)
ax.set_title("rejection $R_{obs}$", pad=3)
letter(ax, "a")

# (b) one learner, three targets
ax = axes[1]
tg = [("Robs", "$R_{obs}$"), ("log10A", "$\\log_{10}A$"), ("log10B", "$\\log_{10}B$")]
vr, vg = [], []
for t, _ in tg:
    s = tp[(tp.target == t) & (tp.features == "all")]
    vr.append(float(s[s.validation == "KFold"].r2.iloc[0]))
    vg.append(float(s[s.validation == "GroupKFold"].r2.iloc[0]))
xs = np.arange(len(tg))
ax.bar(xs - 0.19, vr, 0.36, color="#C44E52", label="random 5-fold")
ax.bar(xs + 0.19, vg, 0.36, color="#3B6EA5", label="study-grouped 5-fold")
for i, (a, b) in enumerate(zip(vr, vg)):
    ax.text(i - 0.19, a + 0.015, f"{a:.2f}", ha="center", fontsize=5.8)
    ax.text(i + 0.19, b + 0.015, f"{b:.2f}", ha="center", fontsize=5.8)
ax.axhline(0, color="0.4", lw=0.5)
ax.set_xticks(xs), ax.set_xticklabels([n for _, n in tg])
ax.set_ylabel("$R^2$ (pooled out-of-fold)")
ax.set_ylim(-0.22, 1.16)
ax.legend(loc="upper left", handlelength=1.1, fontsize=5.8,
          borderpad=0.2, borderaxespad=0.6)
ax.set_title("same features, three targets (XGBoost)", pad=3)
letter(ax, "b")
fig.savefig(FIG / "fig2_validation.png")
plt.close(fig)

# ------------------------------------------------------------------ fig 3
fig = plt.figure(figsize=(190 * MM, 70 * MM))
gs = fig.add_gridspec(1, 3, wspace=0.34, width_ratios=[1.15, 0.85, 0.95])

ax = fig.add_subplot(gs[0, 0])
m = np.isfinite(idn["A_id"]) & np.isfinite(idn["A"]) & (idn["A_id"] > 0) & (idn["A"] > 0)
der = idn["der"][m]
ax.scatter(idn["A"][m][~der], idn["A_id"][m][~der], s=3, c="#8C7B6B", alpha=0.45,
           lw=0, label="CP as reported")
ax.scatter(idn["A"][m][der], idn["A_id"][m][der], s=3, c="#3B6EA5", alpha=0.40,
           lw=0, label="CP derived, $k_f=100$")
lim = np.array([1e-2, 40])
ax.plot(lim, lim, color="0.2", lw=0.7, ls="--")
ax.set_xscale("log"), ax.set_yscale("log")
ax.set_xlim(lim), ax.set_ylim(lim)
ax.set_xlabel("reported $A$ (L m$^{-2}$ h$^{-1}$ bar$^{-1}$)")
ax.set_ylabel("$k_f\\ln(CP)/(\\Delta P-\\Delta\\pi)$")
ax.text(0.04, 0.96, f"$r=0.92$\nmedian err. 2.2%", transform=ax.transAxes,
        va="top", fontsize=6.5)
ax.legend(loc="lower right", handletextpad=0.3, markerscale=2.2)
ax.set_title("identity reproduces $A$", pad=5)
letter(ax, "a")

ax = fig.add_subplot(gs[0, 1])
kf = idn["kf_needed"]
kf = kf[np.isfinite(kf) & (kf > 20) & (kf < 400)]
ax.hist(kf, bins=np.arange(20, 400, 10), color="#DD8452", edgecolor="white", lw=0.3)
ax.axvline(100, color="0.2", lw=0.9, ls="--")
ax.annotate("assumed\n$k_f=100$", (100, ax.get_ylim()[1] * 0.86), xytext=(8, 0),
            textcoords="offset points", fontsize=6, va="top")
ax.set_xlabel("$A\\,\\Delta P/\\ln(CP)$")
ax.set_ylabel("records")
ax.set_title("implied $k_f$ = 104 [101, 121]", pad=5)
letter(ax, "b")

ax = fig.add_subplot(gs[0, 2])
targets = ["Robs", "log10A", "log10B"]
allv, desc = [], []
for t in targets:
    a = tp[(tp.target == t) & (tp.features == "all") & (tp.validation == "GroupKFold")].r2.iloc[0]
    d = tp[(tp.target == t) & (tp.features == "descriptors+recording") &
           (tp.validation == "GroupKFold")].r2.iloc[0]
    allv.append(a), desc.append(d)
xp = np.arange(len(targets))
ax.bar(xp - 0.19, allv, 0.36, color="#3B6EA5", label="all 29 features")
ax.bar(xp + 0.19, desc, 0.36, color="#B9C4CF", label="membrane descriptors only")
for i, (a, d) in enumerate(zip(allv, desc)):
    ax.text(i - 0.19, a + 0.02, f"{a:+.2f}", ha="center", fontsize=5.8)
    ax.text(i + 0.19, d + 0.02, f"{d:+.2f}", ha="center", fontsize=5.8)
ax.axhline(0, color="0.4", lw=0.5)
ax.set_xticks(xp)
ax.set_xticklabels(["$R_{obs}$", "$\\log_{10}A$", "$\\log_{10}B$"])
ax.set_ylabel("grouped $R^2$"), ax.set_ylim(-0.22, 0.90)
ax.legend(loc="upper left", handlelength=1.0, fontsize=5.8, borderpad=0.2)
ax.annotate("no transferable\nskill", (1.20, 0.02), xytext=(46, 72),
            textcoords="offset points", fontsize=5.8, ha="center", color="#C44E52",
            arrowprops=dict(arrowstyle="->", color="#C44E52", lw=0.6))
ax.set_title("when CP is excluded", pad=5)
letter(ax, "c")
fig.savefig(FIG / "fig3_identity.png")
plt.close(fig)
print("fig1-3 done")

# ------------------------------------------------------------------ fig 4 (beeswarm)
import shap
vals = sh["shap"]
Xm = sh["X"]
pretty = {"hydraulicP": "pressure (bar)", "NaCl_M": "NaCl (M)", "CP": "CP",
          "filt_deadend": "dead-end", "filt_crossflow": "cross-flow",
          "filt_not_recorded": "mode not recorded"}
names = [pretty.get(f, f.replace("modification__", "mod: ")
                    .replace("chemistry__", "chem: ")
                    .replace("structure__", "struct: ").replace("_", " "))
         for f in FEATURES]
ex_ = shap.Explanation(values=vals, data=Xm, feature_names=names,
                       base_values=np.zeros(len(vals)))
fig = plt.figure(figsize=(95 * MM, 100 * MM))
shap.plots.beeswarm(ex_, max_display=12, show=False, s=2.0, alpha=0.8,
                    color_bar_label="feature value", plot_size=None)
fig = plt.gcf()
fig.set_size_inches(95 * MM, 100 * MM)
ax = plt.gca()
ax.set_xlabel("SHAP value (percentage points of $R_{obs}$)", fontsize=7)
ax.tick_params(axis="both", labelsize=5.8)
for tl in ax.get_yticklabels():
    tl.set_fontsize(5.8)
for cax in fig.axes:
    if cax is not ax:
        cax.tick_params(labelsize=5.0)
        cax.yaxis.label.set_size(5.8)
fig.savefig(FIG / "fig4_shap_summary.png")
plt.close(fig)
print("fig4 done")

# ------------------------------------------------------------------ fig 5
fig = plt.figure(figsize=(190 * MM, 92 * MM))
gs = fig.add_gridspec(2, 3, height_ratios=[3.2, 1], hspace=0.06, wspace=0.28)
panels = [("hydraulicP", "hydraulic pressure (bar)", "chemistry__polyamide",
           "chem: polyamide in red", np.arange(0, 106, 2.5), "a"),
          ("CP", "concentration polarisation, CP", "chemistry__polyamide",
           "chem: polyamide in red", np.arange(1.0, 4.8, 0.07), "b"),
          ("NaCl_M", "NaCl concentration (M)", "filt_deadend",
           "dead-end in red", np.arange(0, 0.63, 0.007), "c")]
for j, (f, xl, ck, cl, bins, lt) in enumerate(panels):
    x, s = dm[f"x_{f}"], dm[f"s_{f}"]
    c = dm["filt_deadend"] if ck == "filt_deadend" else dm[f"c_{f}_{ck}"]
    ax = fig.add_subplot(gs[0, j])
    ax.scatter(x[c == 0], s[c == 0], s=3.0, c="#3B6EA5", alpha=0.45, lw=0)
    ax.scatter(x[c == 1], s[c == 1], s=3.0, c="#C44E52", alpha=0.60, lw=0)
    ax.axhline(0, color="0.55", lw=0.5, ls=":")
    ax.set_ylabel("SHAP for $R_{obs}$ (pp)" if j == 0 else "")
    ax.set_title(cl, pad=3, fontsize=6.6)
    ax.tick_params(labelbottom=False)
    letter(ax, lt, dx=-0.20, dy=1.14)
    axr = fig.add_subplot(gs[1, j], sharex=ax)
    axr.hist(x, bins=bins, color="0.62", lw=0)
    axr.set_xlabel(xl)
    axr.set_ylabel("count" if j == 0 else "")
    axr.set_yticks([])
    axr.spines["left"].set_visible(False)
    axr.tick_params(labelsize=5.6)
    axr.set_ylim(0, None)
fig.savefig(FIG / "fig5_dependence.png")
plt.close(fig)
print("fig5 done")
# ------------------------------------------------------------------ fig 6
fig, ax = plt.subplots(figsize=(95 * MM, 80 * MM))
base = {k: ex["Robs"]["shares"][k]["share"] for k in GROUPS}
loro = ex["loro"]
big = loro[0]
conf = {
    "baseline": base,
    "CP removed": ex["ablations"]["drop_CP"],
    "$R_{obs}<98\\%$ subset": ex["ablations"]["truncated_robs98"]["shares"],
    f"largest study removed\n(n={big['n_removed']})": {k: big[f"share_{k}"] for k in GROUPS},
}
keys = ["operation", "polarization", "chemistry", "modification"]
w = 0.20
for i, (nm, d) in enumerate(conf.items()):
    xs = np.arange(len(keys)) + (i - 1.5) * w
    vals = [d[k] for k in keys]
    ax.bar(xs, vals, w, color=["#3B6EA5", "#7C9CBF", "#DD8452", "#E8B48D"][i],
           label=nm, edgecolor="white", lw=0.3)
    for xx, vv in zip(xs, vals):
        if vv < 0.006:
            ax.text(xx, 0.008, "0", ha="center", va="bottom", fontsize=5.2,
                    color="#C44E52")
ax.set_xticks(np.arange(len(keys)))
ax.set_xticklabels(["operation", "polarisation", "chemistry", "modification"])
ax.set_ylabel("share of total mean $|$SHAP$|$")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=5.8,
          handlelength=1.0, columnspacing=1.0)
ax.annotate("34% $\\rightarrow$ 9%", (2 + 0.0 * w, 0.375), xytext=(2.55, 0.46),
            fontsize=6, color="#C44E52",
            arrowprops=dict(arrowstyle="->", color="#C44E52", lw=0.7))
ax.set_ylim(0, 0.52)
fig.savefig(FIG / "fig6_nonidentifiable.png")
plt.close(fig)
print("fig6 done")
