"""Reproduce every figure in README 'Results at a glance' from the committed tables.

Run from the repository root:  python figures/make_figures.py
Only numbers already stored in outputs/ and corrosion/outputs/ are drawn; the asserts
check the values quoted in README.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt  # noqa: E402
from style import OI, W1, W2, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTS = ROOT / "outputs"
COUT = ROOT / "corrosion" / "outputs"


def near(a, b, tol=5e-4):
    assert abs(a - b) <= tol, (a, b)


# --------------------------------------------------------------------------- 1
def fig_protocol_gap():
    rnd = pd.read_csv(OUTS / "nb06_random_split_comparison.csv").set_index("Model")
    grp = pd.read_csv(OUTS / "nb06_groupcv_comparison.csv").set_index("Model")
    pairs = [(m, "Random Forest" if m == "Random Forest (untuned)" else m) for m in grp.index]
    # headline numbers quoted in the README
    near(rnd.loc["Random Forest", "R2"], 0.801)
    near(grp.loc["LightGBM (tuned)", "GroupCV R2 mean"], 0.373)
    near(grp.loc["LightGBM (tuned)", "GroupCV RMSE mean"], 321, 0.5)
    labels = [g.replace(" (tuned)", "\n(tuned)").replace(" (untuned)", "\n(untuned)") for g, _ in pairs]
    x = np.arange(len(pairs))
    w = 0.38
    fig, ax = plt.subplots(figsize=(W2, 58 / 25.4))
    ax.bar(x - w / 2, [rnd.loc[r, "R2"] for _, r in pairs], w, color=OI["sky"], label="Random 80/20 split (one split)")
    ax.bar(
        x + w / 2,
        grp["GroupCV R2 mean"],
        w,
        yerr=grp["GroupCV R2 std"],
        capsize=2,
        error_kw={"elinewidth": 0.5, "capthick": 0.5},
        color=OI["vermillion"],
        label="5-fold GroupKFold by DOI (mean $\\pm$ SD)",
    )
    for xi, (_, r) in zip(x, pairs):
        ax.text(xi - w / 2, rnd.loc[r, "R2"] + 0.01, f"{rnd.loc[r, 'R2']:.3f}", ha="center", va="bottom", fontsize=6)
    for xi, (g, _) in zip(x, pairs):
        ax.text(
            xi + w / 2,
            grp.loc[g, "GroupCV R2 mean"] + grp.loc[g, "GroupCV R2 std"] + 0.01,
            f"{grp.loc[g, 'GroupCV R2 mean']:.3f}",
            ha="center",
            va="bottom",
            fontsize=6,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel("Coefficient of determination $R^2$ (–)")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    save(fig, "fig1_random_vs_grouped_cv")


# --------------------------------------------------------------------------- 2
def fig_lofo_heatmap():
    d = pd.read_csv(OUTS / "nb06_lofo_comparison.csv")
    near(d[(d.Family.str.startswith("Advanced")) & (d.Model == "LightGBM (tuned)")].R2.iloc[0], 0.278)
    piv = d.pivot(index="Family", columns="Model", values="R2")
    nfam = d.groupby("Family").n.first()
    order = ["Random Forest (untuned)", "Random Forest (tuned)", "HistGB (tuned)", "XGBoost (tuned)", "LightGBM (tuned)", "CatBoost (tuned)"]
    piv = piv[order]
    fam_lab = [f"{f.replace('Fe-based alloys without further subdivision', 'Fe-based, unspecified')} (n = {nfam[f]:,})" for f in piv.index]
    fig, ax = plt.subplots(figsize=(W2, 52 / 25.4))
    im = ax.imshow(piv.values, cmap="viridis", vmin=-1.4, vmax=0.6, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v < 0.2 else "black")
    ax.set_xticks(range(len(order)), [o.replace(" (", "\n(") for o in order])
    ax.set_yticks(range(len(fam_lab)), fam_lab)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
    cb.set_label("Hold-out $R^2$ (–)")
    cb.outline.set_linewidth(0.5)
    save(fig, "fig2_leave_one_family_out")


# --------------------------------------------------------------------------- 3
def fig_subfamily():
    d = pd.read_csv(OUTS / "nb07c_groupcv_comparison.csv")
    models = ["Random Forest", "HistGB", "XGBoost", "LightGBM"]
    near(d[(d.Setting == "with_sub") & (d.Target == "yield_strength") & (d.Model == "XGBoost")]["GroupCV R2 mean"].iloc[0], 0.393)
    fig, axes = plt.subplots(1, 2, figsize=(W2, 52 / 25.4), sharey=True)
    x = np.arange(len(models))
    w = 0.38
    for ax, tgt, ttl in zip(axes, ["yield_strength", "tensile_strength"], ["Yield strength", "Tensile strength"]):
        for k, (st, col, lab) in enumerate([("without_sub", OI["grey"], "Without sub-family feature"), ("with_sub", OI["blue"], "With sub-family feature")]):
            s = d[(d.Setting == st) & (d.Target == tgt)].set_index("Model").loc[models]
            ax.bar(x + (k - 0.5) * w, s["GroupCV R2 mean"], w, yerr=s["GroupCV R2 std"], capsize=2, color=col, label=lab, error_kw={"elinewidth": 0.5, "capthick": 0.5})
        ax.set_xticks(x, models)
        ax.set_title("")
        ax.text(0.03, 0.95, ttl, transform=ax.transAxes, va="top", fontsize=7)
    axes[0].set_ylabel("GroupKFold $R^2$ (–), mean $\\pm$ SD")
    axes[0].set_ylim(0, 0.65)
    axes[0].text(-0.0, 1.02, "(a)", transform=axes[0].transAxes, fontweight="bold", fontsize=8, ha="right")
    axes[1].text(-0.0, 1.02, "(b)", transform=axes[1].transAxes, fontweight="bold", fontsize=8, ha="right")
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.92))
    save(fig, "fig3_subfamily_feature")


# --------------------------------------------------------------------------- 4
def fig_no_fe():
    d = pd.read_csv(OUTS / "nb07d_groupcv_comparison.csv")
    d = d[(d.Target == "yield_strength") & (d.Model == "XGBoost")]
    subsets = ["all", "4-family", "Fe-based only"]
    n = d[d.Setting == "control"].set_index("TestRows").n_test
    near(d[(d.Setting == "control") & (d.TestRows == "all")]["GroupCV R2 mean"].iloc[0], 0.387)
    x = np.arange(len(subsets))
    w = 0.38
    fig, ax = plt.subplots(figsize=(W1, 52 / 25.4))
    for k, (st, col, lab) in enumerate([("control", OI["blue"], "Trained on all families"), ("no_fe", OI["orange"], "Trained without Fe-based")]):
        s = d[d.Setting == st].set_index("TestRows").loc[subsets]
        ax.bar(x + (k - 0.5) * w, s["GroupCV R2 mean"], w, yerr=s["GroupCV R2 std"], capsize=2, color=col, label=lab, error_kw={"elinewidth": 0.5, "capthick": 0.5})
    ax.set_xticks(x, [f"{s.replace('all', 'All rows')}\n(n = {n[s]:,})" for s in subsets])
    ax.set_xlabel("Rows used for testing")
    ax.set_ylabel("GroupKFold $R^2$ (–), mean $\\pm$ SD")
    ax.set_ylim(0, 0.6)
    ax.legend(loc="upper right", fontsize=6.5)
    save(fig, "fig4_train_without_fe_based")


# --------------------------------------------------------------------------- 5
def fig_corrosion_gap():
    r = pd.read_csv(COUT / "nb03_random_split_comparison.csv").set_index("Model")
    g = pd.read_csv(COUT / "nb04_groupcv_comparison.csv").set_index("Model")
    near(r.loc["XGBoost", "R2"], 0.923)
    near(g.loc["XGBoost", "R2"], 0.547)
    models = ["Ridge", "Random Forest", "HistGB", "XGBoost", "LightGBM"]
    short = ["Ridge", "RF", "HistGB", "XGBoost", "LightGBM"]
    x = np.arange(len(models))
    w = 0.38
    fig, ax = plt.subplots(figsize=(W1, 52 / 25.4))
    ax.bar(x - w / 2, r.loc[models, "R2"], w, color=OI["sky"], label="Random 80/20 split")
    ax.bar(x + w / 2, g.loc[models, "R2"], w, color=OI["vermillion"], label="5-fold GroupKFold by study")
    for xi, m in zip(x, models):
        ax.text(xi - w / 2, r.loc[m, "R2"] + 0.01, f"{r.loc[m, 'R2']:.2f}", ha="center", fontsize=6)
        ax.text(xi + w / 2, g.loc[m, "R2"] + 0.01, f"{g.loc[m, 'R2']:.2f}", ha="center", fontsize=6)
    ax.set_xticks(x, short)
    ax.set_ylabel("Coefficient of determination $R^2$ (–)")
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper left", fontsize=6.5, ncol=1)
    save(fig, "fig5_corrosion_random_vs_grouped")


# --------------------------------------------------------------------------- 6
def fig_corrosion_loso():
    d = pd.read_csv(COUT / "nb04_loso_by_study.csv", encoding="utf-8").sort_values("RMSE_MPa")
    assert d.n.sum() == 1353 and len(d) == 26
    # "This Study (2023)" is the database's own label for the Matthews et al. (2024) program (corrosion/docs/REFERENCES.md)
    d["study"] = d.study.replace({"This Study (2023)": "Matthews et al. (2024)"})
    info = json.load(open(COUT / "nb04_best_model_info.json"))
    loso = info["loso"]["RMSE_MPa"]
    near(info["loso"]["R2"], 0.537, 5e-4)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(W1, 105 / 25.4))
    ax.barh(y, d.RMSE_MPa, color=OI["blue"], height=0.7)
    ax.axvline(loso, color=OI["vermillion"], lw=0.8, ls="--")
    ax.text(loso + 2, -0.9, f"All studies pooled: {loso:.1f} MPa", color=OI["vermillion"], fontsize=6.5, va="bottom")
    ax.set_yticks(y, [f"{s} (n = {n})" for s, n in zip(d.study, d.n)], fontsize=6)
    ax.invert_yaxis()
    ax.set_ylim(len(d) - 0.4, -1.8)
    ax.set_xlabel("Leave-one-study-out RMSE (MPa)")
    save(fig, "fig6_corrosion_leave_one_study_out")


if __name__ == "__main__":
    fig_protocol_gap()
    fig_lofo_heatmap()
    fig_subfamily()
    fig_no_fe()
    fig_corrosion_gap()
    fig_corrosion_loso()
    print("ok")
