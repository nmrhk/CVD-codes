# =====================================================================================
#  Figures of the Correction to: Kahraman A (2025) Front. Artif. Intell. 8:1694450
#  Draws Figure 1, Figure 2, Supplementary Figure 1 and Supplementary Figure 2.
#
#  Needs, beside this file: 253k70k7.csv, cardio_train.csv and test_set_predictions.csv
#  (the last one is written by corrected_analysis.py and is also provided in results/).
#  Requires numpy, pandas, scikit-learn and matplotlib.
# =====================================================================================
import os, sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

def find(name):
    here = os.path.dirname(os.path.abspath(sys.argv[0])) if "__file__" in globals() else "."
    for folder in ("frontiers_correction_output", ".", here, os.path.join(here, "..", "results")):      # a new run comes first
        if os.path.exists(os.path.join(folder, name)): return os.path.join(folder, name)
    raise FileNotFoundError(f"{name} not found; put it beside this script.")

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left", "legend.fontsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "savefig.bbox": "tight"})
MODELS = ["Random Forest", "Gradient Boosting", "XGBoost", "LightGBM", "CatBoost", "Extra Trees", "HistGradientBoosting", "AdaBoost", "Deep NN", "Voting Classifier"]
P = pd.read_csv(find("test_set_predictions.csv")); y, source = P["y"].values, P["source_CVD"].values
prob = lambda model, arm: P[f"{model}|SMOTE={arm}"].values            # arm: "no" or "SMOTE"
letter = lambda ax, s: ax.text(-.13, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

# ---------------- Figure 1: ROC curves ----------------
colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#222222", "#56B4E9", "#A6761D", "#8E6BBF", "#E69F00", "#7F7F7F"]
styles = ["-", "--", "-.", ":", "-", "--", "-.", ":", "-", "--"]
short = lambda m: m.replace("HistGradientBoosting", "HistGradBoost").replace("Voting Classifier", "Voting")
fig, ax = plt.subplots(1, 2, figsize=(7.4, 4.7))
for a, arm, title in zip(ax, ("no", "SMOTE"), ("Trained without SMOTE", "Trained with SMOTE")):
    for m, c, ls in zip(MODELS, colors, styles):
        fpr, tpr, _ = roc_curve(y, prob(m, arm)); a.plot(fpr, tpr, ls=ls, color=c, lw=1.3, label=f"{short(m)} ({roc_auc_score(y, prob(m, arm)):.3f})")
    a.plot([0, 1], [0, 1], color="#9A9A9A", lw=.8); a.set(title=title, xlabel="False positive rate", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    a.legend(title="Model (test ROC AUC)", title_fontsize=7, fontsize=7, loc="upper center", bbox_to_anchor=(.46, -.17), ncols=2, handlelength=2, columnspacing=.8, handletextpad=.4)
ax[0].set_ylabel("True positive rate"); letter(ax[0], "a"); letter(ax[1], "b"); fig.subplots_adjust(left=.07, right=.99, bottom=.34, top=.94, wspace=.24)
fig.savefig("figure1_corrected.png"); plt.close(fig)

# ---------------- Figure 2: confusion matrices, threshold 0.50 ----------------
fig, ax = plt.subplots(4, 5, figsize=(7.2, 6.98), constrained_layout=True)
for j, arm in enumerate(("no", "SMOTE")):
    for i, m in enumerate(MODELS):
        a = ax[2 * j + i // 5, i % 5]; t = (prob(m, arm) >= .5).astype(int)
        M = np.array([[np.sum((y == u) & (t == v)) for v in (0, 1)] for u in (0, 1)]); share = M / M.sum(1, keepdims=True)
        a.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for u in (0, 1):
            for v in (0, 1): a.text(v, u, f"{M[u, v]:,}", ha="center", va="center", fontsize=7, color="white" if share[u, v] > .55 else "black")
        a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.tick_params(length=0); a.spines[:].set_visible(False); a.set_title(m.replace("HistGradientBoosting", "HistGradBoost"), fontsize=8)
        if i % 5 == 0: a.set_ylabel(("No SMOTE" if arm == "no" else "SMOTE") + "\nTrue class", fontsize=7)
        if j == 1 and i // 5 == 1: a.set_xlabel("Predicted class", fontsize=7)
fig.savefig("figure2_corrected.png"); plt.close(fig)

# ---------------- Supplementary Figure 1: variables by source, before outlier removal ----------------
merged, raw = pd.read_csv(find("253k70k7.csv")), pd.read_csv(find("cardio_train.csv"), sep=";"); n = len(raw)
merged["BMI"] = np.r_[(raw.weight / (raw.height / 100) ** 2).values, merged.BMI.values[n:] / 10]
merged.loc[:n - 1, "HighBP"] = ((raw.ap_hi >= 140) | (raw.ap_lo >= 90)).astype(int).values
CVD, BRFSS = merged.iloc[:n], merged.iloc[n:]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.35]))
for D, c, ls in ((BRFSS, "#0072B2", "-"), (CVD, "#D55E00", "--")):
    w = np.full(len(D), 100 / len(D)); ax[0].hist(D.age, bins=np.arange(18, 92, 5), weights=w, histtype="step", color=c, ls=ls, lw=1.5); ax[1].hist(D.BMI, bins=np.arange(12, 62, 2), weights=w, histtype="step", color=c, ls=ls, lw=1.5)
ax[0].set(title="Age", xlabel="Age (years)", ylabel="Records in source (%)"); ax[1].set(title="Body mass index", xlabel="BMI (kg/m²)")
names = ["CVD present", "High glucose", "High cholesterol", "High blood pressure", "Physically active", "Alcohol", "Smoker", "Male"]
share = lambda D: 100 * np.array([D.cardio.mean(), D.gluc.mean(), D.cholesterol.mean(), D.HighBP.mean(), D.active.mean(), D.alco.mean(), D.smoke.mean(), (D.gender == 2).mean()])
pos = np.arange(8); ax[2].barh(pos + .2, share(BRFSS), .38, color="#0072B2", label="BRFSS"); ax[2].barh(pos - .2, share(CVD), .38, color="#D55E00", hatch="///", edgecolor="white", lw=0, label="CVD")
ax[2].set_yticks(pos); ax[2].set_yticklabels(names); ax[2].set(title="Binary variables", xlabel="Records in source (%)", xlim=(0, 100))
fig.legend(*ax[2].get_legend_handles_labels(), loc="lower center", ncols=2, bbox_to_anchor=(.5, -.04))
for a, s in zip(ax, "abc"): letter(a, s)
fig.tight_layout(rect=(0, .05, 1, 1)); fig.savefig("figureS1_corrected.png"); plt.close(fig)

# ---------------- Supplementary Figure 2: ROC and PR curves by source, CatBoost with SMOTE ----------------
q = prob("CatBoost", "SMOTE"); fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
for mask, name, c, ls in ((y >= 0, "Pooled", "#222222", "-"), (source == 0, "BRFSS", "#0072B2", "--"), (source == 1, "CVD", "#D55E00", "-.")):
    fpr, tpr, _ = roc_curve(y[mask], q[mask]); pr, rc, _ = precision_recall_curve(y[mask], q[mask])
    ax[0].plot(fpr, tpr, ls, color=c, lw=1.5, label=f"{name} (AUC {roc_auc_score(y[mask], q[mask]):.3f})")
    ax[1].plot(rc[:-1], pr[:-1], ls, color=c, lw=1.5, label=f"{name} (AP {average_precision_score(y[mask], q[mask]):.3f}; prevalence {y[mask].mean():.3f})")
ax[0].plot([0, 1], [0, 1], color="#9A9A9A", lw=.8); ax[0].set(title="ROC", xlabel="False positive rate", ylabel="True positive rate"); ax[0].legend(loc="lower right")
ax[1].set(title="Precision-recall", xlabel="Recall", ylabel="Precision", ylim=(-.03, 1.35)); ax[1].set_yticks(np.arange(0, 1.01, .2)); ax[1].legend(loc="upper right")
letter(ax[0], "a"); letter(ax[1], "b"); fig.tight_layout(); fig.savefig("figureS2_corrected.png"); plt.close(fig)
print("Saved: figure1_corrected.png, figure2_corrected.png, figureS1_corrected.png, figureS2_corrected.png")
