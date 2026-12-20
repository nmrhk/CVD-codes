# =====================================================================================
#  Analyses by data source for the Correction of: Kahraman A (2025) Front. Artif. Intell. 8:1694450
#
#   1) T6: ROC AUC with 95% CI, recall and specificity at 0.50 within each source, for every
#      model of the corrected analysis (from results/test_set_predictions.csv, no refitting)
#   2) T7: the same model and the same settings trained on BRFSS only, on the cardiovascular
#      disease dataset only, and on the merged training data; tested on the same records
#      (no SMOTE). Paired bootstrap differences in AUC.
#
#      The predictions of these models are written to source_comparison_predictions.csv.
#   3) Check of the BMI limits: the IQR rule applied to all records except the validation and
#      test records, and to 1,000 random 80% subsamples
#
#  The data preparation and the split are those of corrected_analysis.py. The script checks
#  that the test records are the same and that the merged models reproduce the stored results.
#
#  Usage: put 253k70k7.csv and cardio_train.csv beside this file and run it.
# =====================================================================================
import os
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

SEED, N_BOOT = 42, 1000
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("RESULTS_DIR", os.path.join(HERE, "..", "results"))
pred = pd.read_csv(os.path.join(RES, "test_set_predictions.csv"))
yte, kte = pred.y.to_numpy(), pred.source_CVD.to_numpy()
NAMES = {0: "BRFSS", 1: "CVD dataset"}

def fast_auc(y, p):
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]; n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
# bootstrap of the test records within each source; the same resamples are used for every model
rng = np.random.default_rng(SEED)
IDX = {k: [rng.choice(np.flatnonzero(kte == k), (kte == k).sum()) for _ in range(N_BOOT)] for k in (0, 1)}
boot = lambda p, k: np.array([fast_auc(yte[i], p[i]) for i in IDX[k]])
ci = lambda v: f"[{np.percentile(v, 2.5):.4f}, {np.percentile(v, 97.5):.4f}]"

# ---------------------------------- 1) EVERY MODEL BY SOURCE ----------------------------------
rows = []
for c in pred.columns[2:]:
    model, arm = c.split("|SMOTE="); p = pred[c].to_numpy()
    for k in (0, 1):
        m = kte == k; pos, neg = m & (yte == 1), m & (yte == 0)
        rows.append([arm, model, NAMES[k], m.sum(), pos.sum(), fast_auc(yte[m], p[m]), ci(boot(p, k)),
                     (p[pos] >= .5).sum(), (p[pos] >= .5).mean(), (p[neg] < .5).mean()])
T6 = pd.DataFrame(rows, columns=["SMOTE_in_training", "Model", "Test_source", "n_test", "n_positive", "AUC", "AUC_CI95", "TP_at_0.50", "Recall_at_0.50", "Specificity_at_0.50"])
T6.round(4).to_csv(os.path.join(RES, "T6_performance_by_source.csv"), index=False, encoding="utf-8-sig")
print(T6.round(4).to_string(index=False), flush=True)

# ---------------------------------- DATA, as in corrected_analysis.py ----------------------------------
merged = pd.read_csv(os.path.join(HERE, "253k70k7.csv")); raw = pd.read_csv(os.path.join(HERE, "cardio_train.csv"), sep=";"); N = len(raw)
assert merged.shape == (323_680, 10) and N == 70_000 and (merged.cardio.values[:N] == raw.cardio.values).all()
merged["source"] = np.r_[np.ones(N, int), np.zeros(len(merged) - N, int)]
d = merged.copy()
d["BMI"] = np.r_[(raw.weight / (raw.height / 100) ** 2).values, merged.BMI.values[N:] / 10]
d.loc[:N - 1, "HighBP"] = ((raw.ap_hi >= 140) | (raw.ap_lo >= 90)).astype(int).values
def limits(b):
    q1, q3 = np.percentile(b, [25, 75]); return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
unfiltered, lim = d.BMI.to_numpy(), limits(d.BMI)
d = d[d.BMI.between(*lim)].reset_index(names="row")      # row: position in the merged file
F = ["age", "gender", "smoke", "BMI", "alco", "active", "HighBP", "cholesterol", "gluc"]
tr, rest = train_test_split(d, test_size=.2, random_state=SEED, stratify=d.cardio)
va, te = train_test_split(rest, test_size=.5, random_state=SEED, stratify=rest.cardio)
assert (te.cardio.values == yte).all() and (te.source.values == kte).all(), "The test records differ from the stored ones."
# ---------------------------------- 3) BMI LIMITS ----------------------------------
keep = np.ones(len(unfiltered), bool); keep[np.r_[va.row, te.row]] = False
r_ = np.random.default_rng(SEED); sub = [limits(r_.choice(unfiltered, int(.8 * len(unfiltered)), replace=False)) for _ in range(1000)]
print(f"BMI limits, all records: {lim[0]:.2f}-{lim[1]:.2f}; without the validation and test records ({keep.sum():,} records): "
      "{:.2f}-{:.2f}".format(*limits(unfiltered[keep])) + f"; {np.isclose(sub, lim).all(axis=1).sum():,} of 1,000 random 80% subsamples give the same limits")
sc = StandardScaler().fit(tr[F]); Xtr, Xte, ytr, ktr = sc.transform(tr[F]), sc.transform(te[F]), tr.cardio.values, tr.source.values

# ---------------------------------- 2) SAME SETTINGS, THREE TRAINING SETS ----------------------------------
s = dict(random_state=SEED)
CONFIG = [   # settings selected in the corrected analysis (without SMOTE), and the CatBoost settings of its cross-source tests
 ("Gradient Boosting", "200 trees, learning rate 0.2", lambda: GradientBoostingClassifier(n_estimators=200, learning_rate=.2, **s)),
 ("XGBoost", "100 trees, learning rate 0.1", lambda: XGBClassifier(n_estimators=100, learning_rate=.1, eval_metric="logloss", n_jobs=-1, **s)),
 ("LightGBM", "100 trees, learning rate 0.1", lambda: LGBMClassifier(n_estimators=100, learning_rate=.1, verbose=-1, n_jobs=-1, **s)),
 ("CatBoost", "100 iterations, learning rate 0.2", lambda: CatBoostClassifier(iterations=100, learning_rate=.2, verbose=0, allow_writing_files=False, random_seed=SEED)),
 ("CatBoost", "300 iterations, learning rate 0.1", lambda: CatBoostClassifier(iterations=300, learning_rate=.1, verbose=0, allow_writing_files=False, random_seed=SEED))]
rows, OUT = [], pd.DataFrame({"y": yte, "source_CVD": kte})
for model, settings, build in CONFIG:
    P = {t: build().fit(Xtr[m], ytr[m]).predict_proba(Xte)[:, 1] for t, m in (("merged", ktr >= 0), (0, ktr == 0), (1, ktr == 1))}
    for t, n in (("merged", "merged data"), (0, "BRFSS only"), (1, "CVD dataset only")): OUT[f"{model}, {settings}|trained on {n}"] = P[t]
    if settings != "300 iterations, learning rate 0.1":
        gap = np.abs(P["merged"] - pred[f"{model}|SMOTE=no"].to_numpy()).max(); print(f"{model}: largest difference from the stored predictions {gap:.1e}")
        assert gap < 1e-3, "The merged model does not reproduce the stored predictions."
    for k in (0, 1):
        m = kte == k; B = {t: boot(P[t], k) for t in P}; a = {t: roc_auc_score(yte[m], P[t][m]) for t in P}
        rows.append([model, settings, NAMES[k], a["merged"], a[k], a[1 - k], a["merged"] - a[k], ci(B["merged"] - B[k]), a["merged"] - a[1 - k], ci(B["merged"] - B[1 - k])])
T7 = pd.DataFrame(rows, columns=["Model", "Settings", "Test_source", "AUC_trained_on_merged", "AUC_trained_on_same_source", "AUC_trained_on_other_source",
                                 "Merged_minus_same_source", "Merged_minus_same_source_CI95", "Merged_minus_other_source", "Merged_minus_other_source_CI95"])
T7.round(4).to_csv(os.path.join(RES, "T7_training_source_same_settings.csv"), index=False, encoding="utf-8-sig")
OUT.round(6).to_csv(os.path.join(RES, "source_comparison_predictions.csv"), index=False)
print(T7.round(4).to_string(index=False))
