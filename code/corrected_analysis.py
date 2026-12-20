# =====================================================================================
#  Corrected analysis for: Kahraman A (2025) Front. Artif. Intell. 8:1694450
#  doi: 10.3389/frai.2025.1694450
#
#   A) DATA AUDIT   compares the merged file (253k70k7.csv) with the raw cardio_train.csv
#   B) DIAGNOSIS    repeats the published workflow, in which the test set was also
#                   resampled with SMOTE, compares it with published Tables 3 and 4, and
#                   derives the share of positives that the published values imply
#   C) CORRECTED    correct BMI, the blood pressure rule stated in the article, SMOTE on the
#                   training set only, and an untouched test set. Settings and thresholds
#                   are chosen on training and validation data only.
#   D) SOURCES      performance by data source, a source-only baseline, cross-source tests
#   E) ROBUSTNESS   ranking of the models by source and with equal precision of age and BMI
#
#  Confusion matrices come directly from model predictions, and every row is checked
#  against its matrix. The script stops if they disagree.
#
#  Usage: put 253k70k7.csv and cardio_train.csv (Kaggle, cardiovascular disease dataset)
#  beside this file and run it. In Google Colab, upload them when asked.
#  Every run starts from scratch. After an interrupted run, set RESUME = True to keep the
#  models that were already fitted.
# =====================================================================================

# ------------------------------------ SETTINGS ---------------------------------------
SEED       = 42
QUICK      = False     # True: CatBoost and LightGBM only (short trial)
N_BOOT     = 1000      # bootstrap resamples of the test records
TUNE_N     = 60_000    # training subsample used for hyperparameter selection
RESUME     = False     # True: reuse fitted models from an interrupted run
OUT        = "frontiers_correction_output"   # output folder

# ------------------------------------ SETUP ---------------------------------------
import importlib.util, subprocess, sys, os, io, json, shutil, time, warnings, zipfile, platform
_need = {"catboost": "catboost", "lightgbm": "lightgbm", "xgboost": "xgboost",
          "imblearn": "imbalanced-learn", "sklearn": "scikit-learn"}
_missing = [p for m, p in _need.items() if importlib.util.find_spec(m) is None]
if _missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *_missing])
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn, imblearn, catboost, lightgbm, xgboost
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, AdaBoostClassifier, VotingClassifier)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, brier_score_loss
from imblearn.over_sampling import SMOTE
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
COLAB = "google.colab" in sys.modules or os.path.isdir("/content/sample_data")
if not RESUME: shutil.rmtree(f"{OUT}/checkpoints", ignore_errors=True)     # never reuse models of an earlier run
os.makedirs(f"{OUT}/checkpoints", exist_ok=True)
T0 = time.time()
_log = open(f"{OUT}/run_log.txt", "a" if RESUME else "w", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); _log.write(s + "\n"); _log.flush()

say(f"\n===== RUN {time.strftime('%Y-%m-%d %H:%M')} | Python {platform.python_version()} | sklearn {sklearn.__version__} | "
    f"imblearn {imblearn.__version__} | catboost {catboost.__version__} | lightgbm {lightgbm.__version__} | xgboost {xgboost.__version__} =====")

# ------------------------------------ FIND THE DATA ------------------------------------
def get_file(ad):
    for yol in (ad, f"/content/{ad}", f"{OUT}/{ad}"):
        if os.path.exists(yol): return yol
    if COLAB:
        from google.colab import files
        say(f"Please upload {ad}")
        for k, v in files.upload().items(): open(ad, "wb").write(v)
        return ad
    raise FileNotFoundError(f"{ad} not found; put it beside this script.")

merged = pd.read_csv(get_file("253k70k7.csv"))
raw      = pd.read_csv(get_file("cardio_train.csv"), sep=";")
N_CVD = len(raw)
assert merged.shape == (323_680, 10) and N_CVD == 70_000, "These are not the expected files."
assert (merged.cardio.values[:N_CVD] == raw.cardio.values).all(), "Row order does not match the raw CVD file."
assert np.isclose(merged.age.values[:N_CVD], raw.age.values / 365).all(), "Age does not match the raw CVD file."

# ------------------------------------ A) DATA AUDIT ------------------------------
say("\n--- A) DATA AUDIT ---")
bmi_correct = raw.weight / (raw.height / 100) ** 2
bmi_inverted  = raw.height / raw.weight ** 2 * 1e4
bmi_inverted_whole_kg = raw.height / np.floor(raw.weight) ** 2 * 1e4     # weight truncated to whole kg
cvd, brfss = merged.iloc[:N_CVD], merged.iloc[N_CVD:]
rule_article = ((raw.ap_hi >= 140) | (raw.ap_lo >= 90)).astype(int)
rule_file  = ((raw.ap_hi > 135) & (raw.ap_lo > 85)).astype(int)
audit = pd.DataFrame([
    ["CVD rows where BMI = height/weight^2 (inverted formula), share", np.isclose(cvd.BMI, bmi_inverted, rtol=1e-4).mean()],
    ["CVD rows where BMI = height/weight^2 with weight truncated to whole kg, share", np.isclose(cvd.BMI, bmi_inverted_whole_kg, rtol=1e-4).mean()],
    ["CVD rows where BMI = weight/height^2 (correct formula), share", np.isclose(cvd.BMI, bmi_correct, rtol=1e-4).mean()],
    ["Spearman correlation of stored and correct BMI (CVD)", pd.Series(cvd.BMI.values).corr(bmi_correct, method="spearman")],
    ["Median stored BMI in BRFSS (ten times the true value)", brfss.BMI.median()],
    ["HighBP: agreement with the rule in the article (>=140 or >=90)", (rule_article.values == cvd.HighBP.values).mean()],
    ["HighBP: agreement with >135 and >85", (rule_file.values == cvd.HighBP.values).mean()],
    ["Share of positives, CVD", cvd.cardio.mean()],
    ["Share of positives, BRFSS", brfss.cardio.mean()]], columns=["Check", "Value"])
say(audit.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
audit.to_csv(f"{OUT}/T0_data_audit.csv", index=False, encoding="utf-8-sig")

def iqr_limits(d):
    q1, q3 = d.BMI.quantile([.25, .75]); i = q3 - q1
    return q1 - 1.5 * i, q3 + 1.5 * i
def iqr_filter(d):
    return d[d.BMI.between(*iqr_limits(d))].reset_index(drop=True)

merged["source"] = np.r_[np.ones(N_CVD, int), np.zeros(len(brfss), int)]     # 1 = CVD, 0 = BRFSS
data_published = iqr_filter(merged)
fixed = merged.copy()
fixed["BMI"] = np.r_[bmi_correct.values, brfss.BMI.values / 10]
fixed.loc[:N_CVD - 1, "HighBP"] = rule_article.values
data_corrected = iqr_filter(fixed)
# Outliers are removed before the split. Check that limits learned from training records only are the same.
lim_all, lim_tr = iqr_limits(fixed), iqr_limits(train_test_split(fixed, test_size=.2, random_state=SEED, stratify=fixed.cardio)[0])
assert np.allclose(lim_all, lim_tr), "The BMI limits depend on records outside the training set."
say(f"BMI limits (IQR): all records {lim_all[0]:.2f}-{lim_all[1]:.2f}, training records only {lim_tr[0]:.2f}-{lim_tr[1]:.2f}; {len(fixed) - len(data_corrected):,} records removed")
say(f"Data as published: {len(data_published):,} rows (article: 311,710) / corrected data: {len(data_corrected):,} rows, "
    f"BMI {data_corrected.BMI.min():.1f}-{data_corrected.BMI.max():.1f}, positive {data_corrected.cardio.mean():.4f}")

# ------------------------------------ SPLIT -----------------------------------------
FEATURES = ["age", "gender", "smoke", "BMI", "alco", "active", "HighBP", "cholesterol", "gluc"]
def split_data(d):
    """Stratified 80/10/10 split. The scaler is fitted on training data only. SMOTE is applied to training data only."""
    tr, kalan = train_test_split(d, test_size=.2, random_state=SEED, stratify=d.cardio)
    va, te    = train_test_split(kalan, test_size=.5, random_state=SEED, stratify=kalan.cardio)
    sc = StandardScaler().fit(tr[FEATURES])
    P = {}
    for ad, p in (("tr", tr), ("va", va), ("te", te)):
        P["X" + ad], P["y" + ad], P["k" + ad] = sc.transform(p[FEATURES]), p.cardio.values, p.source.values
    P["Xsm"], P["ysm"] = SMOTE(random_state=SEED).fit_resample(P["Xtr"], P["ytr"])
    return P

# ------------------------------------ MODELS --------------------------------------
s = dict(random_state=SEED)
BUILD = {
 "Random Forest":       lambda **k: RandomForestClassifier(n_jobs=-1, **s, **k),
 "Gradient Boosting":   lambda **k: GradientBoostingClassifier(**s, **k),
 "XGBoost":             lambda **k: XGBClassifier(eval_metric="logloss", n_jobs=-1, **s, **k),
 "LightGBM":            lambda **k: LGBMClassifier(verbose=-1, n_jobs=-1, **s, **k),
 "CatBoost":            lambda **k: CatBoostClassifier(verbose=0, allow_writing_files=False, random_seed=SEED, **k),
 "Extra Trees":         lambda **k: ExtraTreesClassifier(n_jobs=-1, **s, **k),
 "HistGradientBoosting":lambda **k: HistGradientBoostingClassifier(**s, **k),
 "AdaBoost":            lambda **k: AdaBoostClassifier(**s, **k),
 # scikit-learn network with the same hidden layers (128-64-32) as the original Keras model; no dropout, 60 epochs.
 # (EarlyStopping in the original code had no validation data and was never triggered.)
 "Deep NN":             lambda **k: MLPClassifier((128, 64, 32), batch_size=256, max_iter=60, tol=0, n_iter_no_change=60, **s, **k),
 "Voting Classifier":   lambda **k: VotingClassifier([
        ("rf", RandomForestClassifier(n_estimators=100, n_jobs=-1, **s)), ("gb", GradientBoostingClassifier(n_estimators=100, **s)),
        ("xgb", XGBClassifier(n_estimators=100, eval_metric="logloss", n_jobs=-1, **s))], voting="soft"),
}
_tree = {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]}
_boost = {"n_estimators": [50, 100, 200], "learning_rate": [.01, .1, .2]}
GRID = {"Random Forest": _tree, "Extra Trees": _tree, "Gradient Boosting": _boost, "XGBoost": _boost, "LightGBM": _boost,
          "CatBoost": {"iterations": [100, 200, 300], "learning_rate": [.01, .1, .2]}, "AdaBoost": {"n_estimators": [50, 100, 200]}}   # grids of the original code
DIAG_SETTINGS = {"Random Forest": dict(n_estimators=200), "Extra Trees": dict(n_estimators=200), "Gradient Boosting": dict(n_estimators=200, learning_rate=.2),
               "XGBoost": dict(n_estimators=200, learning_rate=.2), "LightGBM": dict(n_estimators=200, learning_rate=.2),
               "CatBoost": dict(iterations=300, learning_rate=.2), "AdaBoost": dict(n_estimators=200)}   # diagnosis (B) only
MODELS = ["CatBoost", "LightGBM"] if QUICK else list(BUILD)

# Published Table 3 (before SMOTE) and Table 4 (after SMOTE): Acc, Prec, Rec, F1, AUC
PUBLISHED = {"no": dict(zip(BUILD, [(.6841,.8891,.4207,.5711,.8660),(.7004,.9367,.4297,.5892,.8981),(.7019,.9351,.4339,.5928,.8899),(.7034,.9335,.4379,.5962,.8954),
            (.7063,.9379,.4420,.6008,.9008),(.6705,.8857,.3915,.5430,.8557),(.6883,.9380,.4033,.5641,.8863),(.6749,.9341,.3763,.5364,.8894),(.6535,.9332,.3307,.4884,.8588),(.6864,.9325,.4018,.5616,.8968)])),
         "SMOTE": dict(zip(BUILD, [(.8077,.8219,.7856,.8033,.8947),(.8579,.8197,.9176,.8659,.9346),(.8508,.8207,.8975,.8574,.9322),(.8609,.8246,.9169,.8683,.9413),
            (.8632,.8257,.9209,.8707,.9438),(.7941,.8217,.7511,.7848,.8816),(.8399,.8065,.8942,.8481,.9203),(.8183,.7887,.8695,.8271,.9009),(.7943,.7759,.8277,.8010,.8767),(.8517,.8271,.8894,.8571,.9256)]))}

# ------------------------------------ METRICS -------------------------------------
def confusion(y, t):
    return np.array([[np.sum((y == 0) & (t == 0)), np.sum((y == 0) & (t == 1))], [np.sum((y == 1) & (t == 0)), np.sum((y == 1) & (t == 1))]])
def score_all(y, p, esik=.5):
    t = (p >= esik).astype(int); (tn, fp), (fn, tp) = M = confusion(y, t)
    r = dict(Accuracy=(tp + tn) / len(y), Precision=tp / max(tp + fp, 1), Recall=tp / max(tp + fn, 1), Specificity=tn / max(tn + fp, 1))
    r["F1"] = 2 * tp / max(2 * tp + fp + fn, 1); r["BalAcc"] = (r["Recall"] + r["Specificity"]) / 2
    # Check: row totals must equal the true class counts, and accuracy must equal the direct calculation
    assert M.sum() == len(y) and M[1].sum() == (y == 1).sum() and np.isclose(r["Accuracy"], (t == y).mean())
    return r | dict(TN=tn, FP=fp, FN=fn, TP=tp, AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p), Brier=brier_score_loss(y, p))
def calibration(y, p):
    """Logistic recalibration: logit(P(y=1)) = a + b*logit(p). Ideal a=0, b=1. (Newton with step halving.)"""
    z = np.clip(p, 1e-4, 1 - 1e-4); A = np.c_[np.ones(len(z)), np.log(z / (1 - z))]; w = np.array([0., 1.])
    loss = lambda w: np.sum(np.logaddexp(0, A @ w) - y * (A @ w))
    for _ in range(100):
        m = 1 / (1 + np.exp(-np.clip(A @ w, -30, 30))); d = np.linalg.solve(A.T @ (A * (m * (1 - m))[:, None]) + 1e-9 * np.eye(2), A.T @ (y - m)); adim = 1.0
        while loss(w + adim * d) > loss(w) + 1e-9 and adim > 1e-8: adim /= 2
        w = w + adim * d
        if np.abs(adim * d).max() < 1e-8: break
    return w
def f1_threshold(y, p):
    pr, rc, e = precision_recall_curve(y, p); f = 2 * pr * rc / np.maximum(pr + rc, 1e-12); return float(e[np.argmax(f[:-1])])

def fit_predict(tag, ad, X, y, sets, **ayar):
    """Fit, return probabilities for the requested sets, and store them on disk."""
    yol = f"{OUT}/checkpoints/{tag}__{ad.replace(' ', '_')}.npz"
    if os.path.exists(yol): return dict(np.load(yol))
    t = time.time(); m = BUILD[ad](**ayar).fit(X, y); c = {k: m.predict_proba(v)[:, 1] for k, v in sets.items()}
    np.savez_compressed(yol, **c); say(f"  {tag:<14} {ad:<21} {time.time() - t:6.0f} s  {ayar}"); return c

# ------------------------------------ B) DIAGNOSIS ---------------------------------------
say("\n--- B) DIAGNOSIS: data as published, test set also resampled ---")
P = split_data(data_published)
say("Test classes (untouched):", np.bincount(P["yte"]))
XteD, yteD = SMOTE(random_state=SEED).fit_resample(P["Xte"], P["yte"])
say("Test classes (after SMOTE):", np.bincount(yteD))
# Share of positives implied by published accuracy A, precision P and recall R: FP = TP(1/P - 1), so 1 - A = share * [(1 - R) + R(1/P - 1)]
imp = pd.DataFrame([[arm, ad, (1 - A) / ((1 - R) + R * (1 / Pr - 1))] for arm in PUBLISHED for ad, (A, Pr, R, _, _) in PUBLISHED[arm].items()],
                   columns=["SMOTE_in_training", "Model", "Implied_share_of_positives"])
imp.round(4).to_csv(f"{OUT}/T1_implied_share_of_positives.csv", index=False, encoding="utf-8-sig")
say(f"Share of positives implied by the published tables ({len(imp)} rows): {imp.iloc[:, 2].min():.4f}-{imp.iloc[:, 2].max():.4f}; original test set: {P['yte'].mean():.4f}")
diag = []
for arm, (Xe, ye) in {"no": (P["Xtr"], P["ytr"]), "SMOTE": (P["Xsm"], P["ysm"])}.items():
    for ad in MODELS:
        c = fit_predict(f"diag_{arm}", ad, Xe, ye, {"resampled": XteD, "original": P["Xte"]}, **DIAG_SETTINGS.get(ad, {}))
        d, g = score_all(yteD, c["resampled"]), score_all(P["yte"], c["original"])
        for i, mt in enumerate(["Accuracy", "Precision", "Recall", "F1", "AUC"]):
            diag.append([arm, ad, mt, PUBLISHED[arm][ad][i], d[mt], g[mt]])
diag = pd.DataFrame(diag, columns=["SMOTE_in_training", "Model", "Metric", "Published", "Reproduced_resampled_test", "Same_model_untouched_test"])
diag["Diff_published_resampled"] = (diag.Reproduced_resampled_test - diag.Published).abs()
diag["Diff_published_untouched"]  = (diag.Same_model_untouched_test - diag.Published).abs()
diag.round(4).to_csv(f"{OUT}/T1_diagnosis_published_tables.csv", index=False, encoding="utf-8-sig")
say(f"Mean absolute difference from published values: resampled test {diag.Diff_published_resampled.mean():.4f} / untouched test {diag.Diff_published_untouched.mean():.4f}")

# ------------------------------------ C) CORRECTED ANALYSIS -------------------------
say("\n--- C) CORRECTED ANALYSIS: correct BMI and blood pressure, untouched test set ---")
P = split_data(data_corrected); yva, yte, kte = P["yva"], P["yte"], P["kte"]
say("Training/validation/test:", len(P["ytr"]), len(yva), len(yte), "/ test classes:", np.bincount(yte))
alt, _ = train_test_split(np.arange(len(P["ytr"])), train_size=min(TUNE_N, len(P["ytr"]) - 10), random_state=SEED, stratify=P["ytr"])
Xa, ya = P["Xtr"][alt], P["ytr"][alt]; XaS, yaS = SMOTE(random_state=SEED).fit_resample(Xa, ya)
chosen_path = f"{OUT}/checkpoints/selected_settings.json"; chosen = json.load(open(chosen_path)) if os.path.exists(chosen_path) else {}
PROB = {}; satir = []
for arm, (Xe, ye, Xh, yh) in {"no": (P["Xtr"], P["ytr"], Xa, ya), "SMOTE": (P["Xsm"], P["ysm"], XaS, yaS)}.items():
    for ad in MODELS:
        key = f"{arm}|{ad}"
        if key not in chosen:       # criterion: ROC AUC on the untouched validation set
            en = (-1, {})
            for g in (ParameterGrid(GRID[ad]) if ad in GRID else []):
                a = roc_auc_score(yva, BUILD[ad](**g).fit(Xh, yh).predict_proba(P["Xva"])[:, 1])
                if a > en[0]: en = (a, g)
            chosen[key] = en[1]; json.dump(chosen, open(chosen_path, "w"))
        c = fit_predict(f"corr_{arm}", ad, Xe, ye, {"va": P["Xva"], "te": P["Xte"]}, **chosen[key]); PROB[arm, ad] = c
        e = f1_threshold(yva, c["va"]); b = calibration(yte, c["te"])
        for kind, es in (("0.50", .5), ("validation_F1", e)):
            satir.append(dict(SMOTE_in_training=arm, Model=ad, Threshold_type=kind, Threshold=es, AUC_validation=roc_auc_score(yva, c["va"]))
                         | score_all(yte, c["te"], es) | dict(Calibration_intercept=b[0], Calibration_slope=b[1]))
T2 = pd.DataFrame(satir)

# Bootstrap of the test records with fixed models (training uncertainty not included)
def fast_auc(y, p):
    _, ters, cnt_ = np.unique(p, return_inverse=True, return_counts=True); sira = (np.cumsum(cnt_) - (cnt_ - 1) / 2)[ters]; n1 = y.sum()
    return (sira[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
rng = np.random.default_rng(SEED); IDX = [rng.integers(0, len(yte), len(yte)) for _ in range(N_BOOT)]
fmt_ci = lambda v: f"[{np.percentile(v, 2.5):.4f}, {np.percentile(v, 97.5):.4f}]"
diffs = []; CI = {}
for ad in MODELS:
    B = {k: np.array([fast_auc(yte[i], PROB[k, ad]["te"][i]) for i in IDX]) for k in ("no", "SMOTE")}
    for k in B:
        CI[k, ad] = np.percentile(B[k], [2.5, 97.5]); T2.loc[(T2.Model == ad) & (T2.SMOTE_in_training == k), "AUC_CI95"] = fmt_ci(B[k])
        for kind in ("0.50", "validation_F1"):
            q = (T2.Model == ad) & (T2.SMOTE_in_training == k) & (T2.Threshold_type == kind); t = (PROB[k, ad]["te"] >= T2.loc[q, "Threshold"].iloc[0]).astype(int)
            f = [2 * (t[i] & yte[i]).sum() / (t[i].sum() + yte[i].sum()) for i in IDX]; T2.loc[q, "F1_CI95"] = fmt_ci(f)
    h = lambda k, kind: T2[(T2.Model == ad) & (T2.SMOTE_in_training == k) & (T2.Threshold_type == kind)].iloc[0]; D = B["SMOTE"] - B["no"]
    diffs.append(dict(Model=ad, AUC_no_SMOTE=h("no", "0.50").AUC, AUC_SMOTE=h("SMOTE", "0.50").AUC, AUC_difference=h("SMOTE", "0.50").AUC - h("no", "0.50").AUC, AUC_difference_CI95=fmt_ci(D),
                     F1_no_SMOTE_selected_threshold=h("no", "validation_F1").F1, F1_SMOTE_selected_threshold=h("SMOTE", "validation_F1").F1))
T3 = pd.DataFrame(diffs)
T2.round(4).to_csv(f"{OUT}/T2_corrected_results.csv", index=False, encoding="utf-8-sig")
T3.round(4).to_csv(f"{OUT}/T3_effect_of_SMOTE.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"y": yte, "source_CVD": kte} | {f"{a}|SMOTE={k}": c["te"] for (k, a), c in PROB.items()}).round(6).to_csv(f"{OUT}/test_set_predictions.csv", index=False)
json.dump(chosen, open(f"{OUT}/selected_hyperparameters.json", "w"), indent=1)

# ------------------------------------ D) EFFECT OF DATA SOURCE ------------------------------
say("\n--- D) EFFECT OF DATA SOURCE ---")
best = T2[T2.Threshold_type == "0.50"].sort_values("AUC_validation", ascending=False).iloc[0]; BEST_ARM, BEST = best.SMOTE_in_training, best.Model   # chosen by validation AUC
p = PROB[BEST_ARM, BEST]["te"]; kay = []
kay.append(["Best model, all test records", len(yte), roc_auc_score(yte, p)])
for k, n in ((0, "BRFSS"), (1, "CVD")): kay.append([f"Best model, {n} test records only", int((kte == k).sum()), roc_auc_score(yte[kte == k], p[kte == k])])
kay.append(["No model: data source only", len(yte), roc_auc_score(yte, kte)])
cb = dict(iterations=300, learning_rate=.1)
kk = fit_predict("predict_source", "CatBoost", P["Xtr"], P["ktr"], {"te": P["Xte"]}, **cb)["te"]; kay.append(["Predicting the source from the 9 features", len(yte), roc_auc_score(kte, kk)])
for k, n, kr in ((0, "BRFSS", "CVD"), (1, "CVD", "BRFSS")):
    e = P["ktr"] == k; q = fit_predict(f"cross_{n}", "CatBoost", P["Xtr"][e], P["ytr"][e], {"te": P["Xte"]}, **cb)["te"]
    kay.append([f"Trained on {n}, tested on {n}", int((kte == k).sum()), roc_auc_score(yte[kte == k], q[kte == k])]); kay.append([f"Trained on {n}, tested on {kr}", int((kte != k).sum()), roc_auc_score(yte[kte != k], q[kte != k])])
# Sensitivity: CVD age put into BRFSS age groups and BMI rounded, which removes decimals that identify the source
es = data_corrected.copy(); orta = np.array([21, 27, 32, 37, 42, 47, 52, 57, 62, 67, 72, 77, 85]); dl = np.array([25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80])
es["age"] = np.where(es.source == 1, orta[np.searchsorted(dl, es.age, side="right")], es.age); es["BMI"] = es.BMI.round()
Pe = split_data(es); q = fit_predict("equalised", "CatBoost", Pe["Xtr"], Pe["ytr"], {"te": Pe["Xte"]}, **cb)["te"]; kay.append(["Sensitivity: equal resolution of age and BMI (CatBoost)", len(Pe["yte"]), roc_auc_score(Pe["yte"], q)])
T4 = pd.DataFrame(kay, columns=["Analysis", "n_test", "ROC_AUC"]); T4.round(4).to_csv(f"{OUT}/T4_effect_of_source.csv", index=False, encoding="utf-8-sig")
say(T4.round(4).to_string(index=False))

# ------------------------------------ E) ROBUSTNESS OF THE COMPARISON --------------
# Test AUC of every model by source, and after equal resolution of age and BMI (same data as the sensitivity row above)
say("\n--- E) ROBUSTNESS OF THE COMPARISON ---")
kq = fit_predict("equalised_source", "CatBoost", Pe["Xtr"], Pe["ktr"], {"te": Pe["Xte"]}, iterations=300, learning_rate=.1)["te"]
say(f"Predicting the source after equal resolution of age and BMI: AUC {roc_auc_score(Pe['kte'], kq):.4f}")
by_src = lambda yy, pp, kk: [roc_auc_score(yy, pp)] + [roc_auc_score(yy[kk == v], pp[kk == v]) for v in (0, 1)]
rank = []
for a_, X_, y_ in (("no", Pe["Xtr"], Pe["ytr"]), ("SMOTE", Pe["Xsm"], Pe["ysm"])):
    for m_ in MODELS:
        pe = fit_predict(f"equalised_{a_}", m_, X_, y_, {"te": Pe["Xte"]}, **chosen[f"{a_}|{m_}"])["te"]
        rank.append([a_, m_] + by_src(yte, PROB[a_, m_]["te"], kte) + by_src(Pe["yte"], pe, Pe["kte"]))
T5 = pd.DataFrame(rank, columns=["SMOTE_in_training", "Model", "AUC_pooled", "AUC_BRFSS", "AUC_CVD", "AUC_pooled_equalised", "AUC_BRFSS_equalised", "AUC_CVD_equalised"])
T5.round(4).to_csv(f"{OUT}/T5_ranking_by_source.csv", index=False, encoding="utf-8-sig"); say(T5.round(4).to_string(index=False))
# Paired bootstrap difference in AUC, CatBoost minus LightGBM, and intervals for CatBoost with SMOTE at threshold 0.50
for a_ in ("no", "SMOTE"):
    pc, pl = PROB[a_, "CatBoost"]["te"], PROB[a_, "LightGBM"]["te"]
    say(f"CatBoost - LightGBM, SMOTE in training: {a_}: {roc_auc_score(yte, pc) - roc_auc_score(yte, pl):.4f} {fmt_ci([fast_auc(yte[i], pc[i]) - fast_auc(yte[i], pl[i]) for i in IDX])}")
tc = (PROB["SMOTE", "CatBoost"]["te"] >= .5).astype(int)
say("CatBoost with SMOTE: precision", fmt_ci([(tc[i] & yte[i]).sum() / tc[i].sum() for i in IDX]), "recall", fmt_ci([(tc[i] & yte[i]).sum() / yte[i].sum() for i in IDX]))

# ------------------------------------ FIGURES (600 dpi) ------------------
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42})
def save_fig(fig, ad):
    fig.savefig(f"{OUT}/{ad}.png"); (plt.show() if COLAB else None); plt.close(fig)
arm_label = {"no": "without SMOTE", "SMOTE": "SMOTE in training only"}

# ROC and PR curves of the best model by source
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), constrained_layout=True)
for mask, ad, renk, cz in ((np.ones(len(yte), bool), "Pooled", "#222222", "-"), (kte == 0, "BRFSS", "#0072B2", "--"), (kte == 1, "CVD", "#D55E00", "-.")):
    f, t, _ = roc_curve(yte[mask], p[mask]); r_, c_, _ = precision_recall_curve(yte[mask], p[mask])
    ax[0].plot(f, t, cz, color=renk, lw=1.5, label=f"{ad} (AUC {roc_auc_score(yte[mask], p[mask]):.3f})")
    ax[1].plot(c_[:-1], r_[:-1], cz, color=renk, lw=1.5, label=f"{ad} (AP {average_precision_score(yte[mask], p[mask]):.3f}; prevalence {yte[mask].mean():.3f})")
ax[0].plot([0, 1], [0, 1], color="#9A9A9A", lw=.8); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC, {BEST} {arm_label[BEST_ARM]}"); ax[0].legend(loc="lower right")
ax[1].set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.32), title="Precision-recall"); ax[1].set_yticks(np.arange(0, 1.01, .2)); ax[1].legend(loc="upper right"); save_fig(fig, "Plot_ROC_PR_by_source")

# Confusion matrices from predictions, untouched test set, threshold 0.50
n = len(MODELS); kn = min(5, n); sn = -(-n // kn)
fig, ax = plt.subplots(2 * sn, kn, figsize=(7.2, 1.62 * 2 * sn + .5), squeeze=False, constrained_layout=True)
for a in ax.ravel(): a.axis("off")
for j, arm in enumerate(("no", "SMOTE")):
    for i, ad in enumerate(MODELS):
        a = ax[j * sn + i // kn, i % kn]; a.axis("on"); M = confusion(yte, (PROB[arm, ad]["te"] >= .5).astype(int)); o = M / M.sum(1, keepdims=True)
        a.imshow(o, cmap="Blues", vmin=0, vmax=1)
        for u in range(2):
            for v in range(2): a.text(v, u, f"{M[u, v]:,}", ha="center", va="center", fontsize=7, color="white" if o[u, v] > .55 else "black")
        a.set_xticks([0, 1]); a.set_yticks([0, 1]); a.set_title(ad.replace("HistGradientBoosting", "HistGradBoost"), fontsize=8); a.spines[:].set_visible(False); a.tick_params(length=0)
        if i % kn == 0: a.set_ylabel(("No SMOTE" if arm == "no" else "SMOTE") + "\nTrue class", fontsize=7)
        if j == 1 and i // kn == sn - 1: a.set_xlabel("Predicted class", fontsize=7)
save_fig(fig, "Plot_confusion_matrices")

# Published AUC and AUC on the untouched test set
fig, ax = plt.subplots(1, 2, figsize=(7.2, .27 * n + 1.5), sharey=True, sharex=True, constrained_layout=True)
for a, arm in zip(ax, ("no", "SMOTE")):
    for i, ad in enumerate(MODELS):
        g, (lo, hi) = roc_auc_score(yte, PROB[arm, ad]["te"]), CI[arm, ad]; y0 = PUBLISHED[arm][ad][4]
        a.plot([g, y0], [i, i], color="#CFCFCF", lw=1, zorder=0); a.plot([lo, hi], [i, i], color="#0072B2", lw=2.2)
        a.plot(g, i, "o", color="#0072B2", ms=5, label="Corrected analysis (95% CI)" if i == 0 else None); a.plot(y0, i, "D", mfc="white", mec="#B03A00", ms=5, label="Published" if i == 0 else None)
    a.set_title("Training without SMOTE" if arm == "no" else "Training with SMOTE"); a.set_xlabel("Test ROC AUC"); a.margins(x=.06)
ax[0].set_yticks(range(n)); ax[0].set_yticklabels(MODELS); ax[0].invert_yaxis(); h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="outside lower center", ncols=2)
save_fig(fig, "Plot_published_vs_corrected_AUC")

# ------------------------------------ SUMMARY ----------------------------------
g5 = T2[T2.Threshold_type == "0.50"]; cols = ["SMOTE_in_training", "Model", "Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC", "AUC_CI95", "PR_AUC", "Brier", "Calibration_slope"]
say("\n=== CORRECTED RESULTS (untouched test set, threshold 0.50) ===\n" + g5[cols].round(4).to_string(index=False))
say("\n=== EFFECT OF SMOTE (same test set) ===\n" + T3.round(4).to_string(index=False))
say(f"\nBest model by validation AUC: {BEST}, SMOTE in training: {BEST_ARM}. Total time {(time.time() - T0) / 60:.1f} min.")
_log.flush(); archive = f"{OUT}.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT)):
        if os.path.isfile(f"{OUT}/{f}"): z.write(f"{OUT}/{f}", f)
say("Output archive:", archive)
if COLAB:
    from google.colab import files; files.download(archive)
