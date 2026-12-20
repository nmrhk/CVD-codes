# Cardiovascular disease prediction on merged public health data

Data, code and results for:

Kahraman A (2025) Machine learning techniques for improved prediction of cardiovascular diseases using integrated healthcare data. *Front. Artif. Intell.* 8:1694450. doi: [10.3389/frai.2025.1694450](https://doi.org/10.3389/frai.2025.1694450)

## Use the corrected analysis

The published results contain errors. SMOTE was also applied to the validation and test sets, BMI was computed with an inverted formula, and the high blood pressure rule differed from the article. The original file does not contain the calculation of the published confidence intervals, calibration values or McNemar's tests. A Correction is being requested from the journal. Use the files in `code/` and `results/`.

`heart323k (4).py` is the original file uploaded on 9 November 2025 ([commit 94ef6c9](https://github.com/nmrhk/CVD-codes/commit/94ef6c9c0bb629f771e04cad49ec1a3ca7233196)). It holds successive versions of the analysis and is kept only for the record.

## Contents

| Folder | File | Content |
|---|---|---|
| `code/` | `corrected_analysis.py` | Corrected analysis |
| | `source_comparison.py` | Performance by data source, and the same models trained on one source or on the merged data |
| | `make_figures.py` | Draws the four corrected figures |
| | `253k70k7.csv` | Merged data file used in the published article, unchanged |
| `results/` | `T0_data_audit.csv` | Checks of the merged data file |
| | `T1_diagnosis_published_tables.csv` | Reproduction of published Tables 3 and 4 |
| | `T1_implied_share_of_positives.csv` | Share of positive test records implied by published Tables 3 and 4 |
| | `T2_corrected_results.csv` | Corrected test metrics |
| | `T3_effect_of_SMOTE.csv` | Effect of SMOTE on ROC AUC |
| | `T4_effect_of_source.csv` | Effect of the data source |
| | `T5_ranking_by_source.csv` | ROC AUC by source and after equal precision of age and BMI |
| | `T6_performance_by_source.csv` | ROC AUC with confidence intervals, recall and specificity by source (Supplementary Table 5) |
| | `T7_training_source_same_settings.csv` | Same settings, three training sets (Supplementary Table 4) |
| | `test_set_predictions.csv` | Predicted probabilities of the 20 main models |
| | `source_comparison_predictions.csv` | Predicted probabilities of the models in `T7` |
| | `selected_hyperparameters.json`, `run_log.txt`, `source_comparison_log.txt` | Selected settings and the logs of the runs |
| `figures/` | PNG files, 600 dpi | Corrected Figures 1 and 2, Supplementary Figures 1 and 2 |

## Structure of the analysis

1. **Diagnosis of the published results** (sections A and B of `corrected_analysis.py`, files `T0` and `T1`): checks of the merged data file and an approximate repetition of the published workflow, with the test set also resampled. These values are not results of the corrected article.
2. **Corrected analysis** (sections C to E, files `T2` to `T5`): correct BMI and blood pressure rule, SMOTE on the training set only, and analyses by data source.
3. **Comparison of training sources** (`source_comparison.py`, files `T6` and `T7`). The single-source CatBoost models in `T4` (300 iterations, learning rate 0.1) and the merged CatBoost model in `T5` (100 iterations, learning rate 0.2) have different settings. `T7` makes the comparison with identical settings.

## Notes on the data

- The first 70,000 rows of `253k70k7.csv` come from `cardio_train.csv`, in the same order. The script checks this. The other 253,680 rows come from the BRFSS 2015 [Diabetes Health Indicators dataset on Kaggle](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and are used as stored, with BMI divided by 10. The code that first merged the two files is not part of this repository.
- The inverted BMI formula reproduces 69,807 of the 70,000 stored values. The other 193 rows have fractional weights, and the formula reproduces them when the weight is truncated to whole kilograms.
- BMI outliers are removed before the split, with limits computed from all records. `source_comparison.py` shows that the limits are the same when the validation and test records are left out, and in 1,000 of 1,000 random 80% subsamples. The check in `corrected_analysis.py`, which its log calls "training records only", uses a separate 80% subsample and not the final training set.
- SMOTE interpolates between records, so synthetic records can take fractional values for yes/no variables.

## How to run

1. Download `cardio_train.csv` from the [cardiovascular disease dataset on Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) and put it in `code/`.
2. In `code/`, run `python corrected_analysis.py`. Every run starts from scratch. Results are written to `code/frontiers_correction_output/`.
3. Run `python source_comparison.py`. It reads the predictions in `results/` and writes `T6` and `T7` there. To use a new run, set the environment variable `RESULTS_DIR` to its output folder.
4. Run `python make_figures.py`. It uses the new output if there is one, otherwise the files in `results/`.

Versions used: Python 3.13.18, scikit-learn 1.9.1, imbalanced-learn 0.14.2, CatBoost 1.2.10, LightGBM 4.7.0, XGBoost 3.4.1.

SHA-256 of the data files:

- `cardio_train.csv`: `21a705d23381b0dfd6a6416da701b490744f1fc3b47e9ff3db3968c420ffa10c`
- `253k70k7.csv`: `ff42b47f104458a8c0e1fc5e21b36061cb46e1e04c719a8c445948043f6d12b3`
