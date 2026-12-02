# COVID-19 Hospitalization Prediction with Logistic Regression

**Bekbatyr Yerkebulan · Homework 2**

This project explores whether age, sex, and recorded medical conditions can help predict the type of care received by confirmed COVID-19 patients in Mexico. It compares an interpretable two-feature logistic regression model with a full model containing 11 predictors.

The full model achieves **76.97% test accuracy**, but identifies **39.76% of hospitalized patients** at a probability threshold of 0.5. This gap shows why accuracy alone gives an incomplete picture when the outcome classes are uneven.

The numerical results below come from the [illustrated report](report.pdf). The public source dataset has 1,048,575 patient records and 21 original variables. After selecting confirmed cases with a recorded care type, 391,979 records remain. Each row represents one patient record.

**Main result and key plot.** The model correctly classified 76.97% of test records, while identifying 39.76% of hospitalized patients. The [correlation heatmap and evaluation figures in the report](report.pdf) show the relationships and errors behind these results.

## Project files

| File | Purpose |
| --- | --- |
| `code_part.py` | Complete analysis, preprocessing, model fitting, and evaluation |
| `report.pdf` | Written report with methodology, figures, coefficients, and results |
| `Covid Data.csv` | Required input dataset, obtained separately |
| `HW2_correlation_heatmap.png` | Figure generated when the script runs |

The script reads the input and writes the figure relative to the terminal’s current working directory. Keep the CSV in that directory.

## Research question and target

**How well can recorded patient characteristics predict hospitalization among confirmed COVID-19 cases?**

Each observation represents a patient record. The target is the recorded type of care.

| Original `PATIENT_TYPE` | Model label | Meaning |
| --- | --- | --- |
| 1 | 0 | Outpatient |
| 2 | 1 | Hospitalized |

The model estimates the probability of the recorded hospitalization outcome. Clinical need, admission timing, and reasons for admission are outside the information modeled here.

The script identifies its source as the Mexico COVID-19 dataset shared on Kaggle. Download the CSV and name it exactly `Covid Data.csv`. [Dataset source](https://www.kaggle.com/datasets/meirnizri/covid19-dataset)

## Run the project

Use a Python environment with pandas, NumPy, Matplotlib, seaborn, and scikit-learn.

```bash
python3 -m pip install pandas numpy matplotlib seaborn scikit-learn
python3 "code_part.py"
```

Run these commands from the folder containing `code_part.py` and the downloaded `Covid Data.csv`.

The script prints data checks, correlations, coefficients, odds ratios, example probabilities, a confusion matrix, accuracy, and regularization comparisons. It saves the correlation heatmap as a PNG. The `# %%` comments also divide the script into cells for compatible editors.

Package versions are unpinned. Minor numerical differences may occur across environments. The input CSV is available from the linked Kaggle source and is required for a fresh run.

## Code walkthrough

### Imports

| Import | Role |
| --- | --- |
| `pandas` | Load the CSV, filter records, recode columns, and create result tables |
| `numpy` | Calculate exponential odds ratios and coefficient norms |
| `matplotlib.pyplot`, `seaborn` | Draw and save the correlation heatmap |
| `train_test_split` | Create reproducible training and test sets |
| `StandardScaler` | Standardize age using training statistics |
| `LogisticRegression` | Fit the simple, full, and regularization comparison models |
| `accuracy_score`, `confusion_matrix` | Evaluate predicted classes |

### 1. Load and describe the data

`pd.read_csv("Covid Data.csv")` loads the patient records. The script displays the first rows, then keeps records whose `CLASIFFICATION_FINAL` value belongs to `[1, 2, 3]` and whose `PATIENT_TYPE` belongs to `[1, 2]`.

The column name `CLASIFFICATION_FINAL` follows the spelling in the dataset. The script treats codes 1–3 as confirmed cases and maps care type to the binary target.

| Reported dataset statistic | Value |
| --- | --- |
| Original records | 1,048,575 |
| Eligible records | 391,979 |
| Outpatient records | 280,687, or 71.61% |
| Hospitalized records | 111,292, or 28.39% |

The printed counts make the filtering visible and establish the class balance before model training. A classifier that always predicts outpatient care would already achieve approximately 71.61% accuracy.

### 2. Inspect duplicates and prepare predictors

The script counts repeated full rows using `cases.duplicated().sum()`. The report records **278,691 repeated rows beyond the first copy**. They are retained because records with identical characteristics may represent different patients, and the file has no patient ID to resolve that ambiguity.

A new DataFrame, `X`, contains 11 predictors.

| Predictor | Transformation and interpretation |
| --- | --- |
| `AGE` | Convert to numeric, coercing invalid values to missing |
| `MALE` | Map `SEX` from 1 → 0 and 2 → 1 |
| `DIABETES` | Diabetes indicator |
| `HIPERTENSION` | Hypertension indicator |
| `OBESITY` | Obesity indicator |
| `ASTHMA` | Asthma indicator |
| `COPD` | Chronic obstructive pulmonary disease indicator |
| `INMSUPR` | Immunosuppression indicator |
| `CARDIOVASCULAR` | Cardiovascular disease indicator |
| `RENAL_CHRONIC` | Chronic kidney disease indicator |
| `TOBACCO` | Tobacco use indicator |

For the nine condition and tobacco columns, `.map({1: 1, 2: 0})` converts yes to 1 and no to 0. Other codes become missing. This prevents unknown answers such as 98 from being interpreted as large numeric measurements. Unrecognized sex values also become missing.

The missing-value counts are printed before filling. The report identifies 1,440 missing diabetes entries. Age conversion handles invalid numeric text, while the script applies no additional age-range filter or outlier removal.

### 3. Split, impute, and scale

The script uses a **70% training / 30% test split** with `random_state=42`. Setting `stratify=y` preserves approximately the same hospitalization proportion in both sets.

| Split | Records |
| --- | --- |
| Training | 274,385 |
| Test | 117,594 |

Preprocessing statistics are learned from the training set.

1. `X_train.mode().iloc[0]` supplies the most frequent value for each column.
2. The age entry is replaced with the training median.
3. Both sets fill missing entries using that same collection of training values.
4. `StandardScaler.fit_transform` learns the age mean and standard deviation from training rows.
5. `transform` applies those values to test age.

For age, the transformation is

$$
z_{age}=\frac{age-\mu_{train}}{\sigma_{train}}
$$

The reported training mean is **45.20 years** and standard deviation is **16.46 years**. Binary indicators remain coded as 0 and 1.

This order prevents test-set information from entering imputation or scaling. It also determines coefficient interpretation. A one-unit increase in standardized age represents 16.46 additional years in this run.

### 4. Examine correlations and fit the simple model

A copy of the training predictors receives the training outcome column `hospitalized`. Pandas computes Pearson correlations, and seaborn displays the matrix in a heatmap.

The script saves the figure at 200 DPI, then closes it to release the plotting resources. It removes hospitalization’s correlation with itself and ranks the remaining correlations by absolute magnitude.

The report gives the strongest three correlations with hospitalization.

| Predictor | Correlation |
| --- | --- |
| Age | 0.4072 |
| Diabetes | 0.2648 |
| Hypertension | 0.2486 |

Absolute ranking captures strong relationships in either direction. These correlations describe individual associations, while regression estimates associations after adjusting for the other included predictors.

The simple model explicitly uses `["AGE", "DIABETES"]`. Although the ranking motivates this choice, feature selection is hard-coded. Running the script on another dataset will still use those two columns.

`LogisticRegression(C=1, max_iter=1000)` fits the model. The iteration limit allows up to 1,000 optimization iterations. The code extracts feature coefficients from `coef_[0]` and computes odds ratios with `np.exp(beta)`. The fitted intercept exists in `intercept_`, but the printed coefficient tables contain only feature coefficients.

### 5. Fit the full model and evaluate predictions

The full model uses every column prepared in `X`, giving 11 predictors. It uses the same `C=1` and iteration limit as the simple model.

`predict_proba(... )[:, 1]` extracts the probability assigned to hospitalization. The explicit decision rule is

$$
\hat y =
\begin{cases}
1 & \text{if } p\geq 0.5\\
0 & \text{if } p<0.5
\end{cases}
$$

The first five test records are displayed with their actual labels, predicted probabilities, and predicted classes. Their indices refer to original zero-based CSV row indices. In the report, all five are correctly classified as outpatient. These five examples illustrate the output format, while the full test set measures performance.

The confusion matrix fixes class order with `labels=[0, 1]`. Rows are actual classes and columns are predictions.

### 6. Compare regularization strengths

The final loop fits the full model separately for `C=0.01`, `C=1`, and `C=100`. It prints each model’s test accuracy and the Euclidean norm of its feature coefficients.

$$
\|\beta\|_2=\sqrt{\sum_j\beta_j^2}
$$

Smaller `C` means stronger regularization under the model configuration used in the report. A stronger penalty generally shrinks coefficients and limits model flexibility. The norm printed here excludes the intercept.

| C | Reported test accuracy | Coefficient norm |
| --- | --- | --- |
| 0.01 | 0.769427 | 1.788353 |
| 1 | 0.769716 | 1.895858 |
| 100 | 0.769716 | 1.897115 |

The reported choice is **C=1**, which matches C=100 at the displayed accuracy precision and has slightly smaller coefficients. The final choice message is hard-coded, so it should be checked against the printed results after a new run.

## Understanding logistic regression

The model combines predictors into a linear score and converts that score into a probability.

$$
\eta=\beta_0+\sum_{j=1}^{k}\beta_jx_j,
\qquad
p=\frac{1}{1+e^{-\eta}}
$$

Equivalently,

$$
\log\left(\frac{p}{1-p}\right)=\eta
$$

Here, `p` is the estimated hospitalization probability. The coefficient describes a change in log-odds when a predictor increases by one unit, holding the other predictors fixed.

Odds equal `p / (1 − p)`. Exponentiating a coefficient gives its odds ratio.

$$
OR_j=e^{\beta_j}
$$

An odds ratio above 1 indicates higher estimated odds, while a value below 1 indicates lower estimated odds. Probability changes depend on the starting probability. For example, multiplying odds by 2 moves a probability of 0.20 to approximately 0.333.

## Reported coefficients and interpretation

| Predictor | Simple coefficient | Simple OR | Full coefficient | Full OR |
| --- | --- | --- | --- | --- |
| Age, per training standard deviation | 0.9298 | 2.5339 | 0.8856 | 2.4245 |
| Male | — | — | 0.5305 | 1.6998 |
| Diabetes | 0.8103 | 2.2485 | 0.6731 | 1.9602 |
| Hypertension | — | — | 0.2495 | 1.2834 |
| Obesity | — | — | 0.2900 | 1.3365 |
| Asthma | — | — | −0.1663 | 0.8468 |
| COPD | — | — | 0.3539 | 1.4246 |
| Immunosuppression | — | — | 0.8207 | 2.2721 |
| Cardiovascular disease | — | — | 0.0812 | 1.0846 |
| Chronic kidney disease | — | — | 1.0457 | 2.8453 |
| Tobacco use | — | — | −0.0520 | 0.9493 |

In the simple model, diabetes is associated with approximately **2.25 times the estimated hospitalization odds** at the same age. With all 11 predictors included, that estimate becomes **1.96**. The change illustrates how adjustment for additional recorded characteristics changes an association.

In the full model, an age increase of 16.46 years corresponds to approximately **2.42 times the estimated odds**, holding other predictors fixed. A per-year odds ratio can be calculated as `exp(beta_age / scaler.scale_[0])`.

These coefficients summarize associations in the analyzed records. Their interpretation depends on the included variables, coding, sample, and regularization. The script provides no confidence intervals or statistical significance tests.

## Evaluation and the accuracy–recall gap

The report gives the following full-model test confusion matrix at threshold 0.5.

| Actual outcome | Predicted outpatient | Predicted hospitalized |
| --- | --- | --- |
| Outpatient | 77,239 TN | 6,967 FP |
| Hospitalized | 20,113 FN | 13,275 TP |

Accuracy measures the proportion of correct predictions across both classes.

$$
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
=\frac{90,514}{117,594}\approx76.97\%
$$

Hospitalization recall measures the proportion of hospitalized patients identified.

$$
Recall=\frac{TP}{TP+FN}
=\frac{13,275}{33,388}\approx39.76\%
$$

The model improves on the approximately 71.61% majority-class baseline by **5.36 percentage points**, yet misses **60.24% of hospitalized patients**. Correct outpatient predictions contribute heavily to overall accuracy because outpatient records dominate the sample.

The script prints accuracy and the confusion matrix. Recall is explained in the report and can be calculated from the matrix. The simple model’s test accuracy is not computed in the supplied script, so the reported outputs do not establish a numerical performance gain over that model.

## Limitations and useful next steps

- **Model selection uses the test set.** The regularization loop compares three values on the same test records and uses those results to support its choice. A validation split or cross-validation within training data would leave the test set available for a final independent evaluation.
- **The cutoff affects errors.** Lowering the probability threshold can catch additional hospitalized patients while increasing false positives. Threshold selection should use validation data and an explicit evaluation objective.
- **Duplicate identity remains unresolved.** Retaining identical records is a documented decision. Without patient identifiers, the analysis cannot establish whether identical rows represent separate people or repeated entries. Repeated patients across splits could make evaluation optimistic.
- **Mode imputation simplifies missingness.** It replaces unknown categories with common training values. Missingness indicators or alternative imputation strategies could be evaluated within a validation workflow.
- **Correlation screening is limited.** Individual Pearson correlations do not capture every nonlinear relationship, interaction, or adjusted association.
- **The model assumes additive effects on log-odds.** It includes no age transformations or interaction terms. Their value would require validation.
- **Evaluation could be expanded.** Precision, F1, precision–recall curves, ROC AUC, and probability calibration would answer questions that accuracy alone leaves open.
- **The script is an analysis workflow.** It does not save the fitted models, imputation values, or scaler. Reusable prediction would require preserving those fitted components together.
- **Reproduction requires the source data.** The report supplies recorded results, while a fresh end-to-end execution requires the separately downloaded CSV and compatible package versions.

## What I learned

I learned to evaluate recall alongside accuracy when the outcome classes are uneven. The model missed 60.24% of hospitalized patients at the 0.5 threshold, so I would assess thresholds using validation data before choosing one for an application.

## Author

Bekbatyr Yerkebulan  
Statistics and Data Science, Suleyman Demirel University
