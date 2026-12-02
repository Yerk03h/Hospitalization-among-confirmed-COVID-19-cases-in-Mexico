# %% Imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Source: https://www.kaggle.com/datasets/meirnizri/covid19-dataset
# %% 1. Describe the data
# Each row is a patient record. Keep confirmed COVID-19 cases.
df = pd.read_csv("Covid Data.csv")
print(df.head())
cases = df[df["CLASIFFICATION_FINAL"].isin([1, 2, 3])]
cases = cases[cases["PATIENT_TYPE"].isin([1, 2])]

# Original codes: 1 = outpatient, 2 = hospitalized.
y = cases["PATIENT_TYPE"].map({1: 0, 2: 1})
print("All records:", len(df))
print("Records in this study:", len(cases))
print("Class counts (0 = outpatient, 1 = hospitalized):")
print(y.value_counts())
print("Hospitalized (%):", round(y.mean() * 100, 2))

# %% 2. Clean the data
# Duplicates: identical records can belong to different people. There is no patient ID.
print("Repeated full rows beyond the first copy:", cases.duplicated().sum())

# Data types and dummy variables
conditions = [
    "DIABETES", "HIPERTENSION", "OBESITY", "ASTHMA", "COPD", "INMSUPR", "CARDIOVASCULAR", "RENAL_CHRONIC", "TOBACCO"]
X = pd.DataFrame()
X["AGE"] = pd.to_numeric(cases["AGE"], errors="coerce")
X["MALE"] = cases["SEX"].map({1: 0, 2: 1})
for column in conditions:
    # 1 = yes, 2 = no. Other codes, including 98, become missing.
    X[column] = cases[column].map({1: 1, 2: 0})
print("Missing values:", X.isna().sum(), sep="\n")

# %% 3. Split and scale
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
print("Train rows:", len(X_train), "| Test rows:", len(X_test))

# Missing values: use the training median for age and mode for each category.
fill_values = X_train.mode().iloc[0]  # most common category for each indicator
fill_values["AGE"] = X_train["AGE"].median()
X_train = X_train.fillna(fill_values)
X_test = X_test.fillna(fill_values)

print("Missing values after filling (train, test):",
      X_train.isna().sum().sum(), X_test.isna().sum().sum())

scaler = StandardScaler()
X_train[["AGE"]] = scaler.fit_transform(X_train[["AGE"]])
X_test[["AGE"]] = scaler.transform(X_test[["AGE"]])

# %% 4. Select two features and fit the simple model
train_data = X_train.copy()
train_data["hospitalized"] = y_train
correlations = train_data.corr()

plt.figure(figsize=(13, 10))
sns.heatmap(correlations, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlations in the training data")
plt.tight_layout()
plt.savefig("HW2_correlation_heatmap.png", dpi=200)
plt.close()

target_correlations = correlations["hospitalized"].drop("hospitalized")
print("Strength of correlation with hospitalization:")
print(target_correlations.abs().sort_values(ascending=False).round(4))

# Age and diabetes are the top two features on this training set.
simple_features = ["AGE", "DIABETES"]
simple = LogisticRegression(C=1, max_iter=1000)
simple.fit(X_train[simple_features], y_train)
beta = pd.Series(simple.coef_[0], index=simple_features)
print("Simple model:")
print(pd.DataFrame({"coefficient": beta, "odds_ratio": np.exp(beta)}).round(4))

age_sd = scaler.scale_[0]
odds_ratio = np.exp(beta)
print(f"At the same diabetes status, {age_sd:.2f} more years of age "
      f"multiplies the estimated hospitalization odds by {odds_ratio['AGE']:.2f}.")
print(f"At the same age, the estimated odds for a patient with diabetes "
      f"are {odds_ratio['DIABETES']:.2f} times those for a patient without diabetes.")

# %% 5. Full model: use every predictor prepared in step 2
full_features = X_train.columns
full = LogisticRegression(C=1, max_iter=1000)
full.fit(X_train[full_features], y_train)
full_beta = pd.Series(full.coef_[0], index=full_features)
print("Full model coefficients and odds ratios:")
print(pd.DataFrame({"coefficient": full_beta, "odds_ratio": np.exp(full_beta)}).round(4))

probability = full.predict_proba(X_test[full_features])[:, 1]
prediction = (probability >= 0.5).astype(int)
examples = pd.DataFrame({"actual": y_test, "probability": probability, "predicted": prediction})
print("First five test records (original zero-based row index):")
print(examples.head().round(4))

matrix = confusion_matrix(y_test, prediction, labels=[0, 1])
print("Confusion matrix (rows = actual, columns = predicted):")
print(matrix)  # Class order: 0 = outpatient, 1 = hospitalized.
print("Test accuracy:", round(accuracy_score(y_test, prediction), 5))

# %% 6. Compare three regularization strengths
for C in [0.01, 1, 100]:
    model = LogisticRegression(C=C, max_iter=1000)
    model.fit(X_train[full_features], y_train)
    predicted = model.predict(X_test[full_features])
    accuracy = accuracy_score(y_test, predicted)
    size = np.linalg.norm(model.coef_[0])
    print("C:", C, "| Accuracy:", round(accuracy, 6), "| Coefficient size:", round(size, 6))

# C=1 and C=100 tie for best accuracy here. C=1 has smaller coefficients.
print("Choice: C=1. It shares the highest accuracy and uses a stronger penalty than C=100.")
