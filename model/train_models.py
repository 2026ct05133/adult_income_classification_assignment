from pathlib import Path
import urllib.request
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
OUTPUT_DIR = ROOT / "outputs"
for folder in (DATA_DIR, MODEL_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
)

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income"
]

NUMERIC_FEATURES = [
    "age", "fnlwgt", "education-num", "capital-gain",
    "capital-loss", "hours-per-week"
]
CATEGORICAL_FEATURES = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country"
]
TARGET = "income"


def load_dataset():
    # Download and load the UCI Adult dataset
    csv_path = DATA_DIR / "adult.csv"
    if not csv_path.exists():
        print("Downloading UCI Adult Income dataset...")
        urllib.request.urlretrieve(DATA_URL, csv_path)

    data = pd.read_csv(
        csv_path,
        names=COLUMNS,
        header=None,
        na_values="?",
        skipinitialspace=True
    )
    data = data.drop_duplicates().copy()

    for col in CATEGORICAL_FEATURES + [TARGET]:
        cleaned = data[col].astype("string").str.strip()
        data[col] = cleaned.to_numpy(dtype=object, na_value=np.nan)

    data[TARGET] = data[TARGET].replace({
        "<=50K": "<=50K",
        ">50K": ">50K"
    })
    data = data.dropna(subset=[TARGET])
    return data


def build_preprocessor():
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


def main():
    data = load_dataset()

    print("\n========== DATASET OVERVIEW ==========")
    print("Dataset shape after duplicate removal:", data.shape)
    print("Number of input features:", data.shape[1] - 1)
    print("\nFirst five rows:\n", data.head())
    print("\nMissing values by column:\n", data.isna().sum())
    print("\nClass distribution:\n", data[TARGET].value_counts())
    print("\nClass distribution (%):\n",
          (data[TARGET].value_counts(normalize=True) * 100).round(2))

    data.to_csv(DATA_DIR / "adult_cleaned.csv", index=False)

    X = data.drop(columns=[TARGET])
    y = data[TARGET].map({"<=50K": 0, ">50K": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )

    test_export = X_test.copy()
    test_export[TARGET] = y_test.map({0: "<=50K", 1: ">50K"})
    test_export.to_csv(ROOT / "test_data.csv", index=False)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_SEED
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_SEED, max_depth=12
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Gaussian Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=RANDOM_SEED,
            max_depth=18, n_jobs=-1
        )
    }

    results = []
    fitted_models = {}

    for model_name, classifier in models.items():
        print(f"\nTraining {model_name} ...")
        pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        scores = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions),
            "AUC": roc_auc_score(y_test, probabilities),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "MCC": matthews_corrcoef(y_test, predictions)
        }
        results.append(scores)
        fitted_models[model_name] = pipeline

        safe_name = model_name.lower().replace(" ", "_")
        joblib.dump(pipeline, MODEL_DIR / f"{safe_name}.joblib")

        cm = confusion_matrix(y_test, predictions)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["<=50K", ">50K"],
                    yticklabels=["<=50K", ">50K"])
        plt.title(f"Confusion Matrix - {model_name}")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{safe_name}_confusion_matrix.png", dpi=150)
        plt.close()

        print(classification_report(
            y_test, predictions, target_names=["<=50K", ">50K"],
            zero_division=0
        ))

    results_df = pd.DataFrame(results).set_index("Model")
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv")

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.round(4))

    # One graph comparing all six required metrics
    ax = results_df.plot(kind="bar", figsize=(13, 6))
    ax.set_title("Comparison of Classification Models")
    ax.set_ylabel("Metric score")
    ax.set_xlabel("Classification model")
    ax.set_ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "all_models_metric_comparison.png", dpi=160)
    plt.close()

    # Individual metric charts
    for metric in results_df.columns:
        plt.figure(figsize=(9, 5))
        sns.barplot(x=results_df.index, y=results_df[metric].values)
        plt.title(f"{metric} Comparison Across Models")
        plt.ylabel(metric)
        plt.xlabel("Model")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{metric.lower()}_comparison.png", dpi=150)
        plt.close()

    winner = results_df["MCC"].idxmax()
    print(f"\nOverall winner based on MCC: {winner}")
    print("All outputs have been saved in the project folders.")


if __name__ == "__main__":
    main()
