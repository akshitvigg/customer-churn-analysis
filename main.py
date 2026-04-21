from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


DATASET_CANDIDATES = ["churn.csv", "Telco-Customer-Churn.csv"]


def _safe_show_plot(plt_module, filename: str) -> None:
    """Show plot in interactive backends, otherwise save it to file."""
    backend = plt_module.get_backend().lower()
    if "agg" in backend:
        plt_module.savefig(filename, dpi=150, bbox_inches="tight")
        plt_module.close()
        print(f"Plot saved to {filename} (non-interactive backend).")
    else:
        plt_module.show()


def find_dataset_path() -> str | None:
    """Return the first matching churn dataset path from known filenames."""
    for path in DATASET_CANDIDATES:
        if Path(path).exists():
            return path
    return None


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load and print initial dataset details for analysis."""
    dataset = pd.read_csv(csv_path)
    print("\nFirst 5 rows:")
    print(dataset.head())

    print("\nMissing values per column:")
    print(dataset.isnull().sum())

    print("\nStatistical summary:")
    print(dataset.describe(include="all"))
    return dataset


def plot_churn_distribution(dataset: pd.DataFrame) -> None:
    """Display class distribution of churn labels."""
    print("\nChurn value counts:")
    print(dataset["Churn"].value_counts())

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("\nPlot skipped: matplotlib not installed.")
        return

    plt.figure(figsize=(6, 4))
    try:
        import seaborn as sns

        sns.countplot(x="Churn", data=dataset, hue="Churn", palette="coolwarm", legend=False)
    except ModuleNotFoundError:
        counts = dataset["Churn"].value_counts()
        plt.bar(counts.index, counts.values, color=["#4C72B0", "#DD8452"])

    plt.title("Churn Distribution")
    plt.xlabel("Churn (No = Stayed, Yes = Left)")
    plt.ylabel("Count")
    plt.tight_layout()
    _safe_show_plot(plt, "churn_distribution.png")


def preprocess_data(dataset: pd.DataFrame):
    """Clean data, encode categories, split train/test, and scale features."""
    dataset = dataset.copy()

    dataset["TotalCharges"] = pd.to_numeric(dataset["TotalCharges"], errors="coerce")
    dataset["TotalCharges"] = dataset["TotalCharges"].fillna(dataset["TotalCharges"].median())

    categorical_cols = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "Churn",
    ]

    encoder = LabelEncoder()
    for col in categorical_cols:
        if col in dataset.columns:
            dataset[col] = encoder.fit_transform(dataset[col].astype(str))

    x = dataset.drop(["customerID", "Churn"], axis=1)
    y = dataset["Churn"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=0,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_and_evaluate(x_train, x_test, y_train, y_test) -> None:
    """Train Random Forest model and show evaluation metrics."""
    clf = RandomForestClassifier(random_state=0)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    print(f"\nModel Accuracy: {accuracy_score(y_test, y_pred):.2f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    try:
        import matplotlib.pyplot as plt

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
        disp.plot(cmap="coolwarm")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        _safe_show_plot(plt, "confusion_matrix.png")
    except ModuleNotFoundError:
        print("Confusion matrix plot skipped: matplotlib not installed.")


def main() -> None:
    dataset_path = find_dataset_path()
    if dataset_path is None:
        print("Dataset not found.")
        print("Please keep Telco dataset as 'churn.csv' or 'Telco-Customer-Churn.csv'.")
        return

    print(f"Using dataset: {dataset_path}")
    dataset = load_dataset(dataset_path)
    plot_churn_distribution(dataset)
    x_train, x_test, y_train, y_test = preprocess_data(dataset)
    train_and_evaluate(x_train, x_test, y_train, y_test)


if __name__ == "__main__":
    main()
