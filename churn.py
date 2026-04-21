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


DATASET_PATH = "churn.csv"


def _safe_show_plot(plt_module, filename: str) -> None:
    """Show plot in interactive backends, otherwise save it to file."""
    backend = plt_module.get_backend().lower()
    if "agg" in backend:
        plt_module.savefig(filename, dpi=150, bbox_inches="tight")
        plt_module.close()
        print(f"Plot saved to {filename} (non-interactive backend).")
    else:
        plt_module.show()


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load dataset and print basic checks for missing values and summary."""
    dataset = pd.read_csv(csv_path)
    print("\nFirst 5 rows:")
    print(dataset.head())

    print("\nMissing values per column:")
    print(dataset.isnull().sum())

    print("\nStatistical summary:")
    print(dataset.describe(include="all"))

    return dataset


def plot_churn_distribution(dataset: pd.DataFrame) -> None:
    """Show churn class counts and a simple countplot."""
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


def plot_correlation_with_churn(dataset: pd.DataFrame) -> None:
    """Plot feature correlation values with churn for report analysis."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ModuleNotFoundError:
        print("\nCorrelation heatmap skipped: matplotlib/seaborn not installed.")
        return

    df_corr = dataset.copy()
    df_corr["TotalCharges"] = pd.to_numeric(df_corr["TotalCharges"], errors="coerce")
    df_corr["TotalCharges"] = df_corr["TotalCharges"].fillna(df_corr["TotalCharges"].median())
    df_corr["Churn"] = df_corr["Churn"].map({"No": 0, "Yes": 1})

    categorical_cols = df_corr.select_dtypes(include=["object", "string"]).columns.tolist()
    categorical_cols = [col for col in categorical_cols if col != "Churn"]
    encoder = LabelEncoder()
    for col in categorical_cols:
        df_corr[col] = encoder.fit_transform(df_corr[col].astype(str))

    corr = df_corr.drop(columns=["customerID"], errors="ignore").corr(numeric_only=True)
    churn_corr = corr[["Churn"]].sort_values(by="Churn", ascending=False)

    plt.figure(figsize=(8, 10))
    sns.heatmap(churn_corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation of Features with Churn")
    plt.tight_layout()
    _safe_show_plot(plt, "correlation_with_churn.png")


def plot_tenure_vs_churn(dataset: pd.DataFrame) -> None:
    """Plot tenure distribution by churn class."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ModuleNotFoundError:
        print("\nTenure boxplot skipped: matplotlib/seaborn not installed.")
        return

    plt.figure(figsize=(7, 4))
    sns.boxplot(x="Churn", y="tenure", data=dataset, hue="Churn", legend=False)
    plt.title("Tenure vs Churn")
    plt.tight_layout()
    _safe_show_plot(plt, "tenure_vs_churn.png")


def plot_monthly_charges_vs_churn(dataset: pd.DataFrame) -> None:
    """Plot monthly charges distribution by churn class."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ModuleNotFoundError:
        print("\nMonthly charges boxplot skipped: matplotlib/seaborn not installed.")
        return

    plt.figure(figsize=(7, 4))
    sns.boxplot(x="Churn", y="MonthlyCharges", data=dataset, hue="Churn", legend=False)
    plt.title("Monthly Charges vs Churn")
    plt.tight_layout()
    _safe_show_plot(plt, "monthly_charges_vs_churn.png")


def plot_contract_vs_churn(dataset: pd.DataFrame) -> None:
    """Plot contract type impact on churn."""
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ModuleNotFoundError:
        print("\nContract impact plot skipped: matplotlib/seaborn not installed.")
        return

    plt.figure(figsize=(8, 4))
    sns.countplot(x="Contract", hue="Churn", data=dataset, palette="Set2")
    plt.title("Contract Type vs Churn")
    plt.xlabel("Contract Type")
    plt.ylabel("Count")
    plt.tight_layout()
    _safe_show_plot(plt, "contract_vs_churn.png")


def preprocess_data(dataset: pd.DataFrame):
    """Clean columns, encode categories, split features/target, and scale data."""
    # Convert TotalCharges to numeric and fill invalid values with median.
    dataset["TotalCharges"] = pd.to_numeric(dataset["TotalCharges"], errors="coerce")
    dataset["TotalCharges"] = dataset["TotalCharges"].fillna(dataset["TotalCharges"].median())

    # Encode all categorical columns so model can train on numeric data.
    label_encoder = LabelEncoder()
    categorical_cols = dataset.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in categorical_cols:
        dataset[col] = label_encoder.fit_transform(dataset[col])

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
    """Train Random Forest model and print evaluation metrics."""
    classifier = RandomForestClassifier(random_state=0)
    classifier.fit(x_train, y_train)

    y_pred = classifier.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.2f}")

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
    if not Path(DATASET_PATH).exists():
        print(f"Dataset not found: {DATASET_PATH}")
        print("Please place Telco dataset file as 'churn.csv' in this folder.")
        return

    dataset = load_dataset(DATASET_PATH)
    plot_churn_distribution(dataset)
    plot_correlation_with_churn(dataset)
    plot_tenure_vs_churn(dataset)
    plot_monthly_charges_vs_churn(dataset)
    plot_contract_vs_churn(dataset)
    x_train, x_test, y_train, y_test = preprocess_data(dataset)
    train_and_evaluate(x_train, x_test, y_train, y_test)


if __name__ == "__main__":
    main()