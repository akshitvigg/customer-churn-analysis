import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


DATASET_CANDIDATES = ["churn.csv", "Telco-Customer-Churn.csv"]


def get_dataset_path() -> str | None:
    for dataset_name in DATASET_CANDIDATES:
        try:
            with open(dataset_name, "r", encoding="utf-8"):
                return dataset_name
        except FileNotFoundError:
            continue
    return None


def preprocess_data(dataset: pd.DataFrame):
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


st.set_page_config(page_title="Telco Customer Churn", page_icon="📉")
st.title("Customer Churn Analysis and Prediction")
st.write("Random Forest model on Telco Customer Churn dataset")

dataset_path = get_dataset_path()
if dataset_path is None:
    st.error("Dataset not found. Add churn.csv or Telco-Customer-Churn.csv in project root.")
    st.stop()

st.info(f"Using dataset: {dataset_path}")
dataset = pd.read_csv(dataset_path)
st.subheader("Dataset Preview")
st.dataframe(dataset.head())

if st.button("Run Training and Evaluation"):
    x_train, x_test, y_train, y_test = preprocess_data(dataset)
    clf = RandomForestClassifier(random_state=0)
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    st.success(f"Model Accuracy: {accuracy:.2f}")
    st.text("Classification Report")
    st.text(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
