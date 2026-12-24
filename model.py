"""Data loading and model training shared by the Streamlit app and the API."""
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CATEGORICAL = ["type of meal", "room type", "market segment type"]
ALERT_THRESHOLD = 0.7


def load_data():
    data = pd.read_csv(Path(__file__).parent / "booking.csv")
    data = data.rename(columns={"P-C": "previous cancellations",
                                "P-not-C": "previous non-cancellations"})
    dates = pd.to_datetime(data["date of reservation"], format="%m/%d/%Y", errors="coerce")
    data["date of reservation"] = dates
    data = data.dropna(subset=["date of reservation"]).drop(columns="Booking_ID").reset_index(drop=True)
    data["year"] = data["date of reservation"].dt.year
    data["month"] = data["date of reservation"].dt.month
    data["canceled"] = (data["booking status"] == "Canceled").astype(int)
    return data


def train_model():
    """Same split, pipeline and tuned settings as the notebook."""
    data = load_data()
    X = data.drop(columns=["booking status", "canceled", "date of reservation"])
    y = data["canceled"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    numerical = [c for c in X.columns if c not in CATEGORICAL]
    model = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])),
        ("smote", SMOTE(random_state=SEED)),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=20, random_state=SEED, n_jobs=-1)),
    ])
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    return model, list(X.columns), y_test, prob
