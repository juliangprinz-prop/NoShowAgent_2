import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

DATA_PATH = "data/patients.xlsx"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# --------------------------------------------------
# FEATURES
# --------------------------------------------------

NO_SHOW_FEATURES = [
    "age",
    "distance_km",
    "urgency_score",
    "days_until_appointment",
    "previous_no_shows",
    "previous_completed_visits",
    "insurance_type",
    "symptom",
    "preferred_contact",
]

ACCEPT_FEATURES = [
    "age",
    "distance_km",
    "urgency_score",
    "appointment_length_min",
    "days_until_appointment",
    "insurance_type",
    "symptom",
    "preferred_contact",
]


# --------------------------------------------------
# MODEL BUILDER
# --------------------------------------------------

def create_pipeline(X):

    categorical_features = (
        X.select_dtypes(include=["object"])
        .columns
        .tolist()
    )

    numeric_features = (
        X.select_dtypes(exclude=["object"])
        .columns
        .tolist()
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            (
                "num",
                "passthrough",
                numeric_features,
            ),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                ),
            ),
        ]
    )

    return pipeline


# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def train_model(df, features, target, model_name):

    print(f"\nTraining {model_name}...")

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = create_pipeline(X)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"{model_name} accuracy: {accuracy:.3f}")

    model_path = os.path.join(
        MODEL_DIR,
        f"{model_name}.pkl"
    )

    joblib.dump(model, model_path)

    print(f"Saved -> {model_path}")

    return model


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("Loading dataset...")

    df = pd.read_excel(DATA_PATH)

    print("Rows:", len(df))
    print("Columns:", len(df.columns))

    required_columns = (
        NO_SHOW_FEATURES
        + ACCEPT_FEATURES
        + ["no_show", "accept"]
    )

    missing = [
        c for c in required_columns
        if c not in df.columns
    ]

    if missing:
        print("\nMissing columns:")
        print(missing)
        return

    train_model(
        df,
        NO_SHOW_FEATURES,
        "no_show",
        "no_show_model",
    )

    train_model(
        df,
        ACCEPT_FEATURES,
        "accept",
        "accept_model",
    )

    print("\nDone.")


if __name__ == "__main__":
    main()