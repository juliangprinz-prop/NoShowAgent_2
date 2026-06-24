import joblib
import pandas as pd

NO_SHOW_MODEL_PATH = "models/no_show_model.pkl"
ACCEPT_MODEL_PATH = "models/accept_model.pkl"


def predict_probability(
    row: pd.Series | dict,
    model_path: str,
) -> float:

    model = joblib.load(model_path)

    if isinstance(row, pd.Series):
        row = row.to_dict()

    X = pd.DataFrame([row])

    probability = model.predict_proba(X)[0][1]

    return float(probability)


def predict_no_show(
    row: pd.Series | dict
) -> float:

    return predict_probability(
        row,
        NO_SHOW_MODEL_PATH
    )


def predict_accept(
    row: pd.Series | dict
) -> float:

    return predict_probability(
        row,
        ACCEPT_MODEL_PATH
    )