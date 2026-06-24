import pandas as pd
from src.predictor import predict_accept


def rank_replacement_patients(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    candidates = df.copy()
    candidates["accept_probability"] = candidates.apply(predict_accept, axis=1)

    # Score kombiniert Annahmewahrscheinlichkeit, Dringlichkeit und kurze Distanz.
    candidates["replacement_score"] = (
        0.55 * candidates["accept_probability"]
        + 0.35 * (candidates["urgency_score"] / 10)
        + 0.10 * (1 - candidates["distance_km"] / candidates["distance_km"].max())
    )

    return candidates.sort_values("replacement_score", ascending=False).head(top_n)
