
"""Feature builders for Diet4You ML. Owner: Sathvik."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config as C


def build_nutrition_features(df):
    """Select nutrition columns for diet-goal prediction."""

    missing = [col for col in C.NUTRIENT_COLS if col not in df.columns]

    if missing:
        raise ValueError(f"Missing nutrition columns: {missing}")

    return df[C.NUTRIENT_COLS].copy()


def build_ingredient_features():
    """Create TF-IDF ingredient features and include cooking time."""

    return ColumnTransformer(
        transformers=[
            (
                "ingredients",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    max_features=500
                ),
                "ingredients"
            ),
            (
                "time",
                "passthrough",
                ["time_min"]
            )
        ]
    )
