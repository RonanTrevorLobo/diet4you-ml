
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.features import build_ingredient_features


def sample_data():
    return pd.DataFrame({
        "ingredients": [
            "oats milk banana",
            "chicken rice egg",
            "spinach tomato carrot",
            "fish garlic lemon",
            "oats apple nuts",
            "chicken egg milk",
            "spinach beans rice",
            "fish tomato onion",
        ],
        "time_min": [10, 30, 20, 25, 15, 35, 20, 30],
        "goal": [
            "Weight Loss",
            "Muscle Gain",
            "Heart Friendly",
            "Balanced",
            "Weight Loss",
            "Muscle Gain",
            "Heart Friendly",
            "Balanced",
        ],
        "calories": [150, 400, 180, 250, 160, 420, 190, 270],
    })


def test_ingredient_features():
    df = sample_data()
    features = build_ingredient_features()
    result = features.fit_transform(df[["ingredients", "time_min"]])

    assert result.shape[0] == len(df)
    assert result.shape[1] > 1


def test_goal_classifier():
    df = sample_data()

    model = Pipeline([
        ("features", build_ingredient_features()),
        ("classifier", RandomForestClassifier(
            n_estimators=20, random_state=42
        ))
    ])

    X = df[["ingredients", "time_min"]]
    y = df["goal"]

    model.fit(X, y)

    assert len(model.predict(X)) == len(df)
    assert np.allclose(model.predict_proba(X).sum(axis=1), 1)


def test_calorie_regressor():
    df = sample_data()

    model = Pipeline([
        ("features", build_ingredient_features()),
        ("regressor", RandomForestRegressor(
            n_estimators=20, random_state=42
        ))
    ])

    X = df[["ingredients", "time_min"]]
    y = df["calories"]

    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(df)
    assert np.all(np.isfinite(predictions))
