"""Use the trained models on new input.  Owner: Ronan Trevor Lobo.

The app (or the API) calls analyse_ingredients() with what the user has.
If the models were never trained, they are trained automatically.
"""
import joblib
import pandas as pd

from src import config as C

_FILES = {
    "goal": C.MODEL_DIR / "goal_from_ingredients.joblib",
    "calories": C.MODEL_DIR / "calories_from_ingredients.joblib",
}
_cache = {}


def _load(key):
    if key not in _cache:
        if not _FILES[key].exists():
            from src.train_models import train_all   # train on first use
            train_all()
        _cache[key] = joblib.load(_FILES[key])
    return _cache[key]


def analyse_ingredients(ingredients, time_min=30):
    """Guess the diet goal and calories of a dish from its ingredients.

    Returns a dict: predicted_goal, goal_probabilities, estimated_calories.
    """
    if not ingredients:
        raise ValueError("Give at least one ingredient")
    row = pd.DataFrame({"ingredients": [", ".join(i.lower().strip() for i in ingredients)],
                        "time_min": [float(time_min)]})
    goal_model, kcal_model = _load("goal"), _load("calories")
    probs = goal_model.predict_proba(row)[0]
    ranked = sorted(zip(goal_model.classes_, probs), key=lambda p: -p[1])
    return {
        "predicted_goal": ranked[0][0],
        "goal_probabilities": {g: round(float(p), 3) for g, p in ranked},
        "estimated_calories": round(float(kcal_model.predict(row)[0])),
    }


if __name__ == "__main__":
    print(analyse_ingredients(["chicken", "onion", "tomato", "ginger", "garlic"], 40))
    print(analyse_ingredients(["sugar", "milk", "cream", "cardamom"], 20))
