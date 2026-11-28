"""Judge the models and the recommender.  Owner: Sai Harshitha.

  * confusion matrices for the goal classifiers
  * which ingredients push a dish towards each goal
  * predicted-vs-actual calories
  * recommender check: give 70% of a dish's ingredients, is it in the top 5?

Needs the saved models, so run `python -m src.train_models` first
(main.py does this for you).
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import train_test_split

from src import config as C
from src.data_preprocessing import get_clean_data
from src.features import NUTRITION_FEATURES
from src.recommender import STAPLES, Recommender


def _split(df, cols, target, stratify=True):
    """Same split as train_models.py (same seed), so we test on unseen dishes."""
    return train_test_split(df[cols], df[target], test_size=C.TEST_SIZE,
                            stratify=df[target] if stratify else None,
                            random_state=C.RANDOM_STATE)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(C.OUTPUT_DIR / name, dpi=150)
    plt.close(fig)
    print("saved", name)


def confusion_matrices(df):
    setups = [("goal_from_nutrition", NUTRITION_FEATURES, "Goal from nutrition values"),
              ("goal_from_ingredients", ["ingredients", "time_min"], "Goal from ingredients only")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (file, cols, title) in zip(axes, setups):
        model = joblib.load(C.MODEL_DIR / f"{file}.joblib")
        _, X_te, _, y_te = _split(df, cols, "goal")
        pred = model.predict(X_te)
        ConfusionMatrixDisplay.from_predictions(y_te, pred, labels=C.GOALS, ax=ax,
                                                cmap="Greens", xticks_rotation=30, colorbar=False)
        ax.set_title(title)
        ax.grid(False)
        print(f"\n{title}\n{classification_report(y_te, pred, zero_division=0)}")
    _save(fig, "eval_confusion_matrices.png")


def top_ingredient_words(df, n=8):
    """Which words the ingredient model relies on.

    Linear model -> top words per goal.  Tree model -> top words overall.
    """
    model = joblib.load(C.MODEL_DIR / "goal_from_ingredients.joblib")
    clf = model.named_steps["model"]
    names = [x.split("__", 1)[1] for x in model.named_steps["pre"].get_feature_names_out()]
    if hasattr(clf, "coef_"):
        print("\nWords that push a dish towards each goal:")
        for goal, weights in zip(clf.classes_, clf.coef_):
            top = np.argsort(weights)[::-1][:n]
            print(f"  {goal:<15}", ", ".join(names[i] for i in top))
    elif hasattr(clf, "feature_importances_"):
        top = np.argsort(clf.feature_importances_)[::-1][:n]
        print("\nMost important features for the ingredient model:")
        print("  " + ", ".join(f"{names[i]} ({clf.feature_importances_[i]:.3f})" for i in top))


def calorie_scatter(df):
    model = joblib.load(C.MODEL_DIR / "calories_from_ingredients.joblib")
    _, X_te, _, y_te = _split(df, ["ingredients", "time_min"], "calories", stratify=False)
    pred = model.predict(X_te)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_te, pred, s=14, alpha=0.6, color="#2f8f5b")
    lim = max(y_te.max(), pred.max())
    ax.plot([0, lim], [0, lim], "--", color="#e8742a", label="perfect prediction")
    ax.set(xlabel="actual kcal", ylabel="predicted kcal",
           title=f"Calories from ingredients (R²={r2_score(y_te, pred):.2f}, "
                 f"MAE={mean_absolute_error(y_te, pred):.0f})")
    ax.legend()
    _save(fig, "eval_calories_scatter.png")


def recommender_hit_rate(df, n_samples=100, k=5, seed=C.RANDOM_STATE):
    """Hide-and-find test.

    For a random dish, pretend the user owns 70% of its ingredients, wants its
    goal and has its prep time + 15 min.  Hit = the dish appears in the top k.
    """
    rec = Recommender(df)
    rng = np.random.default_rng(seed)
    hits, tried = 0, 0
    for i in rng.choice(len(df), size=n_samples, replace=False):
        row = df.iloc[i]
        pool = [x for x in row["ingredient_list"] if x not in STAPLES]
        if len(pool) < 3:
            continue
        have = list(rng.choice(pool, size=max(2, round(0.7 * len(pool))), replace=False))
        out = rec.recommend(goal=row["goal"], ingredients=have,
                            max_time=row["time_min"] + 15, top_n=k)
        tried += 1
        hits += int(row["dish"] in set(out["dish"]))
    rate = hits / tried
    print(f"\nRecommender hit@{k}: {hits}/{tried} = {rate:.0%}")
    return {"k": k, "tested": tried, "hits": hits, "hit_rate": round(rate, 3)}


def run():
    df = get_clean_data()
    confusion_matrices(df)
    top_ingredient_words(df)
    calorie_scatter(df)
    hit = recommender_hit_rate(df)
    path = C.OUTPUT_DIR / "recommender_eval.json"
    path.write_text(json.dumps(hit, indent=2), encoding="utf-8")
    print("saved", path.name)


if __name__ == "__main__":
    run()
