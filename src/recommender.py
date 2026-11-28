"""Dish recommender: what should I cook?  Owner: Sai Harshitha.

Content-based recommender with two parts:

  recommend(...)      score every dish for a user's goal, time and kitchen
                      ingredients, and say what is missing for each dish
  similar_dishes(...) K-Nearest-Neighbours on nutrition + ingredients
                      ("dishes like this one")

Score = 0.6 * ingredient match + 0.25 * goal fit + 0.15 * time fit
  ingredient match = average of
      coverage : share of the dish's ingredients the user already has
      usage    : share of the user's ingredients that the dish actually uses
  (usage stops tiny one-ingredient dishes from winning every search)
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.data_preprocessing import get_clean_data

# Things almost every Indian kitchen has: never counted as "missing"
STAPLES = {"water", "salt", "oil", "ice cubes", "ice"}

W_INGREDIENTS, W_GOAL, W_TIME = 0.6, 0.25, 0.15


def _norm(word: str) -> str:
    """'Onions ' -> 'onion' (very light normalisation)."""
    w = word.strip().lower()
    return w[:-1] if w.endswith("s") and len(w) > 3 else w


def _matches(u: str, d: str) -> bool:
    """Does user item `u` cover dish ingredient `d`? ('tomato' covers 'tomato puree')"""
    return u in d or d in u


def _has(user_items: set, dish_item: str) -> bool:
    """True if the user's kitchen covers this dish ingredient.

    'oil or butter' is covered if ANY option is a staple or in the kitchen.
    """
    for option in dish_item.lower().split(" or "):
        d = _norm(option)
        if d in STAPLES or option.strip() in STAPLES:
            return True
        if any(_matches(u, d) for u in user_items):
            return True
    return False


def _goal_fit(row, goal: str) -> float:
    """1.0 if the dish carries the goal label, else a soft score from nutrition."""
    if goal is None:
        return 0.5
    if row["goal"] == goal:
        return 1.0
    if goal == "Weight Loss":
        return float(np.clip(1 - (row["calories"] - C.WEIGHT_LOSS_MAX_KCAL) / 400, 0, 0.6))
    if goal == "Muscle Gain":
        return float(np.clip(row["protein_pct"] / C.MUSCLE_MIN_PROTEIN_PCT, 0, 0.6))
    if goal == "Heart Friendly":
        return float(np.clip(1 - row["sodium"] / 1000, 0, 0.6))
    return 0.3


def _time_fit(minutes: float, max_time) -> float:
    """1.0 when comfortably inside the time limit, 0 when over it."""
    if max_time is None:
        return 0.5
    if minutes > max_time:
        return 0.0
    return 0.5 + 0.5 * (1 - minutes / max_time)


class Recommender:
    def __init__(self, df=None):
        self.df = (df if df is not None else get_clean_data()).reset_index(drop=True)
        self._build_neighbour_index()

    # ------------------------------------------------------------------ recommend
    def recommend(self, goal=None, ingredients=None, max_time=None,
                  max_calories=None, top_n=5):
        """Return a table of the best dishes with their missing ingredients."""
        if goal is not None and goal not in C.GOALS:
            raise ValueError(f"goal must be one of {C.GOALS} or None")
        user = {_norm(i) for i in (ingredients or []) if i.strip()}

        rows = []
        for _, r in self.df.iterrows():
            if max_time is not None and r["time_min"] > max_time:
                continue
            if max_calories is not None and r["calories"] > max_calories:
                continue
            needed = [i for i in r["ingredient_list"] if i not in STAPLES]
            missing = [i for i in needed if not _has(user, i)]
            if user and needed:
                coverage = 1 - len(missing) / len(needed)
                used = sum(any(_matches(u, _norm(d)) for d in needed) for u in user)
                ingredient_score = 0.5 * coverage + 0.5 * (used / len(user))
            else:
                ingredient_score = 0.5          # no kitchen given: neutral
            score = (W_INGREDIENTS * ingredient_score
                     + W_GOAL * _goal_fit(r, goal)
                     + W_TIME * _time_fit(r["time_min"], max_time))
            rows.append({
                "dish": r["dish"], "score": round(score, 3), "goal": r["goal"],
                "calories": round(r["calories"]), "protein_g": round(r["protein"], 1),
                "time_min": int(r["time_min"]),
                "have": len(needed) - len(missing), "need": len(needed),
                "missing": ", ".join(missing),
            })
        out = pd.DataFrame(rows)
        if out.empty:
            return out
        return out.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)

    # ------------------------------------------------------------------- similar
    def _build_neighbour_index(self):
        num = StandardScaler().fit_transform(self.df[C.NUTRIENT_COLS + ["time_min"]])
        tfidf = TfidfVectorizer(min_df=2).fit_transform(self.df["ingredients"]).toarray()
        # nutrition and ingredients get equal say
        self._matrix = np.hstack([num / np.sqrt(num.shape[1]),
                                  tfidf / max(np.linalg.norm(tfidf, axis=1).mean(), 1e-9)])
        self._knn = NearestNeighbors(metric="cosine").fit(self._matrix)

    def similar_dishes(self, dish_name: str, k=5):
        """The k dishes closest to `dish_name` in nutrition + ingredients."""
        names = self.df["dish"].str.lower()
        hits = np.where(names == dish_name.strip().lower())[0]
        if len(hits) == 0:
            hits = np.where(names.str.contains(dish_name.strip().lower(), regex=False))[0]
        if len(hits) == 0:
            raise KeyError(f"No dish matching '{dish_name}'")
        i = hits[0]
        dist, idx = self._knn.kneighbors(self._matrix[i:i + 1], n_neighbors=k + 1)
        out = self.df.iloc[idx[0][1:]][["dish", "goal", "calories", "time_min"]].copy()
        out["distance"] = dist[0][1:].round(3)
        return self.df.loc[i, "dish"], out.reset_index(drop=True)


if __name__ == "__main__":
    rec = Recommender()
    print(rec.recommend(goal="Muscle Gain", ingredients=["paneer", "onion", "tomato", "spinach"],
                        max_time=40).to_string())
    base, sim = rec.similar_dishes("Hot tea")
    print(f"\nDishes similar to {base}:\n{sim.to_string()}")
