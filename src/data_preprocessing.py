"""Load, clean and label the dataset.  Owner: S Himashree.

Steps (same as the 'Data processing' slide):
  1. load the CSV and rename columns
  2. fill missing Vitamin C / Folate with the column median
  3. split the Ingredients text into a clean list
  4. derive a goal label from nutrition rules (the CSV has none)
"""
import pandas as pd

from src import config as C


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    """Read the CSV and give columns short names."""
    df = pd.read_csv(path)
    return df.rename(columns=C.RENAME)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps, tidy text, add helper columns."""
    df = df.copy()
    df["dish"] = df["dish"].str.strip()
    df = df.drop_duplicates(subset="dish").reset_index(drop=True)

    # Median is robust to the very large outliers (e.g. pickles with huge sodium)
    medians = df[C.NUTRIENT_COLS].median()
    df[C.NUTRIENT_COLS] = df[C.NUTRIENT_COLS].fillna(medians)

    df["ingredients"] = df["ingredients"].fillna("").str.lower()
    df["ingredient_list"] = df["ingredients"].apply(parse_ingredients)
    df["n_ingredients"] = df["ingredient_list"].apply(len)

    # % of calories from protein (1 g protein = 4 kcal)
    df["protein_pct"] = (df["protein"] * 4 / df["calories"].clip(lower=1)) * 100
    return df


def parse_ingredients(text: str) -> list:
    """'Water, Tea leaves, milk' -> ['water', 'tea leaves', 'milk']"""
    return [p.strip().lower() for p in str(text).split(",") if p.strip()]


def assign_goal(row) -> str:
    """Rule-based goal label. First matching rule wins."""
    if row["calories"] <= C.WEIGHT_LOSS_MAX_KCAL and row["fibre"] >= C.WEIGHT_LOSS_MIN_FIBRE:
        return "Weight Loss"
    if row["protein_pct"] >= C.MUSCLE_MIN_PROTEIN_PCT and row["protein"] >= C.MUSCLE_MIN_PROTEIN_G:
        return "Muscle Gain"
    if row["sodium"] <= C.HEART_MAX_SODIUM_MG and row["sugar"] <= C.HEART_MAX_SUGAR_G:
        return "Heart Friendly"
    return "Balanced"


def add_goal_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["goal"] = df.apply(assign_goal, axis=1)
    return df


def get_clean_data() -> pd.DataFrame:
    """One call used by every other module."""
    return add_goal_label(clean(load_raw()))


if __name__ == "__main__":
    data = get_clean_data()
    print(data.shape)
    print(data["goal"].value_counts())
