"""Shared settings for Diet4You ML.  Owner: Ronan Trevor Lobo.

Every other file imports paths, column names and goal rules from here,
so a threshold is changed in ONE place only.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "Indian_Food_Nutrition_Updated.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Raw CSV column  ->  short, code-friendly name
RENAME = {
    "Dish Name": "dish",
    "Calories (kcal)": "calories",
    "Carbohydrates (g)": "carbs",
    "Protein (g)": "protein",
    "Fats (g)": "fats",
    "Free Sugar (g)": "sugar",
    "Fibre (g)": "fibre",
    "Sodium (mg)": "sodium",
    "Calcium (mg)": "calcium",
    "Iron (mg)": "iron",
    "Vitamin C (mg)": "vitamin_c",
    "Folate (µg)": "folate",
    "Ingredients": "ingredients",
    "Time Taken (minutes)": "time_min",
}

NUTRIENT_COLS = ["calories", "carbs", "protein", "fats", "sugar", "fibre",
                 "sodium", "calcium", "iron", "vitamin_c", "folate"]

# The dataset has no goal label, so we DERIVE one from nutrition rules.
# Rules are checked in this order; the first match wins.
GOALS = ["Weight Loss", "Muscle Gain", "Heart Friendly", "Balanced"]

# Thresholds are per serving and are a project assumption (stated in README).
WEIGHT_LOSS_MAX_KCAL = 200
WEIGHT_LOSS_MIN_FIBRE = 1.5
MUSCLE_MIN_PROTEIN_PCT = 15     # % of calories that come from protein
MUSCLE_MIN_PROTEIN_G = 6
HEART_MAX_SODIUM_MG = 150
HEART_MAX_SUGAR_G = 5
