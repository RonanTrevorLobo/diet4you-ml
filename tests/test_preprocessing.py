"""Tests for data_preprocessing.py.  Owner: S Himashree."""
from src import config as C
from src.data_preprocessing import (assign_goal, get_clean_data,
                                    parse_ingredients)


def test_parse_ingredients_splits_and_lowercases():
    assert parse_ingredients("Water, Tea leaves,  milk ") == ["water", "tea leaves", "milk"]


def test_no_missing_values_after_cleaning():
    df = get_clean_data()
    assert df[C.NUTRIENT_COLS].isna().sum().sum() == 0


def test_no_duplicate_dishes_and_row_count():
    df = get_clean_data()
    assert df["dish"].is_unique
    assert len(df) == 1014


def test_every_dish_has_a_valid_goal():
    df = get_clean_data()
    assert set(df["goal"]) <= set(C.GOALS)


def test_goal_rules():
    base = dict(calories=100, fibre=3, protein=1, protein_pct=4, sodium=500, sugar=10)
    assert assign_goal(base) == "Weight Loss"
    muscle = dict(base, calories=300, fibre=0, protein=20, protein_pct=27)
    assert assign_goal(muscle) == "Muscle Gain"
    heart = dict(base, calories=300, fibre=0, sodium=50, sugar=1)
    assert assign_goal(heart) == "Heart Friendly"
    assert assign_goal(dict(base, calories=300, fibre=0)) == "Balanced"
