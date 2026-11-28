"""Tests for recommender.py.  Owner: Sai Harshitha."""
import pytest

from src.recommender import Recommender, _has, _norm


@pytest.fixture(scope="module")
def rec():
    return Recommender()


def test_norm_and_has():
    assert _norm("Onions") == "onion"
    assert _has({"tomato"}, "tomato puree")
    assert _has(set(), "salt")                 # staples are always available
    assert _has(set(), "oil or butter")        # 'oil' is a staple
    assert not _has({"paneer"}, "chicken")


def test_time_limit_is_respected(rec):
    out = rec.recommend(goal="Weight Loss", ingredients=["onion"], max_time=20, top_n=10)
    assert (out["time_min"] <= 20).all()


def test_calorie_limit_is_respected(rec):
    out = rec.recommend(max_calories=100, top_n=10)
    assert (out["calories"] <= 100).all()


def test_results_sorted_and_missing_listed(rec):
    out = rec.recommend(goal="Muscle Gain", ingredients=["paneer", "spinach"], top_n=5)
    assert list(out["score"]) == sorted(out["score"], reverse=True)
    assert {"dish", "missing", "have", "need"} <= set(out.columns)


def test_paneer_in_kitchen_gives_paneer_dish(rec):
    out = rec.recommend(goal="Muscle Gain", ingredients=["paneer", "onion", "tomato"], top_n=3)
    assert out["dish"].str.lower().str.contains("paneer").any()


def test_bad_goal_rejected(rec):
    with pytest.raises(ValueError):
        rec.recommend(goal="Get Famous")


def test_similar_dishes(rec):
    base, sim = rec.similar_dishes("Hot tea")
    assert len(sim) == 5 and base not in set(sim["dish"])
    with pytest.raises(KeyError):
        rec.similar_dishes("zzzz not a dish")
