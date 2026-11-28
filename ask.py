"""Type what you have, get dish picks.   Owner: Ronan Trevor Lobo.

Run:   python ask.py
"""
from src import config as C
from src.predict import _FILES, analyse_ingredients
from src.recommender import Recommender


def ask_goal():
    print("\nWhat is your goal?")
    for i, g in enumerate(C.GOALS, 1):
        print(f"  {i}. {g}")
    raw = input("Type 1-4, or just press Enter for no preference: ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(C.GOALS):
        return C.GOALS[int(raw) - 1]
    return None


def ask_time():
    raw = input("\nMaximum cooking time in minutes (press Enter for no limit): ").strip()
    return float(raw) if raw.replace(".", "", 1).isdigit() else None


def ask_ingredients():
    while True:
        raw = input("\nWhich ingredients do you have? Separate with commas\n"
                    "(example: paneer, onion, tomato, spinach)\n> ").strip()
        items = [x.strip() for x in raw.split(",") if x.strip()]
        if items:
            return items
        print("Please type at least one ingredient.")


def show(rec, goal, items, max_time):
    print("\n" + "=" * 60)
    print("TOP DISH PICKS FOR YOU")
    print("=" * 60)
    out = rec.recommend(goal=goal, ingredients=items, max_time=max_time, top_n=5)
    if out.empty:
        print("No dish fits that time limit. Try a longer time.")
    for i, r in out.iterrows():
        print(f"\n{i + 1}. {r['dish']}")
        print(f"   {r['calories']} kcal | {r['protein_g']} g protein | "
              f"{r['time_min']} min | label: {r['goal']}")
        print(f"   You have {r['have']} of {r['need']} ingredients.")
        print(f"   Missing: {r['missing'] or 'nothing!'}")

    print("\n" + "-" * 60)
    print("WHAT THE MODEL THINKS OF YOUR INGREDIENTS (as one dish)")
    print("-" * 60)
    a = analyse_ingredients(items, max_time or 30)
    print(f"Best-fit goal : {a['predicted_goal']}")
    print(f"Est. calories : about {a['estimated_calories']} kcal")
    print("Confidence    : " + ", ".join(f"{g} {p:.0%}" for g, p in a["goal_probabilities"].items()))


def main():
    print("=" * 60)
    print(" Diet4You: tell us what you have, we suggest what to cook")
    print("=" * 60)
    if not all(p.exists() for p in _FILES.values()):
        print("First run: training the models. This takes about 30 seconds...")
        from src.train_models import train_all
        train_all()
    print("Loading dishes...")
    rec = Recommender()
    while True:
        goal, max_time, items = ask_goal(), ask_time(), ask_ingredients()
        show(rec, goal, items, max_time)
        if input("\nTry again? (y/n): ").strip().lower() != "y":
            print("Bye!")
            break


if __name__ == "__main__":
    main()
