"""Run the whole Diet4You ML pipeline in one command.   Owner: Ronan Trevor Lobo.

    python main.py            # EDA -> train -> evaluate -> demo recommendation

Everything it creates goes to outputs/ (charts, metrics) and models/.
"""
import time

from src import eda, evaluate, train_models
from src.data_preprocessing import get_clean_data
from src.predict import analyse_ingredients
from src.recommender import Recommender


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def main():
    t0 = time.time()

    banner("STEP 1  Load and clean the dataset")
    df = get_clean_data()
    print(f"{len(df)} dishes, goal labels: {df['goal'].value_counts().to_dict()}")

    banner("STEP 2  Exploratory data analysis (charts)")
    eda.run()

    banner("STEP 3  Train and compare models")
    train_models.train_all()

    banner("STEP 4  Evaluate")
    evaluate.run()

    banner("STEP 5  Demo: the Diet4You experience")
    print("User: goal = Muscle Gain, max 40 min, has paneer / onion / tomato / spinach\n")
    rec = Recommender(df)
    print(rec.recommend(goal="Muscle Gain", ingredients=["paneer", "onion", "tomato", "spinach"],
                        max_time=40, top_n=5).to_string())
    print("\nWhat does the model think of: chicken, onion, tomato, ginger, garlic (40 min)?")
    print(analyse_ingredients(["chicken", "onion", "tomato", "ginger", "garlic"], 40))
    base, sim = rec.similar_dishes("Paneer curry")
    print(f"\nDishes similar to '{base}':\n{sim.to_string()}")

    print(f"\nDone in {time.time() - t0:.0f}s. Charts and metrics are in the outputs/ folder.")


if __name__ == "__main__":
    main()
