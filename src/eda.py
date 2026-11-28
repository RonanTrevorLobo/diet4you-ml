"""Exploratory data analysis: charts and key facts.  Owner: Rinku Seervi.

Saves PNG charts to outputs/ and prints the numbers used on the slides.
"""
import matplotlib
matplotlib.use("Agg")          # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src import config as C
from src.data_preprocessing import get_clean_data

sns.set_theme(style="whitegrid")
GREEN, ORANGE = "#2f8f5b", "#e8742a"


def _save(fig, name):
    path = C.OUTPUT_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path.name)


def key_facts(df):
    corr = df[C.NUTRIENT_COLS + ["time_min"]].corr()
    print(f"Dishes: {len(df)}   Columns used: {len(C.NUTRIENT_COLS) + 1} numeric")
    print(f"Calories vs fats correlation  : {corr.loc['calories', 'fats']:.2f}")
    print(f"Calories vs time correlation  : {corr.loc['calories', 'time_min']:.2f}")
    print(f"Very salty dishes (>2000 mg)  : {(df['sodium'] > 2000).sum()}")
    quick_light = ((df['calories'] < 200) & (df['time_min'] <= 30)).sum()
    print(f"Under 200 kcal and <= 30 min  : {quick_light}")
    print("Goal labels:\n" + df["goal"].value_counts().to_string())


def plot_distributions(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df["calories"], bins=30, color=GREEN, ax=ax[0])
    ax[0].set(title="Calories per dish", xlabel="kcal")
    sns.histplot(df["time_min"].clip(upper=180), bins=30, color=ORANGE, ax=ax[1])
    ax[1].set(title="Preparation time (capped at 180 min)", xlabel="minutes")
    _save(fig, "eda_distributions.png")


def plot_correlation(df):
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df[C.NUTRIENT_COLS + ["time_min"]].corr(), annot=True, fmt=".2f",
                cmap="RdYlGn", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Correlation between nutrients")
    _save(fig, "eda_correlation.png")


def plot_goals(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    order = df["goal"].value_counts().index
    sns.countplot(data=df, x="goal", order=order, color=GREEN, ax=ax[0])
    ax[0].set(title="Dishes per goal label", xlabel="", ylabel="dishes")
    sns.boxplot(data=df, x="goal", y="calories", order=order, color="#cfe5d6", ax=ax[1])
    ax[1].set(title="Calories by goal label", xlabel="", ylabel="kcal")
    _save(fig, "eda_goals.png")


def plot_top_ingredients(df, n=15):
    counts = pd.Series([i for lst in df["ingredient_list"] for i in lst]).value_counts().head(n)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=counts.values, y=counts.index, color=ORANGE, ax=ax)
    ax.set(title=f"{n} most common ingredients", xlabel="dishes using it", ylabel="")
    _save(fig, "eda_top_ingredients.png")


def run():
    df = get_clean_data()
    key_facts(df)
    plot_distributions(df)
    plot_correlation(df)
    plot_goals(df)
    plot_top_ingredients(df)


if __name__ == "__main__":
    run()
