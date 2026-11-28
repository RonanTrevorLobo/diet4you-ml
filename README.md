# Diet4You: ML engine

An AI that suggests Indian dishes matching your **nutrition goal, available time and the ingredients in your kitchen**.
This repository is the machine-learning part of the project (Skill Lab AIML). The UI is the *Eat Desi, Move Faster* React app from our FSD project; this engine plugs into it through a small API (see `docs/ui_integration.md`).

**Dataset:** `data/Indian_Food_Nutrition_Updated.csv`, sourced from the Anuvaad Indian Nutrient Database (INDB), processed and cleaned for usability, with our added `Ingredients` and `Time Taken (minutes)` columns. 1,014 dishes x 14 columns.

## What the ML does

| # | Task | Type | Algorithms compared |
|---|------|------|---------------------|
| 1 | Predict a dish's **diet goal** (Weight Loss / Muscle Gain / Heart Friendly / Balanced) from nutrition values | Classification | Baseline, Logistic Regression, Decision Tree, Random Forest |
| 2 | Predict the same goal from **ingredients + time only** (what the app really has) | Classification (TF-IDF text features) | same |
| 3 | Estimate **calories** from ingredients + time | Regression | Baseline, Ridge, Random Forest |
| 4 | **Recommend dishes** for goal + time + kitchen, listing missing ingredients | Content-based recommender | scoring rule |
| 5 | **Similar dishes** ("more like this") | K-Nearest-Neighbours (cosine) | KNN |

## Run it (VS Code)

1. Open this folder in VS Code (`File > Open Folder`). Open a terminal (`Ctrl + ~`).
2. Create an environment and install:
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows PowerShell
   source .venv/bin/activate       # Mac / Linux
   pip install -r requirements.txt
   ```
   (Choose `.venv` as the interpreter if VS Code asks.)
3. New to this? Read `BEGINNER_GUIDE.md` first. Type your own ingredients with `python ask.py`.
   Run everything: `python main.py` (about 30 seconds). Charts and metrics appear in `outputs/`.
4. Run the tests: `pytest`
5. Start the web demo: `python -m src.api` then open http://localhost:5001

Each file also runs on its own, for example `python -m src.recommender` or `python -m src.eda`.

## Project structure

```
diet4you_ml/
├── main.py                    run the whole pipeline
├── requirements.txt  .gitignore  README.md  TEAM_TASKS.md
├── data/Indian_Food_Nutrition_Updated.csv
├── src/
│   ├── config.py              paths, column names, goal thresholds
│   ├── data_preprocessing.py  load, clean, label
│   ├── eda.py                 charts and key facts
│   ├── features.py            nutrition and TF-IDF feature builders
│   ├── train_models.py        train, compare, save models
│   ├── evaluate.py            confusion matrices, calorie plot, recommender check
│   ├── recommender.py         recommend() and similar_dishes()
│   ├── predict.py             analyse_ingredients() for new input
│   └── api.py                 Flask API for the React UI
├── tests/                     21 tests
├── docs/ui_integration.md
├── models/                    saved models (created by main.py)
└── outputs/                   charts + metrics.json (created by main.py)
```

## Results (test set = 20% of dishes the model never saw)

| Model | Metric | Baseline | Best model |
|---|---|---|---|
| Goal from nutrition values | macro-F1 | 0.15 | **0.93** (Random Forest) |
| Goal from ingredients only | macro-F1 | 0.15 | **0.57** (Random Forest) |
| Calories from ingredients | MAE / R² | 150 kcal / 0.00 | **80 kcal / 0.62** (Random Forest) |
| Recommender "hide and find" | hit@5 | n/a | **95%** (94 of 99 dishes) |

Exact numbers are written to `outputs/metrics.json` each run (the seed is fixed, so they repeat).

## Honest limitations

- **The dataset has no goal label.** We derive it from nutrition rules (`src/config.py`). So task 1 is partly circular: the model re-discovers our rules. It proves the pipeline works; task 2 (ingredients only) is the real learning problem, and at 0.57 macro-F1 it is clearly better than guessing but far from perfect. Muscle Gain is the hardest class (only 102 dishes).
- The recommender check is a self-test (we give it 70% of a dish's own ingredients), so 95% shows it behaves sensibly, not that users will love every pick.
- Nutrition values are per serving estimates and not medical advice. Ingredient matching is word-based ("tomato" matches "tomato puree").
- Small dataset (1,014 dishes), so results move a little with a different split.

## Next steps

Tune hyper-parameters, test text models that understand ingredient meaning, add user-feedback ("I liked this") to personalise ranking, add allergy filters, and connect the API to the React UI screens.
