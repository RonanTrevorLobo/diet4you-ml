# Team tasks and GitHub upload plan

Repo name: `diet4you-ml` (public). Branch per person, small commits, **one pull request each**.
Nobody merges their own PR. **Never run `git add .`** (add only the files listed for you).

| Member | Role | Branch | Files they own |
|---|---|---|---|
| **Ronan Trevor Lobo** | Project lead, integration, UI link | `feature/setup-integration` | `ask.py` `BEGINNER_GUIDE.md` `README.md` `requirements.txt` `.gitignore` `main.py` `src/__init__.py` `src/config.py` `src/predict.py` `docs/ui_integration.md` `data/Indian_Food_Nutrition_Updated.csv` `models/.gitkeep` `TEAM_TASKS.md` |
| **S Himashree** | Data cleaning and labelling | `feature/data-preprocessing` | `src/data_preprocessing.py` `tests/__init__.py` `tests/test_preprocessing.py` |
| **Sathvik** | Features and model training | `feature/model-training` | `src/features.py` `src/train_models.py` `tests/test_models.py` |
| **Sai Harshitha** | Recommender and evaluation | `feature/recommender-evaluation` | `src/recommender.py` `src/evaluate.py` `tests/test_recommender.py` |
| **Rinku Seervi** | EDA charts and API for the UI | `feature/eda-api` | `src/eda.py` `src/api.py` `src/demo.html` `tests/test_api.py` |

**Merge order:** Ronan, Himashree, Sathvik, Sai Harshitha, Rinku (later files import earlier ones).

## One-time setup (Ronan)
```
git init
git add README.md requirements.txt .gitignore TEAM_TASKS.md data/Indian_Food_Nutrition_Updated.csv models/.gitkeep src/__init__.py
git commit -m "Initial commit: README, requirements, dataset"
git branch -M main
git remote add origin https://github.com/<RONAN-USERNAME>/diet4you-ml.git
git push -u origin main
```
Then add the other four as collaborators (Settings > Collaborators). They run `git clone <repo-url>`.

## Each person: commands (copy your own block)

First, everyone (except Ronan's first commit above):
```
git checkout main
git pull origin main
git checkout -b feature/YOUR-BRANCH
```
Then copy your files into the cloned folder at the same paths as listed above.

### Ronan: `feature/setup-integration`
```
git add src/config.py
git commit -m "Add shared config: paths, columns and goal thresholds"
git add src/predict.py
git commit -m "Add predict.py: analyse ingredients with trained models"
git add main.py ask.py
git commit -m "Add main.py to run the full pipeline"
git add docs/ui_integration.md
git commit -m "Document how the ML API connects to the React UI"
git push -u origin feature/setup-integration
```

### S Himashree: `feature/data-preprocessing`
```
git add src/data_preprocessing.py
git commit -m "Add data loading, cleaning and goal labelling"
git add tests/__init__.py tests/test_preprocessing.py
git commit -m "Add preprocessing tests"
git push -u origin feature/data-preprocessing
```

### Sathvik: `feature/model-training`
```
git add src/features.py
git commit -m "Add nutrition and TF-IDF ingredient feature builders"
git add src/train_models.py
git commit -m "Add training and comparison of classifiers and regressors"
git add tests/test_models.py
git commit -m "Add model tests (beat the baseline)"
git push -u origin feature/model-training
```

### Sai Harshitha: `feature/recommender-evaluation`
```
git add src/recommender.py
git commit -m "Add content-based dish recommender and KNN similar dishes"
git add src/evaluate.py
git commit -m "Add evaluation: confusion matrices, calorie plot, hit@5"
git add tests/test_recommender.py
git commit -m "Add recommender tests"
git push -u origin feature/recommender-evaluation
```

### Rinku Seervi: `feature/eda-api`
```
git add src/eda.py
git commit -m "Add exploratory analysis charts and key facts"
git add src/api.py src/demo.html
git commit -m "Add Flask API: recommend, analyse, similar"
git add tests/test_api.py
git commit -m "Add API tests"
git push -u origin feature/eda-api
```

Then on GitHub: **Compare & pull request** (base `main`). A different teammate reviews and merges.

## Before you present, be able to say (one line each)
- **Ronan:** `config.py` holds every threshold; `predict.py` turns a user's ingredient list into a goal and calorie estimate; `main.py` runs it all.
- **Himashree:** I fill the 82 missing Vitamin C/Folate values with the median, remove duplicates, and create the goal label from nutrition rules because the dataset has none.
- **Sathvik:** I turn ingredient text into TF-IDF numbers and compare Logistic Regression, Decision Tree and Random Forest against a baseline on unseen dishes.
- **Sai Harshitha:** The recommender scores ingredient match 60%, goal fit 25%, time fit 15%, and lists what is missing; KNN finds similar dishes; I test it by hiding a dish and checking it comes back in the top 5.
- **Rinku:** My charts show the data's shape (calories vs fats r = 0.92); my Flask API is how the React UI will call the models.
