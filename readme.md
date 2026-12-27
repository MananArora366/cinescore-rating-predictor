# CineScore — Movie Rating Predictor

Compares regression pipelines that predict a film's IMDb rating from
**pre-release metadata only** — runtime, certificate, director, and lead actor —
benchmarked against a median DummyRegressor baseline.
No post-release signals such as vote counts or box office are used, so the setup
mirrors what you would actually know before a film comes out.

Built on the IMDb Top 1000 dataset.

---

## 🧰 Tech stack

| | Role |
| :--- | :--- |
| **scikit-learn** | Linear, Ridge, and Random Forest pipelines, DummyRegressor baseline, train/test split, and metrics |
| **pandas** | Loading, cleaning, and train-only frequency encoding for director and lead actor |
| **NumPy** | Numeric arrays and sampling |
| **matplotlib** | Predicted-vs-actual and model comparison charts |

**Why frequency encoding.** Director and lead actor are high-cardinality — a
thousand films means hundreds of distinct names. One-hot encoding would produce
more columns than rows and overfit immediately. Frequencies are fitted strictly
on the training fold (with zero-frequency imputation for unseen names in the test
set), capturing relative track record without leaking test set labels or counts.

---

## ▶️ Usage

```bash
python "IMDB rating and movie prediction sytem.py"
```

Runs end to end and prints a comparison of the models against the baseline:

| Section | What it shows |
| :--- | :--- |
| Data prep | Rows split (80/20), train-only frequency encoding applied |
| Per model | R² and MAE on the held-out test set |
| Baseline | Comparison with `DummyRegressor(strategy='median')` |
| Plot | 4-panel comparison including predicted vs actual rating |

Nothing is interactive and no arguments are needed — the dataset path is fixed
and the split is seeded (`random_state=42`), so runs give reproducible metrics.

---

## 🌟 What it does

* 🎯 **Pre-release feature selection** — `Runtime`, `Certificate`, `Director`,
  `Star1`. Deliberately excludes anything only knowable after release, which
  would leak the target.
* 🧹 **Leak-free preprocessing** — train/test split is performed *before*
  computing frequency encodings. Test-set frequencies are mapped from training
  distributions with a default of 0.0 for directors/actors unseen in training.
  `Certificate` is one-hot encoded with unseen categories ignored.
* ⚖️ **Dummy baseline comparison** — benchmarks all models against a
  `DummyRegressor(strategy='median')` to verify whether features provide
  genuine predictive signal.
* ⚙️ **Pipelines compared** — `DummyRegressor(strategy='median')`,
  ordinary `LinearRegression`, `Ridge` (L2 regularization, `alpha=1.0`), and
  `RandomForestRegressor` (`n_estimators=100`, `max_depth=5` to prevent overfitting).
* 📊 **Evaluation** — R² and MAE evaluated on a held-out 20% test split
  (`random_state=42`), plus a worked prediction for a hypothetical film.

---

## 📉 Results — and why they look the way they do

| Model | R² | MAE |
| :--- | ---: | ---: |
| Dummy Regressor (Median Baseline) | −0.020 | 0.207 |
| Random Forest | 0.014 | 0.204 |
| Ridge Regression | 0.044 | 0.205 |
| Linear Regression | 0.059 | 0.201 |

**What this held-out comparison shows:**

1. **The baseline sets the benchmark:** Predicting the median training rating
   for every test film yields an MAE of 0.207 rating points. The learned models
   achieve MAEs between 0.201 and 0.205 — an improvement of less than 0.007
   rating points.
2. **Selection truncation in IMDb Top 1000:** The dataset only contains the top
   1,000 highest-rated movies on IMDb, with ratings compressed into a narrow
   window between 7.6 and 9.3 (sample variance $\approx 0.07$). Because low and
   average films are entirely excluded, the models cannot learn the contrast
   between a bad film and a masterpiece.
3. **Pre-release metadata limits:** Within an already-elite sample of films,
   pre-release signals (runtime, age certificate, director/actor frequency)
   account for less than 6% of the remaining rating variance.
4. **Prediction spread is not confidence:** The models can give different
   point predictions for the same film. Their spread does not estimate a
   calibrated prediction interval.

---

## 📁 Structure

```text
cinescore-rating-predictor/
├── IMDB rating and movie prediction sytem.py   # Full pipeline
├── imdb_top_1000.csv                           # Dataset (1,000 rows)
├── model_performance_comparison.png            # Saved evaluation plots
├── requirements.txt
└── readme.md
```

---

## 🔧 Setup

```bash
git clone https://github.com/MananArora366/cinescore-rating-predictor.git
cd cinescore-rating-predictor
pip install -r requirements.txt
python "IMDB rating and movie prediction sytem.py"
```

Prints the metrics table, a prediction for a hypothetical film, a list of
similar films from the dataset, and generates comparison plots.

**Dependencies:** pandas, numpy, matplotlib, scikit-learn.

---

## ⚠️ Known limitations

- **Restricted dataset:** The IMDb Top 1000 contains only highly rated films.
  These results apply to the held-out films in this sample. A broader dataset
  would be needed to evaluate performance on typical releases.
- **No cross-validation:** A single 80/20 split on 1,000 rows makes metrics
  sensitive to the particular train/test partition. K-fold cross-validation
  would yield more stable variance estimates.
- **No hyperparameter tuning:** Ridge $\alpha$ and Random Forest tree parameters
  were set statically rather than tuned via cross-validated grid search.
- **Unused modalities:** Film genre, synopsis text embeddings, and production
  studio were excluded from the baseline feature set.

---

## 📝 Context

Originally submitted as university coursework (Assessment 2, Middlesex
University Dubai).

---

## 👨‍💻 Author

**Manan Arora**
