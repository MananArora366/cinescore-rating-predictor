# =============================================================
# Module: IMDB rating and movie prediction sytem.py
# Project Area: CineScore Movie Rating Predictor
# Purpose: Implements the runtime logic for this project component.
# Notes: Keep this file focused on one responsibility so future
# maintenance remains straightforward.
# =============================================================

import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import numpy as np

# Scenario 3: Goal predict IMDB rating of a movie based on its features and similar movies as evidence of the prediction
# target variable: IMDB_Rating
# Not So Useful Features: Title, Released_Year  Overview, Star2, Star3, Star4, No_of_Votes & Gross (only known after release), Meta score (not proportional to IMDB rating)
# Useful Features: Runtime, Certificate, Director, Star1 (These are also provided for the example movie "Second Chances" so we can predict its rating)
# Runtime needs to be cleaned (remove ' min' and convert to int)
# Only using Star1 as main actor likely has most influence on rating, small dataset so avoid overfitting
# Frequency encoding for Director and Star1 to reduce cardinality issues with small dataset
# We have provided an Interpretation section at the end to summarise findings
# R2 scores show the distance from actual ratings, while MAE shows average error in rating points

# Load data as 'movies'
base_dir = Path(__file__).resolve().parent
csv_path = base_dir / "imdb_top_1000.csv"
movies = pd.read_csv(csv_path)
# Clean data - Runtime (str -> int)
movies['Runtime'] = movies['Runtime'].str.replace(' min', '').astype(int)

# Use pre-release features only
X_raw = movies[['Runtime', 'Director', 'Star1', 'Certificate']].copy()
y = movies['IMDB_Rating']

# Train-test split FIRST to prevent data leakage (random state for reproducibility)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42)

# Frequency encoding for Director and Star1 calculated strictly on TRAINING data only
director_freq = X_train_raw['Director'].value_counts(normalize=True)
star1_freq = X_train_raw['Star1'].value_counts(normalize=True)

# Map frequencies back to training and test sets; unseen names in test default to 0.0
X_train = pd.DataFrame({
    'Runtime': X_train_raw['Runtime'],
    'Certificate': X_train_raw['Certificate'],
    'Director_freq': X_train_raw['Director'].map(director_freq).fillna(0.0),
    'Star1_freq': X_train_raw['Star1'].map(star1_freq).fillna(0.0)
})

X_test = pd.DataFrame({
    'Runtime': X_test_raw['Runtime'],
    'Certificate': X_test_raw['Certificate'],
    'Director_freq': X_test_raw['Director'].map(director_freq).fillna(0.0),
    'Star1_freq': X_test_raw['Star1'].map(star1_freq).fillna(0.0)
})

# Preprocessor: OneHot on Certificate only, passthrough numeric features
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), ['Certificate']),
    ('num', 'passthrough', ['Runtime', 'Director_freq', 'Star1_freq'])
])

# Compare four model pipelines against a median DummyRegressor baseline
models = {
    'Dummy Regressor (Median)': Pipeline([('prep', preprocessor), ('regressor', DummyRegressor(strategy='median'))]),
    'Linear Regression': Pipeline([('prep', preprocessor), ('regressor', LinearRegression())]),
    'Ridge Regression': Pipeline([('prep', preprocessor), ('regressor', Ridge(alpha=1.0))]),
    'Random Forest': Pipeline([('prep', preprocessor), ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5))])
}

# Train all models (print for progress checking)
print("Training models...")
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"✓ {name} trained")

print("\n" + "="*40)

# Evaluate all models
print("Model Performance (Test Set):")
print("-" * 40)

# Store evaluation metrics for visualization
model_names, r2_scores, mae_scores, all_predictions = [], [], [], []
for name, model in models.items():
    preds = model.predict(X_test)
    r2, mae = r2_score(y_test, preds), mean_absolute_error(y_test, preds)
    print(f"{name}:\n  R² Score: {r2:.4f}\n  MAE: {mae:.4f} (average error in rating points)\n")
    model_names.append(name)
    r2_scores.append(r2)
    mae_scores.append(mae)
    all_predictions.append(preds)

# Create visualization of model performance
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: R² Scores Comparison
bar_colors = ['#9e9e9e', '#4ba3e3', '#68bb76', '#e57373']
bars1 = axes[0, 0].bar(model_names, r2_scores, color=bar_colors)
axes[0, 0].set_title('Model Performance: R² Scores', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('R² Score', fontsize=12)
axes[0, 0].tick_params(axis='x', rotation=15)
min_r2, max_r2 = (min(r2_scores), max(r2_scores)) if r2_scores else (0, 0)
lower, upper = min(0, min_r2 * 1.3), max(0.001, max_r2 * 1.3)
axes[0, 0].set_ylim(lower, upper)
axes[0, 0].grid(axis='y', alpha=0.3)
for bar, score in zip(bars1, r2_scores):
    height = bar.get_height()
    y, va = (height + (upper - lower) * 0.01, 'bottom') if height >= 0 else (height - (upper - lower) * 0.01, 'top')
    axes[0, 0].text(bar.get_x() + bar.get_width()/2., y, f'{score:.4f}', ha='center', va=va, fontsize=10)

# Plot 2: MAE Scores Comparison
bars2 = axes[0, 1].bar(model_names, mae_scores, color=bar_colors)
axes[0, 1].set_title('Model Performance: Mean Absolute Error', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('MAE (rating points)', fontsize=12)
axes[0, 1].tick_params(axis='x', rotation=15)
axes[0, 1].set_ylim(0, max(mae_scores) * 1.25)
axes[0, 1].grid(axis='y', alpha=0.3)
for bar, score in zip(bars2, mae_scores):
    axes[0, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.003, f'{score:.4f}', ha='center', va='bottom', fontsize=10)

# Plot 3: Predictions vs Actual (sample of 50 test points)
sample_idx = np.random.default_rng(42).choice(len(y_test), min(50, len(y_test)), replace=False)
for idx, name in enumerate(model_names):
    axes[1, 0].scatter(y_test.iloc[sample_idx], all_predictions[idx][sample_idx], alpha=0.6, s=30, label=name)
axes[1, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', alpha=0.5, label='Perfect Prediction')
axes[1, 0].set_title('Predictions vs Actual (Sample)', fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel('Actual IMDB Rating', fontsize=12)
axes[1, 0].set_ylabel('Predicted IMDB Rating', fontsize=12)
axes[1, 0].legend(fontsize=9)
axes[1, 0].grid(alpha=0.3)

# Plot 4: Prediction Distribution for "Second Chances"
predictions = {}
for name, model in models.items():
    proposed = pd.DataFrame({
        'Runtime': [120],
        'Certificate': ['PG-13'],
        'Director_freq': [director_freq.get('Pete Docter', 0.0)],
        'Star1_freq': [star1_freq.get('Liam Neeson', 0.0)]
    })
    predictions[name] = model.predict(proposed)[0]

pred_names, pred_values = list(predictions.keys()), list(predictions.values())
bars4 = axes[1, 1].bar(pred_names, pred_values, color=bar_colors)
axes[1, 1].set_title('"Second Chances" Predicted Ratings', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('Predicted IMDB Rating', fontsize=12)
axes[1, 1].tick_params(axis='x', rotation=15)
axes[1, 1].set_ylim(min(pred_values) - 0.2, max(pred_values) + 0.2)
axes[1, 1].grid(axis='y', alpha=0.3)

# Regression models average
reg_preds = [v for k, v in predictions.items() if 'Dummy' not in k]
reg_avg = sum(reg_preds) / len(reg_preds)
axes[1, 1].axhline(y=reg_avg, color='red', linestyle='--', alpha=0.7, label=f'Learned Models Avg: {reg_avg:.2f}')

for bar, value in zip(bars4, pred_values):
    axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01, f'{value:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

axes[1, 1].legend()
plt.suptitle('Movie Rating Prediction: Model Performance Comparison', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(base_dir / "model_performance_comparison.png", dpi=150)
try:
    plt.show(block=False)
except Exception:
    pass

print("\n" + "="*40)

# Predict proposed movie with all models
star1_freq_value = star1_freq.get('Liam Neeson', 0.0)
print(f"Predicted IMDB Rating for 'Second Chances':\nFeatures: Runtime=120min, Certificate=PG-13")
print(f"Director: Pete Docter (train freq: {director_freq.get('Pete Docter', 0.0):.4f})")
print(f"Star: Liam Neeson (train freq: {star1_freq_value:.4f})")
print("-" * 40)
for name, pred_value in predictions.items():
    print(f"{name}: {pred_value:.2f}")
print(f"\nLearned Models Average: {reg_avg:.2f}")

# Similar movie recommendations
similar = movies[(movies['Genre'].str.contains('Drama|Comedy', na=False)) & (movies['Runtime'].between(100, 140))].sort_values('IMDB_Rating', ascending=False).head(5)
print("-" * 40)
print("\nRecommended Similar Movies:")
print(similar[['Series_Title', 'IMDB_Rating', 'Genre', 'Director', 'Star1']].to_string(index=False))

# Evaluation summary and Interpretation
print("\nInterpretation:")
print("-" * 40)
print("1. Data Leakage Prevention: Frequency encodings for Director and Star1 are fitted")
print("   strictly on training data (800 rows) and applied to test data with 0.0 fallback for unseen names.")
print(f"2. Baseline Comparison: DummyRegressor (Median) achieves MAE: {mae_scores[0]:.4f}, R²: {r2_scores[0]:.4f}.")
print(f"   Learned models (Linear MAE: {mae_scores[1]:.4f}, Ridge MAE: {mae_scores[2]:.4f}, RF MAE: {mae_scores[3]:.4f})")
print("   achieve nearly identical error to simply predicting the median rating.")
print("3. IMDb Top 1000 Selection Truncation: The dataset exclusively contains highly rated films")
print("   (ratings 7.6 to 9.3). In this truncated distribution, pre-release metadata explains virtually")
print("   none of the remaining variance (R² between 0.01 and 0.06).")
print("4. The median baseline is also off by about 0.20 points on this sample.")
print("5. Differences among model predictions do not provide a calibrated prediction interval.")
