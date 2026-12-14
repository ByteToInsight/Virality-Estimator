# Detailed Project Walkthrough

This document explains how the Virality Estimator is built, how its modules fit
together, and how to reproduce every artifact from scratch.

## 1. Overview

The system has two primary code files:

- `notebook.ipynb` — the complete machine learning pipeline (Steps 1–10).
- `app.py` — the interactive Streamlit web application.

The notebook produces two artifacts consumed by the app:

- `data.csv` — 12,000 synthetic training samples with 11 features plus the `viral` label.
- `model.pkl` — the best trained scikit-learn Pipeline plus feature schema and metadata.

The app loads `model.pkl` once, extracts features from user input, and converts the
classifier's probability output into a 0–100% virality score.

## 2. Notebook Walkthrough

The notebook is organized into ten numbered steps.

### Step 1 — Setup

Imports pandas, NumPy, random, joblib, matplotlib, seaborn, TextBlob, and all required
scikit-learn modules. Random seeds are fixed at 42 for reproducibility.

### Step 2 — Feature Extraction

Defines the feature schema and vocabularies:

- `FEATURE_NAMES` — ordered list of the 11 features.
- `HOOK_KEYWORDS` — 20 viral trigger words/phrases.
- `POWER_WORDS` — 45 psychologically compelling words.
- `extract_features(title, video_length)` — the central function used identically by
  both the notebook and the app. It returns a display dictionary and an ordered feature
  vector.

Feature details:

- Hook score counts how many hook keywords appear, scaled to 0–10.
- Sentiment and emotional intensity come from TextBlob polarity.
- Power word count counts vocabulary matches.
- Binary flags capture numbers, exclamation marks, and question marks.
- Caps ratio is uppercase characters divided by total characters.
- Title length, word count, and video length complete the vector.

### Step 3 — Data Generation

Generates titles for four quality tiers and labels each sample probabilistically:

| Tier | Size | Viral Rate | Title Style |
| --- | --- | --- | --- |
| 1 | 2,400 | 65% | Hook keyword + topic + strong ending, numbers, caps, punctuation |
| 2 | 3,600 | 25% | Decent how-to/guide style titles |
| 3 | 3,600 | 6% | Generic "my daily stuff" titles |
| 4 | 2,400 | 0% | Random junk words and symbols |

The resulting dataset is shuffled.

### Step 4 — Save Data

Exports the dataset to `data.csv` (12,000 rows, 12 columns).

### Step 5 — Train/Test Split

Splits the data 80/20 using `train_test_split()` with `stratify=y` to preserve the
viral/non-viral ratio in both sets.

### Step 6 — Define Models

Creates three scikit-learn Pipelines, each with `StandardScaler` followed by a
classifier:

- Logistic Regression (`max_iter=1000`)
- Random Forest (`n_estimators=150`)
- Decision Tree (`max_depth=8`)

### Step 7 — Train All Models

Fits each pipeline and records Accuracy, Precision, Recall, and F1 Score on the test set.

### Step 8 — Compare Results

Prints a comparison table and draws a grouped bar chart of all metrics.

### Step 9 — Detailed Evaluation

Selects the best model by maximum F1 Score, prints a classification report and confusion
matrix, and visualizes feature importances (tree models) or coefficients (Logistic
Regression).

### Step 10 — Save Model and Verify

Serializes a dictionary to `model.pkl`:

```python
{
    "model": best_pipeline,
    "features": FEATURE_NAMES,
    "info": {
        "best_model": ...,
        "f1_score": ...,
        "accuracy": ...,
        "total_samples": ...,
        "python_version": "3.9",
    },
}
```

Finally, it reloads the artifact and runs four test predictions to confirm the end-to-end
flow.

## 3. Streamlit App Walkthrough

### Layout

- Left column — input panel: title text input, video length slider (1–180 s), and the
  **Estimate Virality** button.
- Right column — results panel: score card, feature breakdown, improvement suggestions,
  and optimized title rewrite.
- Sidebar — model status, trained sample count, and best model name.

### Prediction Flow

1. User enters a title and selects a video length.
2. `extract_features()` computes the 11 features.
3. Features are assembled into a one-row DataFrame in `FEATURE_NAMES` order.
4. The loaded pipeline's `predict_proba()` returns the viral probability.
5. The probability is converted to a 0–100 integer score.
6. Score thresholds assign the tier: High (>=75), Moderate (>=50), Low (<50).

### Results Panel

- **Score card** — gradient percentage and color-coded tier label.
- **Feature Breakdown** — collapsible expander with progress bars for each feature.
- **How to Improve** — `get_suggestions()` generates targeted tips based on weak signals
  such as low hook score, missing power words, missing numbers, long duration, or an
  overly long title. Short and bare-topic titles receive dedicated guidance.
- **Optimized Version** — `rewrite_title()` extracts the topic with `_extract_topic()` and
  fills a randomly selected viral template.

### Model Loading

`load_model()` is decorated with `@st.cache_resource` so the model is read from disk once
per session. If `model.pkl` is missing, the app shows a warning instead of crashing.

## 4. Edge Cases

The source handles:

- Empty input — the app displays a validation error.
- Single-character or single-word input — dedicated short-title suggestions.
- Numbers-only and symbol-only input — safe topic fallback (`"this"`) and no division by
  zero.
- Non-English text — TextBlob/sentiment failures are caught and default to 0.0.

## 5. Reproducing From Scratch

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
# Run all cells top to bottom
streamlit run app.py
```

Or, from a terminal:

```bash
python -m pip install -r requirements.txt
python -m jupyter nbconvert --to notebook --execute notebook.ipynb --inplace
python -m streamlit run app.py
```

## 6. Verification Checklist

- `data.csv` contains 12,000 rows and 12 columns.
- `model.pkl` exists and loads with `joblib.load()`.
- The notebook prints a model comparison table and selects the best model by F1 Score.
- The app starts without errors.
- Typical hooks score higher than junk titles.
- Empty input shows an error; missing model shows a warning.
