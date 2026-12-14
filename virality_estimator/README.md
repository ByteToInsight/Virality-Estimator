# Virality Estimator for Short-Form Content

An end-to-end machine learning application that predicts the viral potential of
short-form video titles/hooks (TikTok, Instagram Reels, YouTube Shorts) and gives
actionable, context-aware suggestions to improve them.

The project follows the complete ML lifecycle: synthetic data generation, NLP-based
feature extraction, multi-model training and comparison, model serialization, and an
interactive Streamlit web application.

## Features

- Instant virality score (0–100%) for any title/hook.
- Tier classification: High (>=75%), Moderate (50–74%), Low (<50%).
- Detailed breakdown of all 11 NLP and structural features.
- Context-aware improvement suggestions.
- AI-optimized title rewrite generated from viral templates.
- Graceful handling of empty, single-word, numeric, and symbol-only inputs.
- Premium custom CSS UI with gradient backgrounds and glassmorphism-style cards.

## Tech Stack

- Python 3.9+
- scikit-learn (Logistic Regression, Random Forest, Decision Tree)
- TextBlob (sentiment analysis)
- Streamlit (web application)
- pandas, NumPy, matplotlib, seaborn, joblib

## Project Structure

```
virality_estimator/
├── notebook.ipynb        # Complete ML pipeline (Steps 1-10)
├── app.py                # Streamlit web application
├── data.csv              # Synthetic training dataset (12,000 samples)
├── model.pkl             # Trained and serialized ML model
├── requirements.txt      # Python dependencies
├── README.md             # Quick-start documentation
└── WALKTHROUGH.md        # Detailed project walkthrough
```

## Quick Start

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. (Optional) Regenerate the dataset and model by running `notebook.ipynb`
   from top to bottom. This creates `data.csv` and `model.pkl` in the project
   folder.

3. Launch the Streamlit app:

   ```bash
   streamlit run app.py
   ```

   If `streamlit` is not on your PATH, use:

   ```bash
   python -m streamlit run app.py
   ```

4. Open the URL shown in the terminal (typically http://localhost:8501),
   enter a hook/title, choose a video length, and press **Estimate Virality**.

## How It Works

### 11 Features

| Feature | Description |
| --- | --- |
| `hook_score` | Density of 20 viral trigger keywords, scaled 0–10 |
| `sentiment_score` | TextBlob polarity (-1 to 1) |
| `emotional_intensity` | Absolute value of sentiment |
| `power_word_count` | Count of power words from a 45-word vocabulary |
| `title_length` | Character count |
| `word_count` | Number of words |
| `number_present` | 1 if the title contains a digit |
| `exclamation_present` | 1 if the title contains `!` |
| `question_present` | 1 if the title contains `?` |
| `caps_ratio` | Uppercase characters / total characters |
| `video_length` | Video duration in seconds (user input) |

### Synthetic Data

The notebook generates 12,000 samples across four quality tiers:

| Tier | Type | Share | Viral Rate |
| --- | --- | --- | --- |
| 1 | Catchy / Clickable | 20% | ~65% |
| 2 | Decent Titles | 30% | ~25% |
| 3 | Weak / Boring | 30% | ~6% |
| 4 | Junk / Random | 20% | 0% |

### Models

Three scikit-learn Pipelines (StandardScaler + classifier) are trained and compared
on Accuracy, Precision, Recall, and F1 Score. The model with the highest F1 Score is
selected automatically and saved together with metadata to `model.pkl`.

## Model Artifact

`model.pkl` is a dictionary containing:

- `model` — the best scikit-learn Pipeline.
- `features` — ordered list of the 11 feature names.
- `info` — metadata: best model name, F1 score, accuracy, total samples, Python version.

## Notes

- The training data is synthetic, so scores demonstrate the ML pipeline rather than
  guarantees about real platform performance.
- The feature extraction logic is intentionally duplicated in `notebook.ipynb` and
  `app.py` exactly as specified in the project report, keeping training and inference
  consistent.
