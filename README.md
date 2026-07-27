---
title: Cognitive Performance Diagnostics
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
pinned: false
license: mit
---

# 🧠 Cognitive Performance Diagnostics

A Gradio app that estimates a "cognitive performance" score and performance tier
from lifestyle, demographic, and (optionally) cognitive test data, trained on the
`human_cognitive_performance` dataset (80,000 rows).

This started as a Colab prototype (see `notebooks/original_colab_notebook.ipynb`)
and was rebuilt here into a proper, deployable, bug-fixed project.

## Try it

Run locally (see [Running locally](#running-locally)) or deploy to Hugging Face
Spaces in a few minutes (see [Deployment](#deployment)).

## What was wrong with the original prototype

The original notebook trained models correctly but shipped a Gradio UI with two
real bugs, plus a methodological shortcut worth calling out:

| Issue | Original | Fixed |
|---|---|---|
| Diet Type dropdown | `Balanced`, `Vegan`, `Keto`, `High Protein` — none of these except `Vegan` existed in training data (`Non-Vegetarian`, `Vegetarian`, `Vegan`) | Dropdown options now read directly from the data the model was trained on |
| Exercise Frequency dropdown | `Low`, `Moderate`, `High` — `Moderate` doesn't exist; the real category is `Medium` | Fixed to `Low`, `Medium`, `High` |
| Gender dropdown | `Male`, `Female` only | Added `Other`, which exists in the data |
| Reaction Time / Memory Test Score | Model was trained on these (they're the strongest predictors), but the deployed app never asked for them — it silently substituted constants (400ms / 65), so lifestyle inputs had almost no visible effect on the output | Two models are trained: a **lifestyle-only** model (used by default) and a **full** model for users who supply real test results (optional checkbox in the UI) |

Because of the dropdown bugs, changing Diet Type or Exercise Frequency in the
original app did essentially nothing — the app silently fell back to an
all-zeros encoding for those fields.

## Honest results

| Model | Target | R² / Accuracy |
|---|---|---|
| Lifestyle-only regressor | Cognitive Score (0–100) | R² ≈ 0.17 |
| Full regressor (+ test scores) | Cognitive Score (0–100) | R² ≈ 0.95 |
| Lifestyle-only classifier | Top-25% performer (yes/no) | Accuracy ≈ 0.64 |
| Full classifier (+ test scores) | Top-25% performer (yes/no) | Accuracy ≈ 0.94 |

**Read this honestly:** lifestyle and demographic factors alone explain a modest
share of the variance in this dataset's Cognitive Score — enough to be
directionally useful, not enough to be a diagnostic tool. Reaction time and
memory test score are by far the dominant predictors. The app is upfront about
this in its own UI (it shows the relevant R² next to every prediction) rather
than implying more precision than the data supports.

A KMeans lifestyle-persona segmentation was also tried (`src/train.py`,
`build_personas`) to see if there are natural "high performer / at-risk"
lifestyle clusters. Result: silhouette score ≈ 0.15 — the clusters barely
separate. That's reported in `models/persona_profiles.json` as an exploratory,
inconclusive finding rather than dressed up as a feature, since the data doesn't
support that story.

![Feature importance](assets/feature_importance_reg_lifestyle.png)
![Confusion matrix](assets/confusion_matrix_full.png)

## Project structure

```
cognitive-performance-ai/
├── app.py                          # Gradio app (Hugging Face Spaces entry point)
├── requirements.txt
├── src/
│   └── train.py                    # Full training pipeline, run to regenerate models/
├── models/                         # Trained models + metadata (committed, ~10MB total)
│   ├── reg_lifestyle.pkl / clf_lifestyle.pkl
│   ├── reg_full.pkl / clf_full.pkl
│   ├── kmeans_personas.pkl / scaler_personas.pkl
│   ├── feature_columns.json        # feature lists + real category options + baselines
│   ├── metrics.json                # evaluation metrics for every model
│   └── persona_profiles.json
├── data/
│   └── human_cognitive_performance.csv
├── assets/                         # EDA plots (heatmap, feature importance, etc.)
└── notebooks/
    └── original_colab_notebook.ipynb
```

## Running locally

```bash
git clone https://github.com/jeiluanderi/cognitive-performance-ai.git
cd cognitive-performance-ai
python -m venv venv && source venv/bin/activate   # optional but recommended
pip install -r requirements.txt
python app.py
```

Then open the local URL Gradio prints (usually `http://127.0.0.1:7860`).

To retrain the models from scratch (e.g. after editing hyperparameters):

```bash
python src/train.py
```

This regenerates everything in `models/` and `assets/` from `data/human_cognitive_performance.csv`.

## Deployment

### Hugging Face Spaces (recommended — this is a Gradio app)

1. Go to <https://huggingface.co/new-space>.
2. Pick a name, set **SDK = Gradio**, visibility as you like, then create the Space.
3. Add the Space as a second git remote in this repo and push:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
   git push space main
   ```
4. The Space builds automatically from `app.py` + `requirements.txt` (the YAML
   block at the top of this README is the Space's config, so no extra setup is
   needed). First build takes a couple of minutes.

Alternatively, install the CLI (`pip install huggingface_hub[cli]`) and run
`huggingface-cli upload <space-name> . --repo-type space` from the project root.

### GitHub

```bash
cd cognitive-performance-ai
git init
git add .
git commit -m "Rebuild: fix category bugs, add lifestyle vs full models, deployable Gradio app"
git branch -M main
git remote add origin https://github.com/jeiluanderi/cognitive-performance-ai.git
git push -u origin main
```

## Limitations

- The dataset appears synthetic (near-linear relationship between test scores
  and Cognitive_Score, R² ≈ 0.95 with a plain Random Forest); real-world
  cognitive performance is unlikely to be predicted this cleanly even with test
  scores included.
- Lifestyle-only predictions (the default in the app) should be read as
  directional trends, not precise scores — see the R² above.
- This is an educational/portfolio project, not a validated psychometric or
  medical tool.

## License

MIT — see `LICENSE`.
