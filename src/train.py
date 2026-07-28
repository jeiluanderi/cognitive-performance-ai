"""
train.py
--------
Trains all models for the Cognitive Performance AI project:

1. Lifestyle-only Regressor   -> predicts Cognitive_Score from lifestyle/demographic
                                  inputs alone (no test data required). This is the
                                  model the public Gradio app uses by default.
2. Lifestyle-only Classifier  -> predicts High_Performer (top 25%) tier, same inputs.
3. Full Regressor             -> predicts Cognitive_Score using lifestyle inputs PLUS
                                  actual Reaction_Time / Memory_Test_Score, for users
                                  who already have those measurements. Much higher R².
4. Full Classifier            -> same idea, for the performance tier.
5. KMeans lifestyle personas   -> unsupervised segmentation on lifestyle/demographic
                                  features only (NOT on the target or test scores, to
                                  avoid leaking performance info into the segmentation).

Why "lifestyle-only" models exist:
The original notebook trained a single model on the full feature set (including
Reaction_Time and Memory_Test_Score) but then served predictions in a web app that
only asked users for lifestyle inputs, silently filling in constant placeholder
values for the two missing test-score features. Because those two features are by
far the strongest predictors of Cognitive_Score, that made the deployed app's
answers largely insensitive to the lifestyle inputs users actually changed. Here we
train dedicated lifestyle-only models so the numbers shown in the app genuinely
reflect the inputs given.

Outputs (written to ../models/):
    reg_lifestyle.pkl, clf_lifestyle.pkl, reg_full.pkl, clf_full.pkl,
    kmeans_personas.pkl, scaler_personas.pkl, feature_columns.json, metrics.json,
    persona_profiles.json

Also writes diagnostic plots to ../assets/.
"""

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "human_cognitive_performance.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
RANDOM_STATE = 42

CATEGORICAL_COLS = ["Gender", "Diet_Type", "Exercise_Frequency"]
LIFESTYLE_COLS = [
    "Age",
    "Sleep_Duration",
    "Stress_Level",
    "Daily_Screen_Time",
    "Caffeine_Intake",
]
TEST_SCORE_COLS = ["Reaction_Time", "Memory_Test_Score"]


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    assert df.isnull().sum().sum() == 0, "Unexpected missing values in dataset."
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categoricals, keeping ALL categories (no drop_first) so the
    web app can always find a matching dummy column for any valid dropdown value."""
    return pd.get_dummies(df, columns=CATEGORICAL_COLS, drop_first=False)


def save_correlation_heatmap(df: pd.DataFrame) -> None:
    plt.figure(figsize=(12, 10))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Numeric Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "correlation_heatmap.png"), dpi=120)
    plt.close()


def train_regressor(df_encoded: pd.DataFrame, feature_cols, tag: str):
    X = df_encoded[feature_cols]
    y = df_encoded["Cognitive_Score"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model = RandomForestRegressor(
        n_estimators=80, max_depth=9, min_samples_leaf=15,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
        "n_features": len(feature_cols),
    }

    # Feature importance plot
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    plt.figure(figsize=(12, 6))
    plt.title(f"Feature Importance — Regressor ({tag})")
    plt.bar(range(len(feature_cols)), importances[order], color="teal")
    plt.xticks(range(len(feature_cols)), np.array(feature_cols)[order], rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, f"feature_importance_reg_{tag}.png"), dpi=120)
    plt.close()

    joblib.dump(model, os.path.join(MODELS_DIR, f"reg_{tag}.pkl"), compress=3)
    return metrics


def train_classifier(df_encoded: pd.DataFrame, feature_cols, tag: str):
    threshold = df_encoded["Cognitive_Score"].quantile(0.75)
    y = (df_encoded["Cognitive_Score"] > threshold).astype(int)
    X = df_encoded[feature_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=80, max_depth=9, min_samples_leaf=15,
        random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced",
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Standard", "High Performer"],
                yticklabels=["Standard", "High Performer"])
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title(f"Confusion Matrix ({tag})")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, f"confusion_matrix_{tag}.png"), dpi=120)
    plt.close()

    joblib.dump(model, os.path.join(MODELS_DIR, f"clf_{tag}.pkl"), compress=3)
    return {
        "accuracy": float(report["accuracy"]),
        "precision_high_performer": float(report["1"]["precision"]),
        "recall_high_performer": float(report["1"]["recall"]),
        "f1_high_performer": float(report["1"]["f1-score"]),
        "threshold_cognitive_score": float(threshold),
        "n_features": len(feature_cols),
    }


def build_personas(df: pd.DataFrame, df_encoded: pd.DataFrame):
    """Cluster on lifestyle/demographic features ONLY (never on Cognitive_Score or
    the test-score columns) so the personas describe *behavior*, not performance.
    We then profile each persona's average Cognitive_Score purely for interpretation."""
    persona_feature_cols = LIFESTYLE_COLS + [
        c for c in df_encoded.columns
        if any(c.startswith(p + "_") for p in CATEGORICAL_COLS)
    ]
    X = df_encoded[persona_feature_cols]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow method on a sample for speed
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(X_scaled.shape[0], size=min(20000, X_scaled.shape[0]), replace=False)
    wcss = []
    k_range = range(1, 8)
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", random_state=RANDOM_STATE, n_init=5)
        km.fit(X_scaled[sample_idx])
        wcss.append(km.inertia_)

    plt.figure(figsize=(8, 4))
    plt.plot(list(k_range), wcss, marker="o", linestyle="--")
    plt.title("Elbow Method — Lifestyle Persona Segmentation")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("WCSS")
    plt.tight_layout()
    plt.savefig(os.path.join(ASSETS_DIR, "elbow_plot.png"), dpi=120)
    plt.close()

    k_final = 3
    kmeans = KMeans(n_clusters=k_final, init="k-means++", random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    sil_sample_idx = rng.choice(X_scaled.shape[0], size=min(10000, X_scaled.shape[0]), replace=False)
    silhouette = silhouette_score(X_scaled[sil_sample_idx], labels[sil_sample_idx])

    profile_df = df.copy()
    profile_df["persona"] = labels
    profiles = (
        profile_df.groupby("persona")[LIFESTYLE_COLS + ["Cognitive_Score"]]
        .mean()
        .round(2)
        .sort_values("Cognitive_Score", ascending=False)
    )
    profiles.index = [f"Segment {i+1}" for i in range(len(profiles))]
    persona_profiles = {idx: row.to_dict() for idx, row in profiles.iterrows()}

    # Honest reporting: with silhouette < ~0.15 the clusters are not meaningfully
    # separated, i.e. this dataset's lifestyle features don't contain natural
    # behavioral clusters. We keep the pipeline (useful to demonstrate/reuse on
    # data that does cluster) but flag this clearly rather than inventing a
    # "high performer vs at-risk" narrative the data doesn't support.
    note = (
        "Silhouette score is low, meaning the three segments largely overlap: "
        "this dataset's lifestyle features do not show strong natural clustering. "
        "The segmentation pipeline is functional but its output should be read as "
        "exploratory only, not as a reliable persona system."
        if silhouette < 0.15 else
        "Segments show reasonable separation (silhouette >= 0.15)."
    )

    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans_personas.pkl"), compress=3)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler_personas.pkl"))
    with open(os.path.join(MODELS_DIR, "persona_feature_columns.json"), "w") as f:
        json.dump(persona_feature_cols, f, indent=2)
    with open(os.path.join(MODELS_DIR, "persona_profiles.json"), "w") as f:
        json.dump({
            "silhouette_score": float(silhouette),
            "note": note,
            "profiles": persona_profiles,
        }, f, indent=2)

    return {"silhouette_score": float(silhouette), "note": note, "profiles": persona_profiles}


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    print("Loading data...")
    df = load_data()

    print("Saving correlation heatmap...")
    save_correlation_heatmap(df)

    print("Encoding categoricals (all categories kept, no drop_first)...")
    df_ml = df.drop(columns=["User_ID", "AI_Predicted_Score"])
    df_encoded = encode(df_ml)

    categorical_dummy_cols = [
        c for c in df_encoded.columns
        if any(c.startswith(p + "_") for p in CATEGORICAL_COLS)
    ]
    lifestyle_feature_cols = LIFESTYLE_COLS + categorical_dummy_cols
    full_feature_cols = lifestyle_feature_cols + TEST_SCORE_COLS

    metrics = {}

    print("Training lifestyle-only regressor (deployed model)...")
    metrics["reg_lifestyle"] = train_regressor(df_encoded, lifestyle_feature_cols, "lifestyle")

    print("Training full regressor (includes Reaction_Time & Memory_Test_Score)...")
    metrics["reg_full"] = train_regressor(df_encoded, full_feature_cols, "full")

    print("Training lifestyle-only classifier (deployed model)...")
    metrics["clf_lifestyle"] = train_classifier(df_encoded, lifestyle_feature_cols, "lifestyle")

    print("Training full classifier...")
    metrics["clf_full"] = train_classifier(df_encoded, full_feature_cols, "full")

    print("Building lifestyle persona segments...")
    persona_profiles = build_personas(df, df_encoded)
    metrics["personas"] = persona_profiles

    # Baseline averages the app can offer as defaults for optional test-score inputs
    baselines = {
        "Reaction_Time": float(df["Reaction_Time"].mean()),
        "Memory_Test_Score": float(df["Memory_Test_Score"].mean()),
    }

    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump({
            "lifestyle_feature_cols": lifestyle_feature_cols,
            "full_feature_cols": full_feature_cols,
            "categorical_options": {
                col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_COLS
            },
            "baselines": baselines,
        }, f, indent=2)

    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== SUMMARY ===")
    print(f"Lifestyle-only regressor  R2: {metrics['reg_lifestyle']['r2']:.3f}")
    print(f"Full regressor            R2: {metrics['reg_full']['r2']:.3f}")
    print(f"Lifestyle-only classifier acc: {metrics['clf_lifestyle']['accuracy']:.3f}")
    print(f"Full classifier           acc: {metrics['clf_full']['accuracy']:.3f}")
    print("\nAll models, metrics, and plots saved.")


if __name__ == "__main__":
    main()
