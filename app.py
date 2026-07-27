"""
app.py — Cognitive Performance Diagnostics (Gradio app, Hugging Face Spaces entry point)

Fixes vs. the original notebook prototype:
  * Diet Type / Exercise Frequency dropdown options now match the real training
    categories (the originals were invented and never matched the model's encoding,
    so those two inputs silently had zero effect on the prediction).
  * Gender now includes "Other" to match the dataset.
  * The app uses a "lifestyle-only" model by default (trained without Reaction_Time /
    Memory_Test_Score), so the prediction genuinely responds to the inputs users
    give it. An optional section lets users enter real test results if they have
    them, switching to a much more accurate "full" model.
  * Model performance is loaded from models/metrics.json and shown in the UI so the
    app doesn't overstate its own accuracy.
"""

import json
import os

import gradio as gr
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

reg_lifestyle = joblib.load(os.path.join(MODELS_DIR, "reg_lifestyle.pkl"))
clf_lifestyle = joblib.load(os.path.join(MODELS_DIR, "clf_lifestyle.pkl"))
reg_full = joblib.load(os.path.join(MODELS_DIR, "reg_full.pkl"))
clf_full = joblib.load(os.path.join(MODELS_DIR, "clf_full.pkl"))

with open(os.path.join(MODELS_DIR, "feature_columns.json")) as f:
    COLS = json.load(f)

with open(os.path.join(MODELS_DIR, "metrics.json")) as f:
    METRICS = json.load(f)

LIFESTYLE_COLS = COLS["lifestyle_feature_cols"]
FULL_COLS = COLS["full_feature_cols"]
CAT_OPTIONS = COLS["categorical_options"]
BASELINES = COLS["baselines"]

LIFESTYLE_R2 = METRICS["reg_lifestyle"]["r2"]
FULL_R2 = METRICS["reg_full"]["r2"]
LIFESTYLE_ACC = METRICS["clf_lifestyle"]["accuracy"]
FULL_ACC = METRICS["clf_full"]["accuracy"]


def build_row(age, sleep, stress, screen_time, caffeine, gender, diet, exercise, columns):
    row = pd.DataFrame(0, index=[0], columns=columns)
    row["Age"] = age
    row["Sleep_Duration"] = sleep
    row["Stress_Level"] = stress
    row["Daily_Screen_Time"] = screen_time
    row["Caffeine_Intake"] = caffeine

    for prefix, value in (("Gender", gender), ("Diet_Type", diet), ("Exercise_Frequency", exercise)):
        col = f"{prefix}_{value}"
        if col in row.columns:
            row[col] = 1
        # If a category isn't in the model's columns, all dummies for that
        # feature stay 0, which is a safe (if slightly degraded) fallback.
    return row


def predict(age, sleep, stress, screen_time, caffeine, gender, diet, exercise,
            use_test_scores, reaction_time, memory_score):
    use_full = bool(use_test_scores)

    if use_full:
        row = build_row(age, sleep, stress, screen_time, caffeine, gender, diet, exercise, FULL_COLS)
        row["Reaction_Time"] = reaction_time
        row["Memory_Test_Score"] = memory_score
        pred_score = float(reg_full.predict(row)[0])
        pred_tier = int(clf_full.predict(row)[0])
        model_r2, model_acc, model_tag = FULL_R2, FULL_ACC, "full model (uses your test results)"
    else:
        row = build_row(age, sleep, stress, screen_time, caffeine, gender, diet, exercise, LIFESTYLE_COLS)
        pred_score = float(reg_lifestyle.predict(row)[0])
        pred_tier = int(clf_lifestyle.predict(row)[0])
        model_r2, model_acc, model_tag = LIFESTYLE_R2, LIFESTYLE_ACC, "lifestyle-only model"

    pred_score = max(0.0, min(100.0, pred_score))

    # Analytics / insight engine
    insights, recommendations = [], []

    if sleep < 6.5:
        insights.append("⚠️ <b>Sleep Deficit:</b> Your sleep duration is below the range associated with strong memory consolidation in this dataset.")
        recommendations.append("• Aim for +1–1.5 hours of sleep; this is one of the largest lifestyle factors in the model.")
    elif sleep >= 7.5:
        insights.append("✅ <b>Solid Rest:</b> Your sleep duration is in the range associated with better outcomes.")

    if stress > 6 or screen_time > 8:
        insights.append("⚠️ <b>High Load:</b> Elevated stress and/or screen time are associated with lower scores in this dataset.")
        recommendations.append("• Try a fixed screen cutoff 45 minutes before sleep and short stress-management breaks during the day.")
    else:
        insights.append("✅ <b>Balanced Load:</b> Your stress and screen-time levels are in a favorable range.")

    if caffeine > 300:
        insights.append("⚡ <b>High Caffeine Intake:</b> Intake this high is uncommon and can interfere with sleep quality.")
        recommendations.append("• Consider keeping caffeine under ~200mg/day and avoiding it after early afternoon.")
    if exercise == "Low":
        recommendations.append("• Adding light regular exercise is associated with better scores in this dataset.")
    if not recommendations:
        recommendations.append("• No specific flags — current habits look reasonable based on this model.")

    insights_html = "".join(f"<li style='margin-bottom:8px;color:#f3f4f6;'>{i}</li>" for i in insights)
    recs_html = "".join(f"<li style='margin-bottom:8px;color:#fbbf24;'>{r}</li>" for r in recommendations)

    tier_badge = "🔥 Predicted Top 25% (High Performer)" if pred_tier == 1 else "⚖️ Predicted Standard Tier"
    badge_color = "#10b981" if pred_tier == 1 else "#3b82f6"

    result_html = f"""
    <div id='diag-card' style='padding:24px;border-radius:12px;background-color:#111827;border:2px solid #374151;font-family:system-ui,sans-serif;'>
        <style>
            #diag-card b {{ color:#60a5fa !important; font-weight:700; }}
            #diag-card li {{ color:#f3f4f6 !important; }}
        </style>
        <div style='display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #374151;padding-bottom:16px;margin-bottom:20px;'>
            <h3 style='margin:0;color:#f3f4f6;font-size:20px;font-weight:700;'>📊 Cognitive Diagnostics Card</h3>
            <span style='background-color:{badge_color};color:#fff;padding:6px 12px;border-radius:20px;font-size:13px;font-weight:600;'>{tier_badge}</span>
        </div>
        <div style='margin-bottom:24px;'>
            <p style='margin:0;color:#9ca3af;font-size:14px;text-transform:uppercase;letter-spacing:.05em;'>Projected Cognitive Score</p>
            <h1 style='margin:4px 0 0 0;color:#fff;font-size:48px;font-weight:800;'>{pred_score:.1f} <span style='font-size:20px;color:#9ca3af;font-weight:400;'>/ 100</span></h1>
        </div>
        <div style='display:grid;grid-template-columns:1fr;gap:20px;'>
            <div style='background-color:#1f2937;padding:16px;border-radius:8px;border:1px solid #374151;'>
                <h4 style='margin:0 0 12px 0;color:#60a5fa;font-size:15px;'>🔍 Insights</h4>
                <ul style='margin:0;padding-left:20px;font-size:14px;line-height:1.6;'>{insights_html}</ul>
            </div>
            <div style='background-color:#1f2937;padding:16px;border-radius:8px;border:1px solid #374151;'>
                <h4 style='margin:0 0 12px 0;color:#fbbf24;font-size:15px;'>🛠️ Suggestions</h4>
                <ul style='margin:0;padding-left:0;list-style:none;font-size:14px;line-height:1.6;'>{recs_html}</ul>
            </div>
            <div style='background-color:#1f2937;padding:12px 16px;border-radius:8px;border:1px solid #374151;font-size:12px;color:#9ca3af;'>
                Prediction from the <b style='color:#9ca3af !important;'>{model_tag}</b> &middot;
                test R² = {model_r2:.2f} &middot; tier accuracy = {model_acc:.2f}.
                A lifestyle-only R² of {LIFESTYLE_R2:.2f} means demographics/habits alone explain a modest share of
                score variation in this dataset — treat the number as directional, not diagnostic.
            </div>
        </div>
    </div>
    """
    return result_html


def toggle_test_inputs(use_test_scores):
    return gr.update(visible=bool(use_test_scores))


with gr.Blocks(title="Cognitive Performance Diagnostics", theme=gr.themes.Glass()) as demo:
    gr.Markdown(
        "# 🧠 Cognitive Performance Diagnostics\n"
        "Estimate a cognitive performance score from lifestyle and demographic factors. "
        "Optionally add real reaction-time / memory-test results for a far more accurate estimate.\n\n"
        f"*Lifestyle-only model: R² = {LIFESTYLE_R2:.2f}, tier accuracy = {LIFESTYLE_ACC:.2f}. "
        f"Full model (with test scores): R² = {FULL_R2:.2f}, tier accuracy = {FULL_ACC:.2f}.*"
    )

    with gr.Row():
        with gr.Column():
            age = gr.Slider(18, 80, value=25, step=1, label="Age")
            sleep = gr.Slider(3, 12, value=7, step=0.5, label="Sleep Duration (hours)")
            stress = gr.Slider(1, 10, value=5, step=1, label="Stress Level (1–10)")
            screen_time = gr.Slider(1, 16, value=6, step=0.5, label="Daily Screen Time (hours)")
            caffeine = gr.Slider(0, 600, value=150, step=10, label="Caffeine Intake (mg)")
            gender = gr.Dropdown(CAT_OPTIONS["Gender"], value=CAT_OPTIONS["Gender"][0], label="Gender")
            diet = gr.Dropdown(CAT_OPTIONS["Diet_Type"], value=CAT_OPTIONS["Diet_Type"][0], label="Diet Type")
            exercise = gr.Dropdown(CAT_OPTIONS["Exercise_Frequency"], value=CAT_OPTIONS["Exercise_Frequency"][0], label="Exercise Frequency")

            use_test_scores = gr.Checkbox(value=False, label="I have real reaction-time / memory-test results")
            with gr.Group(visible=False) as test_score_group:
                reaction_time = gr.Slider(150, 900, value=round(BASELINES["Reaction_Time"]), label="Reaction Time (ms, lower is faster)")
                memory_score = gr.Slider(0, 100, value=round(BASELINES["Memory_Test_Score"]), label="Memory Test Score (0–100)")

            use_test_scores.change(toggle_test_inputs, inputs=use_test_scores, outputs=test_score_group)
            submit = gr.Button("Run Diagnostics", variant="primary")

        with gr.Column():
            output = gr.HTML(label="Diagnostics Output")

    submit.click(
        predict,
        inputs=[age, sleep, stress, screen_time, caffeine, gender, diet, exercise,
                use_test_scores, reaction_time, memory_score],
        outputs=output,
    )

    gr.Markdown(
        "---\n"
        "*Educational/portfolio project trained on a synthetic dataset — not a medical or diagnostic tool.*"
    )

if __name__ == "__main__":
    demo.launch()
