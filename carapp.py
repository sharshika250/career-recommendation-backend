import logging
import os

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

from career_info import career_info

app = Flask(__name__)
# Restrict to your actual frontend domain(s) in production.
# Add more origins to the list as needed (e.g. a custom domain later).
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS",
    "http://localhost:8080,http://localhost:5173"
).split(",")
CORS(app, origins=ALLOWED_ORIGINS)

# --- Logging (replaces print statements — visible in terminal, and easy to
# redirect to a file or log service later without touching the rest of the code) ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("career_api")

# --- Load model and supporting files ---
model = joblib.load("career_model.pkl")
encoder = joblib.load("career_encoder.pkl")
feature_names = joblib.load("feature_names.pkl")

# --- Config: the scale the MODEL was trained on vs. what the frontend sends ---
# Keeping these in one place means if you ever change your sliders in Lovable,
# you only update these 4 numbers here — nothing else needs to change.
TRAIT_COLS = ["Linguistic", "Musical", "Bodily", "Logical_Thinking",
              "Spatial_Visualization", "Interpersonal", "Intrapersonal", "Naturalist"]
P_COLS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]
ALL_COLS = TRAIT_COLS + P_COLS

FRONTEND_TRAIT_MIN, FRONTEND_TRAIT_MAX = 1, 10   # your slider's actual min/max
FRONTEND_P_MIN, FRONTEND_P_MAX = 1, 10           # your slider's actual min/max

TRAIT_TRAIN_MIN, TRAIT_TRAIN_MAX = 5, 20         # the trained model's real range for the 8 traits
# P1-P8 were POOR/AVG/BEST -> 0/1/2 in training, handled by bucketing below

# Use an env var so `debug=True` (which leaks stack traces to users) never
# accidentally ships to a real deployment.
DEBUG_MODE = os.environ.get("FLASK_DEBUG", "1") == "1"


def validate_input(data):
    """
    Returns a list of human-readable error strings. Empty list = valid.
    Unlike silent clamping, this tells the frontend developer (you) exactly
    what's wrong instead of quietly reinterpreting bad data.
    """
    if not isinstance(data, dict):
        return ["Request body must be a JSON object."]

    errors = []
    missing = [c for c in ALL_COLS if c not in data]
    if missing:
        errors.append(f"Missing fields: {missing}")

    for col in ALL_COLS:
        if col in data:
            try:
                float(data[col])
            except (TypeError, ValueError):
                errors.append(f"Field '{col}' must be a number, got {data[col]!r}")

    return errors


def normalize_input(data: dict) -> dict:
    """
    Rescales raw frontend slider values onto the scale the model was
    trained on. Values outside the expected slider range are clamped
    rather than rejected, so small UI quirks don't 500 the whole request.
    """
    out = {}

    for col in TRAIT_COLS:
        v = max(FRONTEND_TRAIT_MIN, min(FRONTEND_TRAIT_MAX, float(data[col])))
        scaled = TRAIT_TRAIN_MIN + (v - FRONTEND_TRAIT_MIN) * (TRAIT_TRAIN_MAX - TRAIT_TRAIN_MIN) / (
            FRONTEND_TRAIT_MAX - FRONTEND_TRAIT_MIN
        )
        out[col] = int(round(scaled))

    for col in P_COLS:
        v = max(FRONTEND_P_MIN, min(FRONTEND_P_MAX, float(data[col])))
        span = FRONTEND_P_MAX - FRONTEND_P_MIN
        pct = (v - FRONTEND_P_MIN) / span if span else 0
        out[col] = int(0 if pct <= 1 / 3 else (1 if pct <= 2 / 3 else 2))

    return out


@app.route("/")
def home():
    return "AI Career Recommendation API Running"


@app.route("/health")
def health():
    """Lightweight endpoint for uptime monitors / frontend 'is the API awake' checks."""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "num_careers": len(encoder.classes_),
    })


@app.route("/careers", methods=["GET"])
def list_careers():
    """
    Returns every career the model can predict, with its info card.
    Useful for a 'browse all careers' page in the frontend, separate
    from the quiz flow.
    """
    return jsonify({
        "count": len(encoder.classes_),
        "careers": [
            {"name": name, **career_info.get(name, {
                "description": "Career information coming soon.",
                "salary": "Not Available",
                "skills": [],
                "companies": [],
            })}
            for name in sorted(encoder.classes_)
        ],
    })


@app.route("/careers/<name>", methods=["GET"])
def get_career(name):
    """Single career lookup, e.g. for a 'learn more' page linked from the results screen."""
    match = next((c for c in encoder.classes_ if c.lower() == name.lower()), None)
    if not match:
        return jsonify({"error": f"Unknown career '{name}'"}), 404

    info = career_info.get(match, {
        "description": "Career information coming soon.",
        "salary": "Not Available",
        "skills": [],
        "companies": [],
    })
    return jsonify({"name": match, **info})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    log.info("Received request: %s", data)

    errors = validate_input(data)
    if errors:
        log.warning("Validation failed: %s", errors)
        return jsonify({"error": "Invalid input", "details": errors}), 400

    try:
        normalized = normalize_input(data)
        log.info("Normalized input: %s", normalized)

        input_df = pd.DataFrame([normalized])[feature_names]

        probs = model.predict_proba(input_df)[0]
        top3_idx = probs.argsort()[::-1][:3]
        top3 = [
            {"career": str(encoder.inverse_transform([int(idx)])[0]),
             "confidence": round(float(probs[int(idx)]) * 100, 1)}
            for idx in top3_idx
        ]
        log.info("Top 3: %s", top3)

        top_career = top3[0]["career"]
        info = career_info.get(top_career, {
            "description": "Career information coming soon.",
            "salary": "Not Available",
            "skills": [],
            "companies": [],
        })

        return jsonify({
            "career": top_career,
            "confidence": top3[0]["confidence"],
            "alternatives": top3[1:],
            "description": info["description"],
            "salary": info["salary"],
            "skills": info["skills"],
            "companies": info["companies"],
        })

    except Exception as e:
        log.exception("Prediction failed")
        return jsonify({"error": "Something went wrong processing your request." if not DEBUG_MODE else str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=DEBUG_MODE)
