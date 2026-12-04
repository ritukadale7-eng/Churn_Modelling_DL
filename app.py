"""
Deep Learning Inference App
---------------------------
A Flask app that serves a pickled Keras binary classifier
(10 inputs -> Dense 8 -> Dense 10 -> Dense 1 sigmoid).

Run locally :  python app.py
Production  :  gunicorn app:app --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:8000

Files expected next to this script:
    deeplearning.pkl   (required)  your trained model
    scaler.pkl         (optional)  preprocessing object with .transform(), if you
                                   scaled your training data (StandardScaler etc.)
"""
import os

# --- Run on CPU quietly (Render has no GPU). Must be set BEFORE importing keras/tensorflow ---
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")      # no GPU -> no "cuInit" CUDA error
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")       # hide TensorFlow C++ info/warning/error spam
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import logging
import math
import pickle

import numpy as np
from flask import Flask, Response, jsonify, render_template_string, request

# --------------------------------------------------------------------------- #
# Configuration  (edit this block to match your dataset)
# --------------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "deeplearning.pkl"))
SCALER_PATH = os.environ.get("SCALER_PATH", os.path.join(BASE_DIR, "scaler.pkl"))
THRESHOLD = float(os.environ.get("THRESHOLD", "0.5"))

APP_TITLE = "Churn Predictor"
APP_SUBTITLE = "Enter a customer's details and the neural network estimates how likely they are to leave the bank."

# The model expects exactly 10 inputs, IN THIS ORDER (same order as your training columns).
# type "number" -> free numeric input;  type "select" -> dropdown whose option values are
# the numeric codes your model was trained with (e.g. LabelEncoder codes).
# !! If your encoding differs (e.g. Geography codes), change the option values below. !!
FEATURES = [
    {"id": "credit_score", "label": "Credit Score", "type": "number", "hint": "300-850",
     "min": 300, "max": 900, "step": "1", "sample": 600},
    {"id": "geography", "label": "Geography", "type": "select", "sample": 1,
     "options": [("France", 0), ("Germany", 1), ("Spain", 2)]},
    {"id": "gender", "label": "Gender", "type": "select", "sample": 0,
     "options": [("Female", 0), ("Male", 1)]},
    {"id": "age", "label": "Age", "type": "number", "hint": "years",
     "min": 18, "max": 100, "step": "1", "sample": 40},
    {"id": "tenure", "label": "Tenure", "type": "number", "hint": "years with bank",
     "min": 0, "max": 10, "step": "1", "sample": 3},
    {"id": "balance", "label": "Balance", "type": "number", "hint": "account balance",
     "min": 0, "step": "any", "sample": 60000},
    {"id": "num_products", "label": "Number of Products", "type": "number", "hint": "1-4",
     "min": 1, "max": 4, "step": "1", "sample": 2},
    {"id": "has_cr_card", "label": "Has Credit Card", "type": "select", "sample": 1,
     "options": [("Yes", 1), ("No", 0)]},
    {"id": "is_active", "label": "Is Active Member", "type": "select", "sample": 1,
     "options": [("Yes", 1), ("No", 0)]},
    {"id": "salary", "label": "Estimated Salary", "type": "number", "hint": "per year",
     "min": 0, "step": "any", "sample": 50000},
]

CLASS_NEGATIVE = "Customer Stays"      # probability below threshold (class 0)
CLASS_POSITIVE = "Likely to Churn"     # probability at/above threshold (class 1)
N_FEATURES = len(FEATURES)

# --------------------------------------------------------------------------- #
# App + model loading
# --------------------------------------------------------------------------- #
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("inference-app")

app = Flask(__name__)

model = None
scaler = None
load_error = None
np_layers = None   # [(W, b, activation_name), ...] extracted from the Keras model


def _activate(x, name):
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "tanh":
        return np.tanh(x)
    if name in ("linear", None):
        return x
    raise ValueError(f"Unsupported activation: {name}")


def extract_numpy_layers(keras_model):
    """Copy Dense weights out of the Keras model so inference runs in plain NumPy
    (no TensorFlow graph/XLA compile at request time -> far less RAM, no worker crashes)."""
    layers = []
    for layer in keras_model.layers:
        w = layer.get_weights()
        if not w:
            continue
        if len(w) != 2:
            return None  # not a plain Dense stack -> fall back to Keras
        act = getattr(layer.activation, "__name__", "linear")
        if act not in ("relu", "sigmoid", "tanh", "linear"):
            return None
        layers.append((np.asarray(w[0], np.float32), np.asarray(w[1], np.float32), act))
    return layers or None


def load_artifacts():
    """Load the model (and optional scaler) once at startup."""
    global model, scaler, load_error
    try:
        import keras  # noqa: F401  (registers Keras classes needed to unpickle)

        # NOTE: only unpickle files you created or trust - pickle can execute code.
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        log.info("Model loaded from %s", MODEL_PATH)

        global np_layers
        np_layers = extract_numpy_layers(model)
        log.info("Inference backend: %s", "NumPy (lightweight)" if np_layers else "Keras")

        if os.path.exists(SCALER_PATH):
            with open(SCALER_PATH, "rb") as f:
                scaler = pickle.load(f)
            log.info("Scaler loaded from %s", SCALER_PATH)
        else:
            log.warning("No scaler found at %s - raw inputs are used. If the model was trained on scaled data, add scaler.pkl.", SCALER_PATH)
    except Exception as exc:  # keep the app alive so /health can report the problem
        load_error = f"{type(exc).__name__}: {exc}"
        log.exception("Failed to load model")


load_artifacts()


def run_prediction(values):
    """values: list of N_FEATURES floats -> dict with probability + label."""
    x = np.array(values, dtype=np.float32).reshape(1, -1)
    if scaler is not None:
        x = np.asarray(scaler.transform(x), dtype=np.float32)
    if np_layers is not None:
        out = x
        for W, b, act in np_layers:
            out = _activate(out @ W + b, act)
        prob = float(np.asarray(out).reshape(-1)[0])
    else:  # fallback: direct call (much lighter than model.predict)
        prob = float(np.asarray(model(x, training=False)).reshape(-1)[0])
    positive = prob >= THRESHOLD
    return {
        "probability": prob,
        "label": CLASS_POSITIVE if positive else CLASS_NEGATIVE,
        "class": int(positive),
        "confidence": prob if positive else 1.0 - prob,
        "threshold": THRESHOLD,
    }


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return render_template_string(
        PAGE,
        title=APP_TITLE,
        subtitle=APP_SUBTITLE,
        features=FEATURES,
        n_features=N_FEATURES,
        threshold=THRESHOLD,
        neg=CLASS_NEGATIVE,
        pos=CLASS_POSITIVE,
        ready=model is not None,
    )


FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#4f46e5"/><stop offset="1" stop-color="#7c3aed"/></linearGradient></defs>'
    '<rect width="32" height="32" rx="8" fill="url(#g)"/>'
    '<g fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round">'
    '<circle cx="9" cy="10" r="2"/><circle cx="9" cy="22" r="2"/><circle cx="16" cy="16" r="2"/>'
    '<circle cx="23" cy="16" r="2"/><path d="M11 10l3.5 5M11 22l3.5-5M18 16h3"/></g></svg>'
)


@app.get("/favicon.ico")
def favicon():
    return Response(FAVICON_SVG, mimetype="image/svg+xml",
                    headers={"Cache-Control": "public, max-age=86400"})


@app.get("/health")
def health():
    status = 200 if model is not None else 503
    return jsonify(status="ok" if model is not None else "error",
                   model_loaded=model is not None,
                   scaler_loaded=scaler is not None,
                   error=load_error), status


@app.post("/api/predict")
def predict():
    if model is None:
        return jsonify(error="Model is not available on the server."), 503

    payload = request.get_json(silent=True) or {}
    raw = payload.get("features")

    if not isinstance(raw, list) or len(raw) != N_FEATURES:
        return jsonify(error=f"Expected a list of {N_FEATURES} numeric values."), 400

    try:
        values = [float(v) for v in raw]
    except (TypeError, ValueError):
        return jsonify(error="All inputs must be valid numbers."), 400

    if not all(math.isfinite(v) for v in values):
        return jsonify(error="Inputs must be finite numbers."), 400

    try:
        return jsonify(run_prediction(values))
    except Exception:
        log.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the server logs."), 500


# --------------------------------------------------------------------------- #
# Front-end (single-file template)
# --------------------------------------------------------------------------- #
PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="icon" href="/favicon.ico" type="image/svg+xml">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  :root{
    --bg:#f4f6fb; --surface:#ffffff; --surface-2:#f8f9fd; --border:#e4e8f1;
    --text:#0f172a; --muted:#64748b; --primary:#4f46e5; --primary-2:#7c3aed;
    --primary-soft:#eef0ff; --pos:#059669; --pos-soft:#e7f8f1; --neg:#dc2626; --neg-soft:#fdecec;
    --shadow:0 1px 2px rgba(15,23,42,.04),0 10px 30px -12px rgba(15,23,42,.12);
    --radius:16px;
  }
  :root[data-theme="dark"]{
    --bg:#0b1020; --surface:#131a2e; --surface-2:#0f1527; --border:#243050;
    --text:#e8ecf8; --muted:#8b97b5; --primary:#818cf8; --primary-2:#a78bfa;
    --primary-soft:#1b2347; --pos:#34d399; --pos-soft:#0e2b25; --neg:#f87171; --neg-soft:#321418;
    --shadow:0 1px 2px rgba(0,0,0,.3),0 14px 40px -14px rgba(0,0,0,.6);
  }
  *{box-sizing:border-box;margin:0}
  html{color-scheme:light}
  html[data-theme="dark"]{color-scheme:dark}
  body{
    font-family:'Inter',system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;
    background:var(--bg);color:var(--text);min-height:100vh;line-height:1.5;
    background-image:radial-gradient(900px 400px at 85% -10%,color-mix(in srgb,var(--primary) 14%,transparent),transparent),
                     radial-gradient(700px 360px at -10% 0%,color-mix(in srgb,var(--primary-2) 10%,transparent),transparent);
    background-repeat:no-repeat;
  }
  .nav{
    max-width:1120px;margin:0 auto;padding:22px 24px;display:flex;align-items:center;justify-content:space-between;
  }
  .brand{display:flex;align-items:center;gap:12px;font-weight:700;letter-spacing:-.01em}
  .logo{
    width:38px;height:38px;border-radius:11px;display:grid;place-items:center;color:#fff;
    background:linear-gradient(135deg,var(--primary),var(--primary-2));box-shadow:0 8px 20px -8px var(--primary);
  }
  .nav-right{display:flex;align-items:center;gap:12px}
  .status{
    display:inline-flex;align-items:center;gap:8px;font-size:13px;font-weight:500;color:var(--muted);
    padding:7px 12px;border:1px solid var(--border);border-radius:999px;background:var(--surface);
  }
  .dot{width:8px;height:8px;border-radius:50%;background:var(--pos);box-shadow:0 0 0 4px var(--pos-soft)}
  .dot.off{background:var(--neg);box-shadow:0 0 0 4px var(--neg-soft)}
  .icon-btn{
    width:38px;height:38px;border-radius:10px;border:1px solid var(--border);background:var(--surface);
    color:var(--text);cursor:pointer;display:grid;place-items:center;transition:.15s;
  }
  .icon-btn:hover{border-color:var(--primary);color:var(--primary)}
  main{max-width:1120px;margin:0 auto;padding:8px 24px 56px}
  .hero{margin:10px 0 28px;max-width:640px}
  .hero h1{font-size:clamp(28px,4vw,40px);letter-spacing:-.03em;line-height:1.15;font-weight:700}
  .hero h1 span{background:linear-gradient(90deg,var(--primary),var(--primary-2));-webkit-background-clip:text;background-clip:text;color:transparent}
  .hero p{color:var(--muted);margin-top:10px;font-size:16px}
  .grid{display:grid;grid-template-columns:1.55fr 1fr;gap:24px;align-items:start}
  .card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);box-shadow:var(--shadow)}
  .card-head{padding:22px 26px 0;display:flex;justify-content:space-between;align-items:center;gap:12px}
  .card-head h2{font-size:17px;font-weight:600;letter-spacing:-.01em}
  .card-head small{color:var(--muted);font-size:13px}
  .card-body{padding:20px 26px 26px}
  .fields{display:grid;grid-template-columns:repeat(2,1fr);gap:16px 18px}
  .field label{display:block;font-size:13px;font-weight:600;margin-bottom:6px}
  .field .hint{font-weight:400;color:var(--muted);margin-left:4px}
  .field input,.field select{
    width:100%;padding:11px 13px;font:inherit;font-size:15px;color:var(--text);background:var(--surface-2);
    border:1px solid var(--border);border-radius:10px;outline:none;transition:.15s;
  }
  .field input::placeholder{color:var(--muted);opacity:.6}
  .field input:hover,.field select:hover{border-color:color-mix(in srgb,var(--primary) 40%,var(--border))}
  .field input:focus,.field select:focus{border-color:var(--primary);background:var(--surface);box-shadow:0 0 0 4px var(--primary-soft)}
  .field select{appearance:none;cursor:pointer;padding-right:36px;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'%3E%3Cpath d='M1 1l5 5 5-5' fill='none' stroke='%2364748b' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 14px center}
  .field input.invalid{border-color:var(--neg);box-shadow:0 0 0 4px var(--neg-soft)}
  .actions{display:flex;gap:12px;margin-top:26px;flex-wrap:wrap}
  .btn{
    font:inherit;font-weight:600;font-size:15px;border-radius:11px;padding:12px 20px;cursor:pointer;border:1px solid transparent;
    transition:.15s;display:inline-flex;align-items:center;gap:8px;
  }
  .btn-primary{
    color:#fff;background:linear-gradient(135deg,var(--primary),var(--primary-2));flex:1;justify-content:center;min-width:180px;
    box-shadow:0 10px 24px -10px var(--primary);
  }
  .btn-primary:hover{transform:translateY(-1px);filter:brightness(1.05)}
  .btn-primary:disabled{opacity:.7;cursor:progress;transform:none}
  .btn-ghost{background:var(--surface);color:var(--text);border-color:var(--border)}
  .btn-ghost:hover{border-color:var(--primary);color:var(--primary)}
  .spinner{width:16px;height:16px;border:2px solid rgba(255,255,255,.4);border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite;display:none}
  .loading .spinner{display:inline-block}
  @keyframes spin{to{transform:rotate(360deg)}}
  .error{
    margin-top:16px;padding:12px 14px;border-radius:10px;background:var(--neg-soft);color:var(--neg);
    font-size:14px;font-weight:500;display:none
  }
  .error.show{display:block}

  /* Result panel */
  .result{position:sticky;top:20px}
  .empty{text-align:center;padding:34px 10px;color:var(--muted)}
  .empty .ph{
    width:64px;height:64px;border-radius:18px;margin:0 auto 14px;display:grid;place-items:center;
    background:var(--primary-soft);color:var(--primary)
  }
  .empty h3{color:var(--text);font-size:16px;margin-bottom:4px}
  .outcome{display:none;text-align:center;animation:rise .45s ease}
  .outcome.show{display:block}
  .empty.hide{display:none}
  @keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
  .ring{position:relative;width:176px;height:176px;margin:6px auto 18px}
  .ring svg{transform:rotate(-90deg);width:100%;height:100%}
  .ring .track{stroke:var(--border)}
  .ring .bar{transition:stroke-dashoffset .9s cubic-bezier(.2,.8,.2,1),stroke .3s}
  .ring .center{position:absolute;inset:0;display:grid;place-content:center}
  .ring .pct{font-size:34px;font-weight:700;letter-spacing:-.03em}
  .ring .lbl{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;font-weight:600}
  .badge{
    display:inline-flex;align-items:center;gap:8px;padding:8px 16px;border-radius:999px;font-weight:700;font-size:15px;
  }
  .badge.pos{background:var(--pos-soft);color:var(--pos)}
  .badge.neg{background:var(--neg-soft);color:var(--neg)}
  .stats{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:22px;text-align:left}
  .stat{background:var(--surface-2);border:1px solid var(--border);border-radius:12px;padding:12px 14px}
  .stat b{display:block;font-size:18px;letter-spacing:-.01em}
  .stat span{font-size:12px;color:var(--muted);font-weight:500}
  .meter{margin-top:18px;text-align:left}
  .meter .track{height:8px;border-radius:99px;background:var(--border);position:relative;overflow:visible}
  .meter .fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--primary),var(--primary-2));width:0;transition:width .9s cubic-bezier(.2,.8,.2,1)}
  .meter .tick{position:absolute;top:-4px;width:2px;height:16px;background:var(--text);opacity:.55;border-radius:2px}
  .meter .scale{display:flex;justify-content:space-between;font-size:11px;color:var(--muted);margin-top:8px}
  .note{margin-top:18px;font-size:12px;color:var(--muted);text-align:center}
  footer{max-width:1120px;margin:0 auto;padding:0 24px 36px;color:var(--muted);font-size:13px;text-align:center}

  @media (max-width:900px){.grid{grid-template-columns:1fr}.result{position:static}}
  @media (max-width:520px){.fields{grid-template-columns:1fr}.card-body,.card-head{padding-left:18px;padding-right:18px}.status span.t{display:none}}
</style>
</head>
<body>
  <header class="nav">
    <div class="brand">
      <div class="logo">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="6" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="12" r="2"/><path d="M7 6l3.5 5M7 18l3.5-5M14 12h3"/></svg>
      </div>
      <span>{{ title }}</span>
    </div>
    <div class="nav-right">
      <div class="status"><i class="dot {{ '' if ready else 'off' }}"></i><span class="t">{{ 'Model ready' if ready else 'Model unavailable' }}</span></div>
      <button class="icon-btn" id="themeBtn" aria-label="Toggle theme" title="Toggle theme">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
      </button>
    </div>
  </header>

  <main>
    <section class="hero">
      <h1>Spot customers about to leave, <span>before they do</span></h1>
      <p>{{ subtitle }}</p>
    </section>

    <div class="grid">
      <section class="card">
        <div class="card-head">
          <h2>Input features</h2>
          <small>{{ n_features }} values required</small>
        </div>
        <div class="card-body">
          <form id="form" novalidate>
            <div class="fields">
              {% for f in features %}
              <div class="field">
                <label for="{{ f.id }}">{{ f.label }}{% if f.hint %}<span class="hint">({{ f.hint }})</span>{% endif %}</label>
                {% if f.type == 'select' %}
                <select id="{{ f.id }}" name="{{ f.id }}" data-sample="{{ f.sample }}" required>
                  {% for label, val in f.options %}<option value="{{ val }}">{{ label }}</option>{% endfor %}
                </select>
                {% else %}
                <input id="{{ f.id }}" name="{{ f.id }}" type="number" step="{{ f.step or 'any' }}" inputmode="decimal"
                       {% if f.min is not none %}min="{{ f.min }}"{% endif %} {% if f.max is not none %}max="{{ f.max }}"{% endif %}
                       data-sample="{{ f.sample }}" placeholder="e.g. {{ f.sample }}" required>
                {% endif %}
              </div>
              {% endfor %}
            </div>
            <div class="error" id="error" role="alert"></div>
            <div class="actions">
              <button type="submit" class="btn btn-primary" id="submitBtn" {{ '' if ready else 'disabled' }}>
                <span class="spinner"></span><span id="btnText">Run prediction</span>
              </button>
              <button type="button" class="btn btn-ghost" id="sampleBtn">Fill sample</button>
              <button type="reset" class="btn btn-ghost" id="resetBtn">Reset</button>
            </div>
          </form>
        </div>
      </section>

      <aside class="card result">
        <div class="card-head"><h2>Prediction</h2><small>Threshold {{ '%.2f'|format(threshold) }}</small></div>
        <div class="card-body">
          <div class="empty" id="empty">
            <div class="ph">
              <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/></svg>
            </div>
            <h3>No result yet</h3>
            <p>Fill in the form and run a prediction to see the outcome here.</p>
          </div>

          <div class="outcome" id="outcome">
            <div class="ring">
              <svg viewBox="0 0 120 120">
                <circle class="track" cx="60" cy="60" r="52" fill="none" stroke-width="10"/>
                <circle class="bar" id="bar" cx="60" cy="60" r="52" fill="none" stroke-width="10" stroke-linecap="round"
                        stroke-dasharray="326.73" stroke-dashoffset="326.73"/>
              </svg>
              <div class="center"><div class="pct" id="pct">0%</div><div class="lbl">Probability</div></div>
            </div>
            <div class="badge" id="badge"></div>

            <div class="stats">
              <div class="stat"><b id="conf">-</b><span>Confidence</span></div>
              <div class="stat"><b id="cls">-</b><span>Predicted class</span></div>
            </div>

            <div class="meter">
              <div class="track"><div class="fill" id="fill"></div><div class="tick" style="left:{{ threshold*100 }}%"></div></div>
              <div class="scale"><span>{{ neg }}</span><span>Decision threshold</span><span>{{ pos }}</span></div>
            </div>
          </div>
          <p class="note">For decision support only. Always verify important outcomes.</p>
        </div>
      </aside>
    </div>
  </main>

  <footer>&copy; <span id="yr"></span> {{ title }} &middot; Powered by Keras &amp; Flask</footer>

<script>
(function(){
  const N = {{ n_features }};
  const POS = {{ pos|tojson }}, NEG = {{ neg|tojson }};
  const $ = id => document.getElementById(id);
  const form = $('form'), errBox = $('error'), btn = $('submitBtn');
  const inputs = Array.from(form.querySelectorAll('input,select'));
  const CIRC = 326.73;

  $('yr').textContent = new Date().getFullYear();

  // Theme (remembered when storage is available)
  const root = document.documentElement;
  try {
    const saved = localStorage.getItem('theme');
    if (saved) root.dataset.theme = saved;
    else if (window.matchMedia('(prefers-color-scheme: dark)').matches) root.dataset.theme = 'dark';
  } catch(e){}
  $('themeBtn').addEventListener('click', () => {
    const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next;
    try { localStorage.setItem('theme', next); } catch(e){}
  });

  function showError(msg){ errBox.textContent = msg; errBox.classList.add('show'); }
  function clearError(){ errBox.classList.remove('show'); inputs.forEach(i => i.classList.remove('invalid')); }

  $('sampleBtn').addEventListener('click', () => {
    clearError();
    inputs.forEach(i => { if (i.dataset.sample !== undefined) i.value = i.dataset.sample; });
  });
  $('resetBtn').addEventListener('click', () => {
    clearError();
    $('outcome').classList.remove('show');
    $('empty').classList.remove('hide');
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    clearError();

    const values = [];
    let bad = false;
    inputs.forEach(i => {
      const v = i.value.trim();
      if (v === '' || !isFinite(Number(v))) { i.classList.add('invalid'); bad = true; }
      values.push(Number(v));
    });
    if (bad) { showError('Please fill every highlighted field with a valid value.'); return; }

    btn.disabled = true; btn.classList.add('loading'); $('btnText').textContent = 'Analyzing...';
    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({features: values})
      });
      const raw = await res.text();
      let data = null;
      try { data = raw ? JSON.parse(raw) : null; } catch (_) {}
      if (!data) {
        throw new Error('The server sent an empty or invalid response (HTTP ' + res.status +
          '). It may be restarting or out of memory - wait a moment and try again, or check the server logs.');
      }
      if (!res.ok) throw new Error(data.error || 'Something went wrong.');
      render(data);
    } catch (err) {
      showError(err.message || 'Could not reach the server.');
    } finally {
      btn.disabled = false; btn.classList.remove('loading'); $('btnText').textContent = 'Run prediction';
    }
  });

  function render(d){
    const p = d.probability, positive = d.class === 1;
    $('empty').classList.add('hide');
    const out = $('outcome'); out.classList.remove('show'); void out.offsetWidth; out.classList.add('show');

    const bar = $('bar');
    bar.style.stroke = positive ? 'var(--pos)' : 'var(--neg)';
    bar.style.strokeDashoffset = CIRC;
    requestAnimationFrame(() => requestAnimationFrame(() => { bar.style.strokeDashoffset = CIRC * (1 - p); }));

    $('pct').textContent = (p * 100).toFixed(1) + '%';
    const badge = $('badge');
    badge.className = 'badge ' + (positive ? 'pos' : 'neg');
    badge.textContent = (positive ? '\u2713 ' : '\u2715 ') + d.label;
    $('conf').textContent = (d.confidence * 100).toFixed(1) + '%';
    $('cls').textContent = d.class + ' \u00b7 ' + d.label;
    $('fill').style.width = '0%';
    requestAnimationFrame(() => requestAnimationFrame(() => { $('fill').style.width = (p * 100) + '%'; }));
  }
})();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)
