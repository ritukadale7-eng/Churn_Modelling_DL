"""
Neural Network Prediction Studio
--------------------------------
A Streamlit app for the trained ANN (10 inputs -> 8 -> 10 -> 1 sigmoid).

Run:
    pip install -r requirements.txt
    streamlit run app.py

Place `ANN_model.keras` (or your original `ANN` file) in the same folder.
Optionally place a fitted scaler as `scaler.pkl` (joblib) next to app.py.
"""

import io
import json
import pickletools
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# CONFIG  -  edit these to match your dataset
# ----------------------------------------------------------------------------
APP_TITLE = "Neural Network Prediction Studio"
POSITIVE_LABEL = "Positive (1)"
NEGATIVE_LABEL = "Negative (0)"

# The model expects 10 input features. Rename them here (or in the sidebar)
# to match the columns you trained on, in the SAME ORDER as training.
DEFAULT_FEATURES = [f"Feature {i}" for i in range(1, 11)]

BASE_DIR = Path(__file__).parent
MODEL_CANDIDATES = [BASE_DIR / "ANN_model.keras", BASE_DIR / "model.keras", BASE_DIR / "ANN"]
SCALER_PATH = BASE_DIR / "scaler.pkl"

# ----------------------------------------------------------------------------
# PAGE SETUP + THEME
# ----------------------------------------------------------------------------
st.set_page_config(page_title=APP_TITLE, page_icon="🧠", layout="wide")

NAVY = "#0B1426"
PANEL = "#111C33"
PANEL_2 = "#16233F"
BORDER = "#233355"
TEAL = "#2DD4BF"
INDIGO = "#6366F1"
AMBER = "#F59E0B"
ROSE = "#FB7185"
TEXT = "#E6ECF8"
MUTED = "#8DA0C4"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
    .stApp {{
        background: radial-gradient(1200px 600px at 10% -10%, #16254a 0%, {NAVY} 55%);
        color: {TEXT};
    }}
    #MainMenu, footer {{ visibility: hidden; }}
    .block-container {{ padding-top: 2rem; max-width: 1250px; }}

    /* Hero */
    .hero {{
        background: linear-gradient(120deg, {INDIGO} 0%, #4F46E5 35%, {TEAL} 130%);
        border-radius: 20px; padding: 34px 40px; margin-bottom: 26px;
        box-shadow: 0 20px 50px rgba(79,70,229,.30);
    }}
    .hero h1 {{ margin: 0; font-size: 2.1rem; font-weight: 800; color: #fff; letter-spacing: -.5px; }}
    .hero p  {{ margin: 8px 0 0; color: rgba(255,255,255,.88); font-size: 1.02rem; }}
    .badge {{
        display:inline-block; padding: 4px 12px; margin: 14px 8px 0 0; border-radius: 999px;
        background: rgba(255,255,255,.16); color:#fff; font-size:.78rem; font-weight:600;
        border: 1px solid rgba(255,255,255,.25);
    }}

    /* Cards */
    .card {{
        background: {PANEL}; border: 1px solid {BORDER}; border-radius: 16px;
        padding: 22px 24px; box-shadow: 0 8px 24px rgba(0,0,0,.25);
    }}
    .card h3 {{ margin: 0 0 4px; font-size: 1.05rem; color: {TEXT}; }}
    .sub {{ color: {MUTED}; font-size: .88rem; margin-bottom: 8px; }}

    /* Metric tiles */
    .tile {{
        background: {PANEL_2}; border: 1px solid {BORDER}; border-radius: 14px;
        padding: 16px 18px; text-align: left;
    }}
    .tile .k {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }}
    .tile .v {{ color: {TEXT}; font-size: 1.55rem; font-weight: 700; margin-top: 2px; }}

    /* Verdict pill */
    .verdict {{
        display:inline-block; padding: 10px 22px; border-radius: 12px; font-weight: 700;
        font-size: 1.1rem; margin-top: 6px;
    }}
    .v-pos {{ background: rgba(45,212,191,.14); color: {TEAL}; border: 1px solid {TEAL}; }}
    .v-neg {{ background: rgba(251,113,133,.14); color: {ROSE}; border: 1px solid {ROSE}; }}

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {{ gap: 8px; border-bottom: 1px solid {BORDER}; }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent; border-radius: 10px 10px 0 0; padding: 10px 20px;
        color: {MUTED}; font-weight: 600;
    }}
    .stTabs [aria-selected="true"] {{ color: {TEAL} !important; background: {PANEL}; }}

    /* Inputs & buttons */
    .stNumberInput input, .stTextArea textarea, .stTextInput input {{
        background: {PANEL_2} !important; color: {TEXT} !important;
        border: 1px solid {BORDER} !important; border-radius: 10px !important;
    }}
    .stButton > button, .stDownloadButton > button {{
        background: linear-gradient(90deg, {INDIGO}, {TEAL}); color: #fff; border: 0;
        border-radius: 12px; padding: .65rem 1.6rem; font-weight: 700;
        transition: transform .15s ease, box-shadow .15s ease;
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{
        transform: translateY(-1px); box-shadow: 0 10px 24px rgba(99,102,241,.45); color:#fff;
    }}
    section[data-testid="stSidebar"] {{
        background: {PANEL}; border-right: 1px solid {BORDER};
    }}
    label, .stMarkdown p {{ color: {TEXT}; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# MODEL LOADING
# ----------------------------------------------------------------------------
def _extract_keras_bytes_from_pickle(raw: bytes) -> bytes:
    """
    Your `ANN` file is a pickled Keras model. Instead of unpickling it (which can
    execute arbitrary code), we read the pickle opcodes and pull out the embedded
    .keras archive bytes, then load that with Keras directly.
    """
    blobs = [
        bytes(arg)
        for _, arg, _ in pickletools.genops(raw)
        if isinstance(arg, (bytes, bytearray)) and len(arg) > 1000
    ]
    if not blobs:
        raise ValueError("No embedded Keras archive found in this file.")
    return blobs[-1]


@st.cache_resource(show_spinner="Loading neural network...")
def load_model(path_str: str):
    import keras

    raw = Path(path_str).read_bytes()
    if raw[:4] != b"PK\x03\x04":  # not a zip -> assume pickled model
        raw = _extract_keras_bytes_from_pickle(raw)

    tmp = Path(path_str).with_suffix(".extracted.keras")
    tmp.write_bytes(raw)
    try:
        model = keras.saving.load_model(str(tmp), compile=False)
    finally:
        tmp.unlink(missing_ok=True)
    return model


@st.cache_resource(show_spinner=False)
def load_scaler(path_str: str):
    import joblib

    return joblib.load(path_str)


def find_model_path():
    for p in MODEL_CANDIDATES:
        if p.exists():
            return p
    return None


# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------
def predict_proba(model, scaler, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype="float32")
    if scaler is not None:
        X = scaler.transform(X).astype("float32")
    return model.predict(X, verbose=0).reshape(-1)


def gauge(prob: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 46, "color": TEXT}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": MUTED, "tickfont": {"color": MUTED}},
                "bar": {"color": TEAL if prob >= threshold else ROSE, "thickness": 0.28},
                "bgcolor": PANEL_2,
                "borderwidth": 0,
                "steps": [
                    {"range": [0, threshold * 100], "color": "rgba(251,113,133,.14)"},
                    {"range": [threshold * 100, 100], "color": "rgba(45,212,191,.14)"},
                ],
                "threshold": {"line": {"color": AMBER, "width": 4}, "thickness": 0.85, "value": threshold * 100},
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=0), paper_bgcolor="rgba(0,0,0,0)", font={"color": TEXT})
    return fig


def tile(label: str, value: str) -> str:
    return f'<div class="tile"><div class="k">{label}</div><div class="v">{value}</div></div>'


# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
        <h1>🧠 {APP_TITLE}</h1>
        <p>Run real-time and batch predictions with your trained Artificial Neural Network.</p>
        <span class="badge">Binary Classification</span>
        <span class="badge">10 Input Features</span>
        <span class="badge">Keras · TensorFlow</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    threshold = st.slider(
        "Decision threshold", 0.05, 0.95, 0.50, 0.05,
        help="Probabilities at or above this value are classified as Positive (1).",
    )

    st.markdown("---")
    st.markdown("### 🏷️ Feature names")
    st.caption("One per line, in training order. Must be exactly 10.")
    names_text = st.text_area("Feature names", "\n".join(DEFAULT_FEATURES), height=240, label_visibility="collapsed")
    FEATURES = [n.strip() for n in names_text.splitlines() if n.strip()]

    st.markdown("---")
    st.markdown("### 📏 Scaler (optional)")
    st.caption("If you scaled data during training, upload the fitted scaler so inputs are transformed the same way.")
    scaler_file = st.file_uploader("scaler.pkl / .joblib", type=["pkl", "joblib"], label_visibility="collapsed")
    st.caption("Only upload files you trust.")

# ----------------------------------------------------------------------------
# LOAD MODEL / SCALER
# ----------------------------------------------------------------------------
model_path = find_model_path()
if model_path is None:
    st.error("Model file not found. Put `ANN_model.keras` (or your `ANN` file) next to `app.py`.")
    st.stop()

try:
    model = load_model(str(model_path))
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the model: {exc}")
    st.stop()

N_FEATURES = int(model.input_shape[-1])
if len(FEATURES) != N_FEATURES:
    st.warning(f"The model expects {N_FEATURES} features but {len(FEATURES)} names were given. Using generic names.")
    FEATURES = [f"Feature {i}" for i in range(1, N_FEATURES + 1)]

scaler = None
try:
    if scaler_file is not None:
        import joblib
        scaler = joblib.load(scaler_file)
    elif SCALER_PATH.exists():
        scaler = load_scaler(str(SCALER_PATH))
except Exception as exc:  # noqa: BLE001
    st.warning(f"Scaler could not be loaded, continuing without it: {exc}")

# ----------------------------------------------------------------------------
# TABS
# ----------------------------------------------------------------------------
tab_single, tab_batch, tab_model = st.tabs(["🎯  Single Prediction", "📂  Batch Prediction", "🔍  Model Insights"])

# ---- Single prediction ------------------------------------------------------
with tab_single:
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.markdown('<div class="card"><h3>Input values</h3><div class="sub">Enter the feature values for one record.</div></div>', unsafe_allow_html=True)
        values = []
        cols = st.columns(2)
        for i, name in enumerate(FEATURES):
            with cols[i % 2]:
                values.append(st.number_input(name, value=0.0, step=0.1, format="%.4f", key=f"f_{i}"))
        run = st.button("⚡ Predict", use_container_width=True)

    with right:
        st.markdown('<div class="card"><h3>Prediction</h3><div class="sub">Probability of the positive class.</div></div>', unsafe_allow_html=True)
        if run:
            prob = float(predict_proba(model, scaler, np.array([values]))[0])
            positive = prob >= threshold
            st.plotly_chart(gauge(prob, threshold), use_container_width=True)
            css = "v-pos" if positive else "v-neg"
            label = POSITIVE_LABEL if positive else NEGATIVE_LABEL
            st.markdown(f'<div class="verdict {css}">{label}</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.markdown(tile("Probability", f"{prob:.2%}"), unsafe_allow_html=True)
            c2.markdown(tile("Threshold", f"{threshold:.0%}"), unsafe_allow_html=True)
        else:
            st.info("Fill in the values and press **Predict**.")

# ---- Batch prediction -------------------------------------------------------
with tab_batch:
    st.markdown(
        '<div class="card"><h3>Upload a CSV</h3>'
        f'<div class="sub">Needs {N_FEATURES} numeric feature columns. Columns are matched by the names in the sidebar; '
        f'if names do not match but the file has exactly {N_FEATURES} columns, they are used in order.</div></div>',
        unsafe_allow_html=True,
    )
    csv_file = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")

    if csv_file is not None:
        df = pd.read_csv(csv_file)
        if all(f in df.columns for f in FEATURES):
            X_df = df[FEATURES]
        elif df.shape[1] == N_FEATURES:
            X_df = df.copy()
        else:
            st.error(f"Could not find the {N_FEATURES} feature columns. Found: {list(df.columns)}")
            st.stop()

        try:
            X_num = X_df.apply(pd.to_numeric, errors="raise").to_numpy(dtype="float32")
        except Exception:
            st.error("All feature columns must be numeric. Encode categorical columns the same way you did for training.")
            st.stop()

        probs = predict_proba(model, scaler, X_num)
        out = df.copy()
        out["probability"] = probs.round(4)
        out["prediction"] = (probs >= threshold).astype(int)

        n_pos = int(out["prediction"].sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(tile("Rows", f"{len(out):,}"), unsafe_allow_html=True)
        m2.markdown(tile("Positive (1)", f"{n_pos:,}"), unsafe_allow_html=True)
        m3.markdown(tile("Negative (0)", f"{len(out) - n_pos:,}"), unsafe_allow_html=True)
        m4.markdown(tile("Avg. probability", f"{probs.mean():.1%}"), unsafe_allow_html=True)

        st.write("")
        hist = go.Figure(go.Histogram(x=probs, nbinsx=25, marker_color=INDIGO, opacity=0.9))
        hist.add_vline(x=threshold, line_color=AMBER, line_dash="dash", annotation_text="threshold")
        hist.update_layout(
            title="Distribution of predicted probabilities", height=320,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PANEL, font={"color": TEXT},
            xaxis=dict(gridcolor=BORDER, title="Probability"), yaxis=dict(gridcolor=BORDER, title="Count"),
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(hist, use_container_width=True)

        st.dataframe(out, use_container_width=True, height=320)
        st.download_button("⬇️ Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")

# ---- Model insights ---------------------------------------------------------
with tab_model:
    total_params = model.count_params()
    layers = [l for l in model.layers]

    a, b, c, d = st.columns(4)
    a.markdown(tile("Input features", str(N_FEATURES)), unsafe_allow_html=True)
    b.markdown(tile("Layers", str(len(layers))), unsafe_allow_html=True)
    c.markdown(tile("Parameters", f"{total_params:,}"), unsafe_allow_html=True)
    d.markdown(tile("Output", "1 · sigmoid"), unsafe_allow_html=True)

    st.write("")
    col_a, col_b = st.columns([1.1, 1], gap="large")

    with col_a:
        st.markdown('<div class="card"><h3>Architecture</h3><div class="sub">Layer-by-layer summary.</div></div>', unsafe_allow_html=True)
        rows = []
        for l in layers:
            cfg = l.get_config()
            rows.append(
                {
                    "Layer": l.name,
                    "Type": l.__class__.__name__,
                    "Units": cfg.get("units", "-"),
                    "Activation": cfg.get("activation", "-"),
                    "Params": l.count_params(),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with col_b:
        st.markdown('<div class="card"><h3>Network diagram</h3><div class="sub">Neurons per layer.</div></div>', unsafe_allow_html=True)
        sizes = [N_FEATURES] + [int(l.get_config().get("units")) for l in layers if "units" in l.get_config()]
        names = ["Input"] + [f"Hidden {i}" for i in range(1, len(sizes) - 1)] + ["Output"]
        fig = go.Figure()
        palette = [TEAL, INDIGO, "#8B5CF6", AMBER]
        for li, (n, nm) in enumerate(zip(sizes, names)):
            ys = np.linspace(-(n - 1) / 2, (n - 1) / 2, n)
            fig.add_trace(go.Scatter(
                x=[li] * n, y=ys, mode="markers",
                marker=dict(size=16, color=palette[li % len(palette)], line=dict(color=NAVY, width=2)),
                name=f"{nm} ({n})", hoverinfo="name",
            ))
        fig.update_layout(
            height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(visible=False), yaxis=dict(visible=False),
            legend=dict(font=dict(color=TEXT), orientation="h", y=-0.05),
            margin=dict(l=10, r=10, t=10, b=10), font={"color": TEXT},
        )
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Raw model configuration"):
        try:
            st.code(json.dumps(json.loads(model.to_json()), indent=2)[:6000], language="json")
        except Exception:  # noqa: BLE001
            model.summary(print_fn=lambda s: st.text(s))

st.markdown(
    f"<div style='text-align:center;color:{MUTED};font-size:.82rem;margin-top:30px'>"
    "Built with Streamlit · Keras · Plotly</div>",
    unsafe_allow_html=True,
)
