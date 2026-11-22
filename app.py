
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import matplotlib.pyplot as plt


# =========================================================
# 1. CONFIGURATION
# =========================================================

PHRASE = "the quick brown fox jumps over the lazy dog"
DISPLAY_NAMES = {
    "User1": "Pruthvi",
    "User2": "Ganavi",
    "User3": "Liza",
    "User4": "Suharshini",
}

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "authentication_models"
METADATA_FILE = MODEL_DIR / "authentication_metadata.json"
IDENTIFICATION_DIR = BASE_DIR / "results"
IDENTIFICATION_METADATA_FILE = IDENTIFICATION_DIR / "model_metadata.json"
COMPONENT_DIR = BASE_DIR / "typing_component"

keystroke_capture = components.declare_component(
    "keystroke_capture",
    path=str(COMPONENT_DIR),
)

st.set_page_config(
    page_title="KeyShield | Behavioral Authentication",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 2. PREMIUM CYBERSECURITY THEME
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #080d18;
        --panel: #101a2b;
        --border: #25344b;
        --text: #edf4ff;
        --muted: #94a8c4;
        --cyan: #42e8d5;
        --blue: #669cff;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 10% 0%, #122c45 0%, transparent 38%),
            radial-gradient(ellipse at 100% 20%, #102c32 0%, transparent 32%),
            var(--bg);
        color: var(--text);
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 13, 24, 0.8);
    }

    [data-testid="stSidebar"] {
        background: #0b1321;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] * {
        color: var(--text);
    }

    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: var(--text) !important;
        letter-spacing: -0.03em;
    }

    p, label, .stCaption {
        color: var(--muted);
    }

    .hero {
        padding: 30px 34px;
        border: 1px solid #29415a;
        border-radius: 22px;
        background: linear-gradient(
            115deg, #13263d 0%, #101a2b 58%, #102b32 100%
        );
        margin-bottom: 25px;
    }

    .eyebrow {
        color: var(--cyan);
        font-family: 'DM Mono', monospace;
        font-size: 0.76rem;
        letter-spacing: 0.15em;
        margin-bottom: 12px;
    }

    .hero-title {
        color: #f4f8ff;
        font-size: clamp(2.2rem, 4vw, 3.2rem);
        line-height: 1.1;
        font-weight: 800;
        margin: 0 0 14px 0;
    }

    .hero-copy {
        color: #a9bdd6;
        font-size: 1rem;
        max-width: 800px;
        line-height: 1.75;
    }

    .section-card {
        background: rgba(16, 26, 43, 0.92);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 22px;
        margin: 12px 0 20px 0;
    }

    .section-label {
        color: var(--cyan);
        font-family: 'DM Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .phrase-box {
        background: #080f1c;
        border: 1px solid #2a4960;
        border-left: 4px solid var(--cyan);
        border-radius: 12px;
        padding: 20px;
        color: #e9f8ff;
        font-family: 'DM Mono', monospace;
        font-size: 1rem;
        line-height: 1.8;
        overflow-wrap: anywhere;
    }

    .metric-card {
        background: linear-gradient(145deg, #142137, #0e1727);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 18px;
        min-height: 110px;
    }

    .metric-label {
        color: #9bb0ca;
        font-size: 0.8rem;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #f0f6ff;
        font-size: 1.7rem;
        font-weight: 800;
    }

    div.stButton > button {
        border-radius: 10px;
        min-height: 44px;
        font-weight: 700;
        border: 1px solid #3b6982;
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #32d9c8, #65a6ff);
        color: #04111c !important;
        -webkit-text-fill-color: #04111c;
        font-weight: 800;
        border: none;
    }

    div.stButton > button[kind="primary"] p {
        color: #04111c !important;
        -webkit-text-fill-color: #04111c;
    }

    div[data-baseweb="select"] > div {
        background: #101a2b;
        border-color: #344760;
        border-radius: 10px;
    }

    hr {
        border-color: var(--border);
    }

    footer, #MainMenu {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. MODEL AND METADATA HELPERS
# =========================================================

def find_user_config(data, user):
    """Find a user's model configuration in the metadata."""

    if isinstance(data, dict):
        if (
            "model_file" in data
            and "threshold" in data
            and user in str(data.get("model_file", ""))
        ):
            return data

        if user in data and isinstance(data[user], dict):
            candidate = data[user]

            if (
                "model_file" in candidate
                and "threshold" in candidate
            ):
                return candidate

        for value in data.values():
            result = find_user_config(value, user)

            if result is not None:
                return result

    elif isinstance(data, list):
        for value in data:
            result = find_user_config(value, user)

            if result is not None:
                return result

    return None


def resolve_model_path(model_file):
    """Resolve model paths from the metadata."""

    configured_path = Path(str(model_file))

    if configured_path.is_absolute():
        return configured_path

    candidates = [
        MODEL_DIR / configured_path,
        BASE_DIR / configured_path,
    ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


@st.cache_resource
def load_authentication_resources():
    """Load trained models without retraining them."""

    if not METADATA_FILE.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    users = metadata.get("users")
    feature_columns = metadata.get("feature_columns")

    if not isinstance(users, list) or not users:
        raise ValueError(
            "Metadata must contain a non-empty 'users' list."
        )

    if (
        not isinstance(feature_columns, list)
        or not feature_columns
    ):
        raise ValueError(
            "Metadata must contain 'feature_columns'."
        )

    models = {}
    configs = {}

    for user in users:
        config = find_user_config(metadata, user)

        if config is None:
            raise ValueError(
                f"Could not find model configuration for {user}."
            )

        model_path = resolve_model_path(config["model_file"])

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model for {user} not found: {model_path}"
            )

        models[user] = joblib.load(model_path)
        configs[user] = config

    return metadata, users, feature_columns, models, configs


@st.cache_resource
def load_identification_resources():
    """Load the saved four-class user-identification model."""
    with IDENTIFICATION_METADATA_FILE.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    model = joblib.load(IDENTIFICATION_DIR / "best_keystroke_model.joblib")
    return metadata, model


# =========================================================
# 4. FEATURE EXTRACTION
# =========================================================

def calculate_statistics(values, prefix):
    values = np.asarray(values, dtype=float)

    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": (
            float(np.std(values, ddof=1))
            if len(values) > 1 else 0.0
        ),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_range": float(
            np.max(values) - np.min(values)
        ),
    }


def extract_features(events, feature_columns):
    """
    Convert browser-captured keystroke timings into the
    same feature layout used to train the existing models.
    """

    if (
        not isinstance(events, list)
        or len(events) != len(PHRASE)
    ):
        raise ValueError(
            f"Expected {len(PHRASE)} keyboard events; received "
            f"{len(events) if isinstance(events, list) else 0}."
        )

    def normalize_key(event):
        key = str(event.get("key", ""))

        if key in (" ", "Space", "Spacebar", "Key.space"):
            return " "

        return key.lower()

    typed = "".join(normalize_key(event) for event in events)

    if typed != PHRASE:
        raise ValueError(
            "The captured characters do not match the required "
            "phrase. Please clear the input and try again."
        )

    try:
        presses = np.asarray(
            [float(event["press_ms"]) for event in events],
            dtype=float,
        )

        releases = np.asarray(
            [float(event["release_ms"]) for event in events],
            dtype=float,
        )

        dwell = releases - presses

        # Derive inter-press intervals from timestamps so old component
        # payloads and new payloads use the same definition.
        flight = np.diff(presses)

    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "A keyboard timing value is missing or invalid. Retry."
        ) from exc

    if not np.isfinite(presses).all():
        raise ValueError("Press timestamps are invalid.")

    if not np.isfinite(releases).all():
        raise ValueError("Release timestamps are invalid.")

    if np.any(releases < presses):
        raise ValueError(
            "A key was released before its recorded press."
        )

    if np.any(dwell <= 0) or not np.isfinite(dwell).all():
        raise ValueError("Dwell-time measurements are invalid.")

    if np.any(np.diff(presses) < 0):
        raise ValueError(
            "Keyboard events are not in phrase order."
        )

    if (
        len(flight) != len(PHRASE) - 1
        or not np.isfinite(flight).all()
        or np.any(flight < 0)
    ):
        raise ValueError(
            "Flight-time measurements are missing or invalid."
        )

    features = {}

    features.update(calculate_statistics(dwell, "dwell"))
    features.update(calculate_statistics(flight, "flight"))

    for position, value in enumerate(dwell, start=1):
        features[f"dwell_pos_{position:02d}"] = float(value)

    for position, value in enumerate(flight, start=2):
        features[f"flight_pos_{position:02d}"] = float(value)

    features["attempt_duration_ms"] = float(
        releases[-1] - presses[0]
    )

    features["total_dwell_ms"] = float(np.sum(dwell))
    features["total_flight_ms"] = float(np.sum(flight))

    # Keep precisely the same feature order as training.
    X = pd.DataFrame([features]).reindex(
        columns=feature_columns
    )

    if X.isna().any().any():
        missing = X.columns[X.isna().any()].tolist()

        raise ValueError(
            f"Extracted features do not match training columns: "
            f"{missing}"
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Extracted features contain invalid numerical values."
        )

    return X


def moving_average_fir(signal, taps=3):
    """Apply a causal moving-average FIR filter by discrete convolution."""
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("Signal must be a non-empty one-dimensional sequence.")
    kernel = np.ones(taps, dtype=float) / taps
    # Full convolution includes filter startup; retain input-length output.
    filtered = np.convolve(signal, kernel, mode="full")[:signal.size]
    return filtered, kernel


def render_signal_processing(events):
    """Show timing sequences as discrete-time signals and their FIR output."""
    presses = np.asarray([float(event["press_ms"]) for event in events])
    releases = np.asarray([float(event["release_ms"]) for event in events])
    dwell = releases - presses
    inter_press = np.diff(presses)

    dwell_filtered, kernel = moving_average_fir(dwell)
    flight_filtered, _ = moving_average_fir(inter_press)

    st.markdown("#### Signals and Systems: timing signals + FIR filter")
    st.caption(
        "Each sample is a key-position timing measurement: dwell[n] is key-hold "
        "duration and inter_press[n] is the interval between consecutive presses. "
        "The three-tap moving average smooths each discrete-time sequence."
    )
    st.latex(r"y[n] = x[n] * h[n],\quad h[n] = \frac{1}{3}[1,1,1]")

    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=False)
    axes[0].plot(np.arange(1, len(dwell) + 1), dwell, "o-", alpha=0.55, label="Raw dwell")
    axes[0].plot(np.arange(1, len(dwell_filtered) + 1), dwell_filtered, "-", linewidth=2, label="Filtered")
    axes[0].set(title="Dwell-time signal", ylabel="Milliseconds", xlabel="Key position n")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.2)

    axes[1].plot(np.arange(2, len(presses) + 1), inter_press, "o-", alpha=0.55, label="Raw inter-press")
    axes[1].plot(np.arange(2, len(presses) + 1), flight_filtered, "-", linewidth=2, label="Filtered")
    axes[1].set(title="Inter-press interval signal", ylabel="Milliseconds", xlabel="Key position n")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption(f"FIR convolution kernel: {np.array2string(kernel, precision=3)}. The classifier still uses the original timing features.")


# =========================================================
# 5. AUTHENTICATION
# =========================================================

def get_positive_probability(model, X):
    """
    Return the probability associated with the positive class.
    The trained binary verifier should identify genuine attempts
    using its positive class.
    """

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "This model does not support predict_proba()."
        )

    probabilities = model.predict_proba(X)[0]
    classes = list(model.classes_)

    if 1 in classes:
        positive_index = classes.index(1)
    elif True in classes:
        positive_index = classes.index(True)
    else:
        raise ValueError(
            f"Cannot identify the positive class in {classes}. "
            "Check the labels used when training the verifier."
        )

    return float(probabilities[positive_index])


def authenticate_user(user, X, models, configs):
    model = models[user]
    threshold = float(configs[user]["threshold"])

    probability = get_positive_probability(model, X)

    return {
        "user": user,
        "probability": probability,
        "threshold": threshold,
        "accepted": probability >= threshold,
    }


# =========================================================
# 6. SHARED PAGE COMPONENTS
# =========================================================

def render_section_heading(label, heading, description=None):
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-label">{label}</div>
            <h2 style="margin:0 0 8px 0;">{heading}</h2>
            <div style="color:#94a8c4;line-height:1.7;">
                {description or ""}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">
                BEHAVIORAL BIOMETRICS · CYBERSECURITY
            </div>
            <div class="hero-title">
                KeyShield<span style="color:#42e8d5">.</span>
            </div>
            <div class="hero-copy">
                Identity verification through the unique rhythm
                of human typing. Analyze keystroke timing, extract
                behavioral features, and verify a claimed identity
                using trained machine-learning models.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 7. LOAD RESOURCES AND NAVIGATION
# =========================================================

render_hero()

try:
    (
        metadata,
        users,
        feature_columns,
        models,
        configs,
    ) = load_authentication_resources()

except Exception as exc:
    st.error("KeyShield could not load its authentication resources.")
    st.code(str(exc))

    st.info(
        "Check that authentication_models contains "
        "authentication_metadata.json and all four trained models."
    )

    st.stop()


with st.sidebar:
    st.markdown("## 🔐 KeyShield")
    st.caption("BEHAVIORAL AUTHENTICATION")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Live Authentication",
            "User Identification",
            "How It Works",
            "Model Evaluation",
        ],
        key="navigation",
    )

    st.divider()

    st.markdown("### System status")
    st.success("Metadata loaded")
    st.success(f"{len(models)} user models loaded")
    st.caption("Model files are loaded, not retrained.")


# =========================================================
# 8. LIVE AUTHENTICATION PAGE
# =========================================================

if page == "Live Authentication":

    render_section_heading(
        "LIVE VERIFICATION",
        "Verify your typing identity",
        "Select your enrolled identity and type the displayed "
        "phrase using your physical keyboard.",
    )

    left, right = st.columns([1.45, 1])

    with left:
        st.markdown(
            '<div class="section-label">01 / YOUR CHALLENGE</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="phrase-box">{PHRASE}</div>',
            unsafe_allow_html=True,
        )

        st.caption(
            "Type the phrase exactly as shown. Spaces and character "
            "order are part of the verification challenge."
        )

        selected_user = st.selectbox(
            "Claimed user identity",
            users,
            format_func=lambda user: DISPLAY_NAMES.get(user, user),
            key="selected_user",
        )

        st.markdown(
            '<div class="section-label">02 / LIVE KEYSTROKE CAPTURE</div>',
            unsafe_allow_html=True,
        )

        st.write(
            "Click inside the typing area below and type the phrase."
        )

        if "capture_reset_token" not in st.session_state:
            st.session_state["capture_reset_token"] = 0

        capture_data = keystroke_capture(
            phrase=PHRASE,
            reset_token=st.session_state["capture_reset_token"],
            key=f"live_keystroke_capture_{st.session_state['capture_reset_token']}",
            default=None,
        )

        if not isinstance(capture_data, dict):
            capture_data = {}

        completed = bool(capture_data.get("completed", False))
        events = capture_data.get("keystrokes", [])

        if completed:
            st.success("Typing capture completed.")
        else:
            st.info(
                "Waiting for a completed typing attempt from the "
                "keyboard-capture component."
            )

        if st.button(
            "🔐 Authenticate identity",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.pop("last_auth_result", None)
            st.session_state.pop("last_auth_user", None)
            st.session_state.pop("last_auth_error", None)
            try:
                if not completed:
                    raise ValueError(
                        "Finish typing the entire phrase before "
                        "authenticating."
                    )

                X = extract_features(events, feature_columns)

                result = authenticate_user(
                    selected_user,
                    X,
                    models,
                    configs,
                )

                st.session_state["last_auth_result"] = result
                st.session_state["last_auth_user"] = selected_user

            except Exception as exc:
                st.session_state["last_auth_error"] = str(exc)

        if st.session_state.get("last_auth_error"):
            st.error(st.session_state["last_auth_error"])

        result = st.session_state.get("last_auth_result")
        last_user = st.session_state.get("last_auth_user")
        if result and last_user == selected_user:
            st.markdown("### Authentication result")
            if result["accepted"]:
                st.success(f"ACCESS ACCEPTED — {DISPLAY_NAMES.get(selected_user, selected_user)}")
            else:
                st.error(f"ACCESS DENIED — {DISPLAY_NAMES.get(selected_user, selected_user)}")
            metric_a, metric_b = st.columns(2)
            with metric_a:
                render_metric("Genuine probability", f"{result['probability'] * 100:.1f}%")
            with metric_b:
                render_metric("Required threshold", f"{result['threshold'] * 100:.1f}%")

        if completed:
            with st.expander("View timing signals and convolution filter", expanded=False):
                try:
                    render_signal_processing(events)
                except (KeyError, TypeError, ValueError) as exc:
                    st.info(f"Signal plot unavailable for this capture: {exc}")

        if st.button("↻ Retry / clear attempt", use_container_width=True):
            st.session_state["capture_reset_token"] += 1
            for state_key in ("last_auth_result", "last_auth_user", "last_auth_error"):
                st.session_state.pop(state_key, None)
            st.rerun()


elif page == "User Identification":
    render_section_heading(
        "FOUR-CLASS CLASSIFICATION",
        "Identify the typist",
        "Type the phrase and let the multiclass model predict which of the four enrolled users produced the timing pattern.",
    )
    try:
        identification_metadata, identification_model = load_identification_resources()
    except Exception as exc:
        st.error("Could not load the user-identification model.")
        st.caption(f"Check results/model_metadata.json and results/best_keystroke_model.joblib: {exc}")
        st.stop()

    st.markdown(f'<div class="phrase-box">{PHRASE}</div>', unsafe_allow_html=True)
    st.caption("Type the displayed phrase in the capture area. The model returns its most likely user and class probabilities.")

    if "identification_reset_token" not in st.session_state:
        st.session_state["identification_reset_token"] = 0
    identification_capture = keystroke_capture(
        phrase=PHRASE,
        reset_token=st.session_state["identification_reset_token"],
        key=f"identification_capture_{st.session_state['identification_reset_token']}",
        default=None,
    )
    if not isinstance(identification_capture, dict):
        identification_capture = {}
    identification_completed = bool(identification_capture.get("completed", False))
    identification_events = identification_capture.get("keystrokes", [])
    if identification_completed:
        st.success("Typing capture completed.")
    else:
        st.info("Waiting for the complete phrase.")

    if st.button("🔎 Identify user", type="primary", use_container_width=True, key="identify_user_button"):
        st.session_state.pop("identification_result", None)
        st.session_state.pop("identification_error", None)
        try:
            if not identification_completed:
                raise ValueError("Finish typing the phrase first.")
            X_identification = extract_features(
                identification_events,
                identification_metadata["feature_columns"],
            )
            probabilities = identification_model.predict_proba(X_identification)[0]
            classes = list(identification_model.classes_)
            ranked = sorted(zip(classes, probabilities), key=lambda pair: pair[1], reverse=True)
            st.session_state["identification_result"] = [
                {
                    "user": str(label),
                    "display_name": DISPLAY_NAMES.get(str(label), str(label)),
                    "probability": float(probability),
                }
                for label, probability in ranked
            ]
        except Exception as exc:
            st.session_state["identification_error"] = str(exc)

    if st.session_state.get("identification_error"):
        st.error(st.session_state["identification_error"])
    ranked_result = st.session_state.get("identification_result")
    if ranked_result:
        st.markdown(f"### Predicted user: {ranked_result[0]['display_name']}")
        st.progress(ranked_result[0]["probability"], text=f"Model probability: {ranked_result[0]['probability']:.1%}")
        st.dataframe(
            pd.DataFrame([{"User": row["display_name"], "Probability": f"{row['probability']:.1%}"} for row in ranked_result]),
            hide_index=True,
            use_container_width=True,
        )
    if identification_completed:
        with st.expander("View timing signals and convolution filter"):
            render_signal_processing(identification_events)
    if st.button("↻ Retry / clear attempt", use_container_width=True, key="identify_retry_button"):
        st.session_state["identification_reset_token"] += 1
        for state_key in ("identification_result", "identification_error"):
            st.session_state.pop(state_key, None)
        st.rerun()

# =========================================================
# 9. HOW IT WORKS PAGE
# =========================================================

elif page == "How It Works":

    render_section_heading(
        "SYSTEM OVERVIEW",
        "How KeyShield works",
        "A behavioral biometric authentication pipeline built "
        "around keyboard timing and supervised machine learning.",
    )

    st.markdown("### Authentication pipeline")

    stages = [
        (
            "01",
            "Capture",
            "Record key press and release timestamps while the "
            "user types the fixed challenge phrase.",
        ),
        (
            "02",
            "Validate",
            "Check the typed phrase and validate that timing values "
            "are complete and numerically valid.",
        ),
        (
            "03",
            "Extract features",
            "Calculate dwell time, flight time, statistical summaries, "
            "position-wise timings, and attempt duration.",
        ),
        (
            "04",
            "Verify",
            "Pass the ordered feature vector into the selected user's "
            "pre-trained binary classification model.",
        ),
        (
            "05",
            "Decide",
            "Compare the positive-class probability with that user's "
            "configured threshold to accept or reject the attempt.",
        ),
    ]

    for number, title, description in stages:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="section-label">STAGE {number}</div>
                <h3 style="margin:0 0 8px 0;">{title}</h3>
                <div style="color:#94a8c4;line-height:1.7;">
                    {description}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Signals and Systems: discrete signals and convolution")

    st.markdown(
        """
        Each attempt creates discrete-time sequences indexed by key
        position: dwell[n] is the duration key n is held, and
        inter_press[n] is the time between presses n-1 and n. The app
        demonstrates a three-tap moving-average FIR filter by convolving
        each sequence with h[n] = [1/3, 1/3, 1/3]. This smooths local timing
        variation. The plots show the raw and filtered signals; authentication
        continues to use the original features so this demonstration does not
        change the trained models.
        """
    )

# =========================================================
# 10. MODEL EVALUATION PAGE
# =========================================================

elif page == "Model Evaluation":

    render_section_heading(
        "MODEL PERFORMANCE",
        "Verification metrics",
        "Review the previously measured test-set performance of "
        "the four user-specific verification models.",
    )

    # These are the existing evaluation results supplied for
    # this project. They are not recalculated by this dashboard.
    evaluation = pd.DataFrame(
        [
            {
                "User": DISPLAY_NAMES["User1"],
                "Accuracy (%)": 94.34,
                "FAR (%)": 2.52,
                "FRR (%)": 15.00,
            },
            {
                "User": DISPLAY_NAMES["User2"],
                "Accuracy (%)": 93.08,
                "FAR (%)": 7.56,
                "FRR (%)": 5.00,
            },
            {
                "User": DISPLAY_NAMES["User3"],
                "Accuracy (%)": 100.00,
                "FAR (%)": 0.00,
                "FRR (%)": 0.00,
            },
            {
                "User": DISPLAY_NAMES["User4"],
                "Accuracy (%)": 100.00,
                "FAR (%)": 0.00,
                "FRR (%)": 0.00,
            },
        ]
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        render_metric("Users evaluated", "4")

    with c2:
        render_metric("Input features", str(len(feature_columns)))

    with c3:
        render_metric("Evaluation split", "80 / 20")

    st.markdown("### Previously recorded test results")

    st.dataframe(
        evaluation,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "These values are the project's recorded results. "
        "They are displayed as supplied, not recomputed from the "
        "currently loaded model files."
    )

    st.markdown("### What do these metrics mean?")

    st.markdown(
        """
        **Accuracy** measures the fraction of evaluated predictions
        that were correct.

        **False Acceptance Rate (FAR)** measures how often an
        unauthorized attempt is incorrectly accepted.

        **False Rejection Rate (FRR)** measures how often a genuine
        user's attempt is incorrectly rejected.

        Lower FAR is important for preventing impostor acceptance;
        lower FRR is important for reducing inconvenience to genuine
        users. Threshold changes can affect both.
        """
    )

    st.warning(
        "A reported 100% score on a small test set does not establish "
        "perfect security. Evaluate with more independent typing "
        "sessions and realistic impostor attempts before drawing "
        "strong conclusions."
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#7186a4;
        font-size:0.82rem;
        padding:12px 0;
    ">
        KEYSHIELD · BEHAVIORAL BIOMETRICS · SIGNALS AND SYSTEMS
        <br>
        Academic prototype — not intended as a production
        authentication system.
    </div>
    """,
    unsafe_allow_html=True,
)
