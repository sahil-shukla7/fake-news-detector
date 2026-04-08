import streamlit as st
import pickle
import os
if not os.path.exists("model/model.pkl"):
    os.system("python train.py")

# ── Load model ─────────────────────────────────────
@st.cache_resource
def load_model():
    model      = pickle.load(open("model/model.pkl",      "rb"))
    vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))
    return model, vectorizer

# ── Page config ────────────────────────────────────
st.set_page_config(page_title="Fake News Detector", page_icon="🔎", layout="centered")

st.markdown("""
<style>
    .verdict-real  { background:#d4edda; border-left:6px solid #28a745;
                     padding:16px 20px; border-radius:8px; color:#155724; }
    .verdict-fake  { background:#f8d7da; border-left:6px solid #dc3545;
                     padding:16px 20px; border-radius:8px; color:#721c24; }
    .meter-label   { font-size:12px; color:#888; }
    .tip           { background:#fff3cd; border-radius:8px;
                     padding:10px 14px; font-size:13px; color:#856404; }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────
st.title("🔎 Fake News Detector")
st.markdown("Detect whether a news article is **Real or Fake** using Machine Learning.")
st.divider()

# ── Load ───────────────────────────────────────────
try:
    model, vectorizer = load_model()
except FileNotFoundError:
    st.error("⚠️ Model not found! Run `python train.py` first.")
    st.stop()

# ── Examples ───────────────────────────────────────
EXAMPLES = {
    "🇮🇳 India – Real":    "Narendra Modi is the Prime Minister of India and leads the BJP party.",
    "🌍 Global – Real":    "Elon Musk bought Twitter in 2022 and rebranded it to X.",
    "🏥 Health – Fake":    "Drinking cow urine cures cancer and COVID-19 according to scientists.",
    "🤪 Clickbait – Fake": "NASA confirms the sun will explode in 2026 wiping out all life on Earth!!",
    "💉 Conspiracy – Fake":"Bill Gates put microchips inside COVID vaccines to track every human being.",
}

with st.expander("📋 Try an example"):
    choice = st.selectbox("Pick a sample", list(EXAMPLES.keys()))
    if st.button("Load example"):
        st.session_state["input_text"] = EXAMPLES[choice]
        st.rerun()

# ── Input ──────────────────────────────────────────
if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""

news_text = st.text_area(
    "✍️ Enter News Content:",
    height=160,
    placeholder="Paste a news headline, article, or WhatsApp forward here…",
    key="input_text"
)

col1, col2 = st.columns([3, 1])
with col1:
    analyze = st.button("🔍 Analyze News", type="primary", use_container_width=True)
with col2:
    if st.button("🗑️ Clear", use_container_width=True):
        st.session_state.pop("result", None)
        st.session_state["input_text"] = ""
        st.rerun()
# ── Predict ────────────────────────────────────────
if analyze:
    if not news_text.strip():
        st.warning("⚠️ Please enter some text first!")
    else:
        vect       = vectorizer.transform([news_text.strip()])
        prediction = model.predict(vect)[0]
        proba      = model.predict_proba(vect)[0]
        confidence = max(proba)

        st.session_state["result"] = {
            "prediction": prediction,
            "confidence": confidence,
            "proba_fake": proba[0],
            "proba_real": proba[1],
        }

# ── Result ─────────────────────────────────────────
if "result" in st.session_state:
    r   = st.session_state["result"]
    pct = r["confidence"] * 100

    st.divider()

    if r["prediction"] == 1:
        st.markdown(f"""
        <div class="verdict-real">
            <h3 style="margin:0">✅ Real News</h3>
            <p style="margin:6px 0 0">Confidence: <strong>{pct:.1f}%</strong></p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="verdict-fake">
            <h3 style="margin:0">❌ Fake News</h3>
            <p style="margin:6px 0 0">Confidence: <strong>{pct:.1f}%</strong></p>
        </div>""", unsafe_allow_html=True)

    st.markdown("#### Credibility score")
    st.progress(r["proba_real"])
    col_l, col_r = st.columns(2)
    col_l.markdown('<p class="meter-label">← Likely Fake</p>', unsafe_allow_html=True)
    col_r.markdown('<p class="meter-label" style="text-align:right">Likely Real →</p>',
                   unsafe_allow_html=True)

    st.markdown("#### Score breakdown")
    c1, c2 = st.columns(2)
    c1.metric("Real probability",  f"{r['proba_real'] * 100:.1f}%")
    c2.metric("Fake probability",  f"{r['proba_fake'] * 100:.1f}%")

    if r["confidence"] < 0.65:
        st.markdown("""
        <div class="tip">
            ⚠️ <strong>Low confidence</strong> — the model is unsure.
            Try pasting a longer article for better results.
            Short sentences give the model less signal to work with.
        </div>""", unsafe_allow_html=True)

# ── Footer ─────────────────────────────────────────
st.divider()
st.caption("Built using TF-IDF + Logistic Regression · Trained on WELFake (72,000+ articles)")
