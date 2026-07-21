"""
app.py
------
Streamlit app: paste a job description and get a REAL/FAKE verdict with a
confidence percentage and the reasons behind the decision.

Run:
    streamlit run app.py
"""

import os
import joblib
import streamlit as st

from utils import get_rule_based_flags, get_top_model_words, clean_text

MODEL_PATH = "model/model.pkl"
VECTORIZER_PATH = "model/vectorizer.pkl"

st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🕵️", layout="centered")


@st.cache_resource
def load_model():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH)):
        return None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def analyze(text: str, model, vectorizer):
    text = clean_text(text)
    vec = vectorizer.transform([text])

    proba = model.predict_proba(vec)[0]  # [P(real), P(fake)]
    p_real, p_fake = proba[0], proba[1]
    is_fake = p_fake > p_real
    confidence = max(p_real, p_fake) * 100

    red_flags, green_flags = get_rule_based_flags(text)
    fake_words, real_words = get_top_model_words(text, vectorizer, model)

    return {
        "is_fake": is_fake,
        "confidence": confidence,
        "p_real": p_real * 100,
        "p_fake": p_fake * 100,
        "red_flags": red_flags,
        "green_flags": green_flags,
        "fake_words": fake_words,
        "real_words": real_words,
    }


def render_result(result: dict):
    if result["is_fake"]:
        st.error(f"🚨 This job posting looks **FAKE** — {result['confidence']:.1f}% confidence")
    else:
        st.success(f"✅ This job posting looks **REAL** — {result['confidence']:.1f}% confidence")

    col1, col2 = st.columns(2)
    col1.metric("Probability Real", f"{result['p_real']:.1f}%")
    col2.metric("Probability Fake", f"{result['p_fake']:.1f}%")
    st.progress(result["confidence"] / 100)

    st.subheader("Why this decision?")

    if result["is_fake"]:
        reasons = result["red_flags"]
        if result["fake_words"]:
            reasons.append(
                "Language patterns matching known fake postings (key terms: "
                + ", ".join(result["fake_words"]) + ")"
            )
        if not reasons:
            reasons.append(
                "Overall tone, phrasing, and structure statistically resemble known fake postings, "
                "even though no single obvious red-flag phrase was detected."
            )
    else:
        reasons = result["green_flags"]
        if result["real_words"]:
            reasons.append(
                "Language patterns matching known legitimate postings (key terms: "
                + ", ".join(result["real_words"]) + ")"
            )
        if not reasons:
            reasons.append(
                "Overall tone, phrasing, and structure statistically resemble known legitimate postings, "
                "with no red flags detected."
            )

    for r in reasons:
        st.markdown(f"- {r}")

    # Always surface any red flags found, even for postings classified real,
    # since a single red flag can still be worth a user's attention.
    if not result["is_fake"] and result["red_flags"]:
        with st.expander("⚠️ Minor red flags detected (didn't change the overall verdict)"):
            for r in result["red_flags"]:
                st.markdown(f"- {r}")


def main():
    st.title("🕵️ Fake Job Posting Detector")
    st.write(
        "Paste a job description below. The app will tell you whether it looks "
        "**real** or **fake**, along with a confidence percentage and the reasons why."
    )

    model, vectorizer = load_model()

    if model is None:
        st.warning(
            "No trained model found. Please run the following in your terminal first:\n\n"
            "```bash\npython generate_data.py\npython train_model.py\n```"
        )
        return

    job_text = st.text_area("Job description", height=280, placeholder="Paste the full job description here...")

    analyze_clicked = st.button("Analyze Job Posting", type="primary")

    if analyze_clicked:
        if not job_text or len(job_text.strip()) < 30:
            st.warning("Please paste a longer job description (at least a few sentences) for a reliable result.")
        else:
            with st.spinner("Analyzing..."):
                result = analyze(job_text, model, vectorizer)
            render_result(result)

    st.divider()
    st.caption(
        "⚠️ This tool is trained on a synthetic demo dataset and is meant for educational/demo purposes. "
        "For production use, retrain it on a large, real labelled dataset."
    )


if __name__ == "__main__":
    main()