import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import clean_text

st.set_page_config(page_title="Mental Health Status Classifier", page_icon="🧠", layout="centered")

CLASS_INFO = {
    "Normal": ("🙂", "#2a9d8f"),
    "Depression": ("😔", "#457b9d"),
    "Suicidal": ("🆘", "#d62828"),
    "Anxiety": ("😰", "#f4a261"),
    "Stress": ("😣", "#e9c46a"),
    "Bipolar": ("🔄", "#8338ec"),
    "Personality disorder": ("🧩", "#6c757d"),
}

EXAMPLES = {
    "— choose an example —": "",
    "Positive day": "Had a lovely weekend hiking with my family, feeling grateful and relaxed.",
    "Worry & panic": "My heart keeps racing and I can't stop worrying that something bad will happen. I panic before every class.",
    "Low mood": "I don't enjoy anything anymore. I sleep all day and still feel empty and tired.",
    "Work pressure": "Deadlines are piling up at work, my boss keeps adding tasks and I feel completely overwhelmed.",
    "Mood swings": "Last week I felt on top of the world and barely slept, now I can't even get out of bed.",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load("models/model.pkl")
    vectorizer = joblib.load("models/vectorizer.pkl")
    with open("models/meta.json") as f:
        meta = json.load(f)
    return model, vectorizer, meta


def class_weights(model):
    if hasattr(model, "coef_"):
        return model.coef_
    if hasattr(model, "calibrated_classifiers_"):
        return np.mean([c.estimator.coef_ for c in model.calibrated_classifiers_], axis=0)
    lp = model.feature_log_prob_
    return lp - lp.mean(axis=0)


def key_words(model, vectorizer, X, class_idx, top_n=8):
    """Words in this text that pushed the prediction towards the predicted class."""
    weights = class_weights(model)[class_idx]
    row = X.tocoo()
    contrib = {int(j): v * weights[j] for j, v in zip(row.col, row.data)}
    names = vectorizer.get_feature_names_out()
    best = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)
    return [names[j] for j, c in best if c > 0][:top_n]


model, vectorizer, meta = load_artifacts()

# ---------------- Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.write("Predicts which of **7 mental-health statuses** a piece of text most resembles, "
             "using NLP (TF-IDF) and machine learning.")
    st.markdown("**Classes:** " + ", ".join(meta["classes"]))
    st.markdown("---")
    st.subheader("Model")
    st.write(f"**{meta['best_model']}**")
    m = meta["metrics"]
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", f"{m['Accuracy']:.1%}")
    c2.metric("Macro F1", f"{m['F1 (macro)']:.1%}")
    st.caption(f"Trained on {meta['train_size']:,} posts, tested on {meta['test_size']:,}.")
    st.markdown("---")
    st.warning("This is an academic project, **not a medical diagnosis**. "
               "If you are struggling, please talk to someone you trust or a professional.")

# ---------------- Main page
st.title("🧠 Mental Health Status Classifier")
st.caption("Multiclass Text Classification using NLP and Machine Learning")

choice = st.selectbox("Try an example or write your own text below:", list(EXAMPLES.keys()))
text = st.text_area("Enter text", value=EXAMPLES[choice], height=150,
                    placeholder="Describe how you have been feeling...")
st.caption("💡 Tip: 3–4 sentences give more reliable results than a single short line.")

if st.button("🔍 Analyse", type="primary", width="stretch"):
    cleaned = clean_text(text)
    if not text.strip():
        st.info("Please enter some text first.")
    elif not cleaned:
        st.info("The text has no meaningful words after cleaning. Please write a little more.")
    else:
        X = vectorizer.transform([cleaned])
        probs = model.predict_proba(X)[0]
        classes = list(model.classes_)
        idx = int(np.argmax(probs))
        label, conf = classes[idx], probs[idx]
        emoji, colour = CLASS_INFO.get(label, ("🔹", "#333333"))

        st.markdown(
            f"<div style='padding:18px;border-radius:12px;background:{colour}1A;border-left:6px solid {colour}'>"
            f"<div style='font-size:15px;opacity:0.8'>Predicted status</div>"
            f"<div style='font-size:32px;font-weight:700;color:{colour}'>{emoji} {label}</div>"
            f"<div style='font-size:15px;opacity:0.8'>Confidence: <b>{conf:.1%}</b></div></div>",
            unsafe_allow_html=True)

        if conf < 0.5:
            st.warning("⚠️ **Low confidence.** The text may be too short, unclear, or not related to mental health, "
                       "so treat this result with caution. Try describing your feelings in a few more sentences.")

        if label == "Suicidal":
            st.error("💬 **You are not alone.** If you are having thoughts of ending your life, please reach out "
                     "right now to someone you trust, a local emergency number, or a crisis helpline "
                     "(find one for your country at https://findahelpline.com).")

        st.subheader("Confidence for every class")
        prob_df = pd.DataFrame({"Status": classes, "Probability": probs}).sort_values("Probability", ascending=False)
        st.bar_chart(prob_df.set_index("Status"), horizontal=True)
        st.dataframe(prob_df.assign(Probability=prob_df["Probability"].map("{:.1%}".format)),
                     hide_index=True, width="stretch")

        words = key_words(model, vectorizer, X, idx)
        if words:
            st.subheader("Words that influenced this prediction")
            chips = " ".join(
                f"<span style='background:{colour}26;color:{colour};padding:4px 10px;border-radius:14px;"
                f"margin:3px;display:inline-block;font-weight:600'>{w}</span>" for w in words)
            st.markdown(chips, unsafe_allow_html=True)

        with st.expander("See the cleaned text the model actually read"):
            st.write(cleaned)
