import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


st.set_page_config(
    page_title="Spam Mail Detector",
    page_icon="📩",
    layout="centered"
)


st.markdown("""
<style>
header[data-testid="stHeader"] {
    background: transparent !important;
    visibility: hidden !important;
    height: 0px !important;
}
div[data-testid="stToolbar"] {
    visibility: hidden !important;
    height: 0px !important;
}
</style>
""", unsafe_allow_html=True)


if "email_text" not in st.session_state:
    st.session_state.email_text = ""


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


MODEL_PATH = "spam_model.joblib"
TFIDF_PATH = "tfidf_vectorizer.joblib"
DATA_PATH = "spam_ham_dataset.csv"
REPORT_PATH = "classification_report.txt"

def load_model():
    
    if os.path.exists(MODEL_PATH) and os.path.exists(TFIDF_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(TFIDF_PATH)

        report = None
        if os.path.exists(REPORT_PATH):
            with open(REPORT_PATH, "r") as f:
                report = f.read()

        return model, vectorizer, {"accuracy": None, "report": report}

    
    df = pd.read_csv(DATA_PATH)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df = df[["label", "text"]].dropna()
    df["text"] = df["text"].apply(clean_text)
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label_num"], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    
    with open(REPORT_PATH, "w") as f:
        f.write(report)

    
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, TFIDF_PATH)

    return model, vectorizer, {"accuracy": acc, "report": report}

    
def predict_spam(text, model, vectorizer):
    text = clean_text(text)
    if text == "":
        return None, None
    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0][1]
    label = "Spam" if prob > 0.5 else "Not Spam"
    return label, prob

st.markdown("""
<style>

/* REMOVE HEADER + TOP SPACE */
header, [data-testid="stHeader"] {
    display: none !important;
    visibility: hidden !important;
    height: 0 !important;
}
section[data-testid="stAppViewContainer"],
div.block-container {
    padding-top: 0 !important;
    margin-top: 0 !important;
}

/* BACKGROUND GRADIENT */
html, body, .stApp {
    background: linear-gradient(135deg, #ff9acb 0%, #ffb98a 50%, #ffd8a8 100%) !important;
    background-attachment: fixed !important;
    height: 100% !important;
    overflow-x: hidden !important;
    position: relative !important;
}

/* SPARKLES */
.stApp:before {
    content: "";
    position: fixed;
    inset: 0;
    z-index: 0 !important;
    pointer-events: none;

    background-image:
        radial-gradient(circle, rgba(255,255,255,0.35) 3px, transparent 4px),
        radial-gradient(circle, rgba(255,180,210,0.35) 3px, transparent 5px),
        radial-gradient(circle, rgba(255,200,120,0.35) 3px, transparent 5px);

    background-size: 160px 160px, 210px 210px, 180px 180px;
    opacity: 0.4;
}

/* ALL CONTENT ABOVE SPARKLES */
.stApp * {
    z-index: 5 !important;
    position: relative !important;
    color: #222 !important;
}

/* TEXTAREA */
textarea {
    background: rgba(255,255,255,0.9) !important;
    border: 2px solid #ff4fa3 !important;
    border-radius: 16px !important;
    color: #222 !important;
}

/* BUTTONS */
.stButton > button {
    background: #d9d9d9 !important;
    color: #222 !important;
    border-radius: 40px !important;
    padding: 14px 30px !important;
}


/* DROPDOWN FIX (TEXT + CURSOR BLACK) */
div[data-baseweb="select"] input {
    color: #000 !important;
    caret-color: #000 !important;
}

div[data-baseweb="select"] * {
    color: #000 !important;
}
            
/* FIX TEXTAREA CURSOR COLOR */
textarea, textarea * {
    caret-color: #222 !important;
}


</style>

""", unsafe_allow_html=True)


st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.markdown("<h1>Spam Mail Detector</h1>", unsafe_allow_html=True)
st.write("<p style='color:#e9d5ff;'>AI-powered Spam Detection.</p>", unsafe_allow_html=True)

model, vectorizer, metrics = load_model()

if metrics and metrics.get("report"):
    with st.expander("View Full Classification Report"):
        st.text(metrics["report"])


def fill_spam():
    st.session_state.email_text = "🎉 CONGRATULATIONS! You've WON $1,000,000! Click here to claim NOW!"

def fill_ham():
    st.session_state.email_text = "Hi team, please find the meeting notes attached."

st.text_area("📥 Paste your email here:", key="email_text", height=200)


col1, col2, col3 = st.columns(3)

with col1:
    check_clicked = st.button("Check for Spam")

with col2:
    st.button("Spam Sample", on_click=fill_spam)

with col3:
    st.button("Non-Spam Sample", on_click=fill_ham)


if check_clicked:
    if st.session_state.email_text.strip() == "":
        st.warning("Please paste an email first!")
    else:
        label, prob = predict_spam(st.session_state.email_text, model, vectorizer)
        st.markdown(
            f'<div class="result-spam"> {label} <br> Probability: {prob:.2f}</div>'
            if label == "Spam"
            else f'<div class="result-ham"> {label} <br> Probability: {prob:.2f}</div>',
            unsafe_allow_html=True
        )

st.markdown("</div>", unsafe_allow_html=True)
