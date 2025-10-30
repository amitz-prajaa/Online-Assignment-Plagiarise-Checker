# app.py
import streamlit as st
import pandas as pd
import numpy as np
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
import os

# ---------------- SETUP ----------------
nltk.download('punkt')
nltk.download('stopwords')
STOPWORDS = set(stopwords.words('english'))

DATA_FILE = "assignment"

st.set_page_config(page_title="Online Assignment Plagiarism Checker", layout="centered")
st.title("🧾 Online Assignment Plagiarism Checker")

# ---------------- HELPER FUNCTIONS ----------------
def preprocess(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in STOPWORDS]
    return ' '.join(tokens)

def calculate_similarity(new_text, corpus_texts):
    if not corpus_texts:
        return []
    all_texts = corpus_texts + [new_text]
    tfidf = TfidfVectorizer().fit_transform(all_texts)
    sims = cosine_similarity(tfidf[-1], tfidf[:-1]).flatten()
    return sims * 100  # percentage

# ---------------- FORM ----------------
with st.form("upload_form"):
    name = st.text_input("Full Name")
    email = st.text_input("Email")
    enrollment = st.text_input("Enrollment Number")
    uploaded_file = st.file_uploader("Upload Assignment (.txt)", type=["txt"])
    submitted = st.form_submit_button("Check and Submit")

if submitted:
    if not uploaded_file or not name or not email or not enrollment:
        st.warning("⚠️ Please fill all fields and upload a file.")
    else:
        new_text = uploaded_file.read().decode("utf-8", errors="ignore")
        pre_new = preprocess(new_text)

        # Load existing data
        if os.path.exists(DATA_FILE):
            df = pd.read_csv(DATA_FILE)
            previous_texts = [preprocess(t) for t in df["AssignmentContent"].tolist()]
        else:
            df = pd.DataFrame(columns=["Name", "Email", "Enrollment", "AssignmentContent"])
            previous_texts = []

        # If no previous data, just save
        if len(previous_texts) == 0:
            st.success("✅ First submission! No previous data to compare.")
            new_entry = pd.DataFrame([[name, email, enrollment, new_text]],
                                     columns=df.columns)
            new_entry.to_csv(DATA_FILE, mode='a', index=False, header=not os.path.exists(DATA_FILE))
        else:
            # Compare with all previous submissions
            similarities = calculate_similarity(pre_new, previous_texts)
            df["Similarity"] = similarities

            # Find max similarity
            max_idx = int(np.argmax(similarities))
            max_sim = similarities[max_idx]

            st.subheader("--- New Assignment Plagiarism Report ---")
            for i, sim in enumerate(similarities):
                st.text(f"Source: {df.iloc[i]['Name']} ({df.iloc[i]['Enrollment']})")
                st.text(f"Similarity Score: {sim:.2f}%")
                st.text(f"Prediction: {'Plagiarized' if sim > 75 else 'Original'}")
                st.text("----------------------------------------")

            # If plagiarized
            if max_sim > 75:
                matched = df.iloc[max_idx]
                st.error(f"🚫 Similarity {max_sim:.2f}% — Cannot Submit (Matches with {matched['Name']} / {matched['Enrollment']})")
            else:
                # Accept submission
                new_entry = pd.DataFrame([[name, email, enrollment, new_text]],
                                         columns=df.columns[:-1])  # exclude Similarity column
                new_entry.to_csv(DATA_FILE, mode='a', index=False, header=not os.path.exists(DATA_FILE))
                st.success(f"✅ Assignment uploaded successfully! (Max similarity: {max_sim:.2f}%)")
