import streamlit as st
import pickle

# Load saved model
model = pickle.load(open("models/phishing_model.pkl", "rb"))
vectorizer = pickle.load(open("models/tfidf_vectorizer.pkl", "rb"))

st.set_page_config(
    page_title="AI Phishing Email Detector",
    page_icon="📧",
    layout="centered"
)

st.title("📧 AI Phishing Email Detection")
st.write("Detect whether an email is **Phishing** or **Legitimate** using Machine Learning.")

email = st.text_area("Enter Email Content")

if st.button("Predict"):

    if email.strip() == "":
        st.warning("Please enter an email.")
    else:
        email_vector = vectorizer.transform([email])
        prediction = model.predict(email_vector)

        if prediction[0] == 1:
            st.error("🚨 Phishing Email Detected!")
        else:
            st.success("✅ Legitimate Email")