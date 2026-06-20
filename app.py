import streamlit as st
import pickle
import re

model = pickle.load(open('model/model.pkl', 'rb'))

def clean(text):
    return re.sub(r'[^a-z\s]', '', text.lower())

st.set_page_config(page_title="Spam Detector", page_icon="🛡️")
st.title("🛡️ Spam Detector")
st.write("Paste any SMS or review text below to check if it's spam.")

text = st.text_area("Enter message here", height=150)

if st.button("Check"):
    if text.strip():
        pred = model.predict([clean(text)])[0]
        prob = model.predict_proba([clean(text)])[0]
        if pred == 1:
            st.error(f"🚨 SPAM detected! Confidence: {prob[1]*100:.1f}%")
        else:
            st.success(f"✅ Not Spam! Confidence: {prob[0]*100:.1f}%")
    else:
        st.warning("Please enter some text first.")