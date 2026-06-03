import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer


st.set_page_config(page_title="SMS Spam Classifier", page_icon="🚨", layout="centered")

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
ps = PorterStemmer()


# text preprocessing function from jupyter notebook
def transform_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = nltk.word_tokenize(text)

    stop_words = set(stopwords.words("english"))
    text = [ps.stem(i) for i in text if i not in stop_words]
    return " ".join(text)


tfidf = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

# --- UI CUSTOMIZATION (CSS) ---
st.markdown("""
    <style>

    .stApp {
        background-color: #0E1117 !important;
        color: #FFFFFF !important;
    }


    .main-title {
        font-size: 42px;
        font-weight: 800;
        color: #F3F4F6;
        text-align: center;
        margin-bottom: 5px;
        letter-spacing: 0.5px;
    }

    .sub-title {
        font-size: 16px;
        color: #9CA3AF;
        text-align: center;
        margin-bottom: 35px;
    }

    div[data-baseweb="textarea"] {
        background-color: #1F2937 !important;
        border: 1px solid #374151 !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="textarea"] textarea {
        color: black !important;
        font-size: 16px !important;
    }

    .stButton>button {
        background: linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%) !important;
        color: white !important;
        border: none !important;
        padding: 12px 24px !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #2563EB 0%, #1E40AF 100%) !important;
        box-shadow: 0 6px 16px rgba(59, 130, 246, 0.5) !important;
        transform: translateY(-1px);
    }

    .custom-footer {
        text-align: center;
        color: #6B7280;
        font-size: 14px;
        font-weight: 500;
        margin-top: 50px;
        letter-spacing: 0.5px;
    }
    </style>
""", unsafe_allow_html=True)

# --- UI Layout ---
st.markdown('<div class="main-title">Email/SMS Spam Classifier 🚨</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Enter your message below to check if it\'s safe or spam.</div>',
            unsafe_allow_html=True)
st.markdown("<hr style='border-color: #27272A;'>", unsafe_allow_html=True)

#text area input
input_sms = st.text_area("Enter your sms/email: ", placeholder="Type or paste your message here...", height=150)

st.write("")


col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    predict_button = st.button("Predict", use_container_width=True)

if predict_button:
    if input_sms.strip() == "":
        st.warning("⚠️ Please enter some text first!")
    else:
        # 1.preprocesss
        transformed_sms = transform_text(input_sms)
        # 2.vectorize
        vector_input = tfidf.transform([transformed_sms])
        # 3.predict
        result = model.predict(vector_input)[0]

        st.markdown("<hr style='border-color: #27272A;'>", unsafe_allow_html=True)
        # 4.display
        if result == 1:
            st.error("### 🚨 Spam Detected!")
        else:
            st.success("### ✅ Not Spam (Safe)")


st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("<hr style='border-color: #27272A;'>", unsafe_allow_html=True)
st.markdown('<div class="custom-footer">© All Rights Reserved by Abu Bakkar Siddique</div>', unsafe_allow_html=True)
