# spam-detector
# 🛡️ Spam Detector

A machine learning web app that detects spam messages and fake reviews in real time.

🔗 **Live Demo:** [Click here](https://anjali28-ks-spam-detector.streamlit.app)

---

## What it does
 Classifies any text message as **Spam** or **Not Spam**
 Shows **confidence score** with every prediction
 Trained on 5,572 real SMS messages

## Tech Stack
**Python** — core language
**Scikit-learn** — TF-IDF vectorization + Naive Bayes classifier
 **Pandas** — data cleaning and EDA
 **Streamlit** — web app UI
 **Deployed on** Streamlit Cloud

## Model Performance
| Metric | Score |
|--------|-------|
| Accuracy | 96.8% |
| Spam Precision | 100% |
| Spam Recall | 77% |

## Key Findings from EDA
- Dataset: 5,572 messages (86% ham, 14% spam)
- Spam messages average **138 characters** vs ham's **71 characters**
- Zero missing values in dataset

## How to Run Locally
