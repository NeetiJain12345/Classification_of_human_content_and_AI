import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ==============================
# Title
# ==============================
st.title("🤖 AI vs Human Content Classifier")
st.write("Upload a text file or type text to predict if the content is AI-generated or Human-written.")

# ==============================
# Load trained model and vectorizer
# ==============================
try:
    model = joblib.load("trained_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    st.success("✅ Model and vectorizer loaded successfully!")
except Exception as e:
    st.error(f"Failed to load model/vectorizer: {e}")
    st.stop()

# ==============================
# Function to plot pie chart
# ==============================
def plot_prediction_pie(predictions):
    counts = pd.Series(predictions).value_counts()
    fig, ax = plt.subplots()
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90, colors=['#ff9999','#66b3ff'])
    ax.set_title("Prediction Distribution")
    st.pyplot(fig)

# ==============================
# Upload TXT file for batch predictions
# ==============================
st.subheader("📂 Upload a .txt file for prediction")
pred_file = st.file_uploader("Upload your text file", type=["txt"])

if pred_file is not None:
    try:
        text_data = pred_file.read().decode("utf-8").splitlines()
        text_data = [line.strip() for line in text_data if line.strip()]

        if text_data:
            X_input = vectorizer.transform(text_data)
            y_pred = model.predict(X_input)

            st.subheader("📊 Predictions from file")
            st.write(pd.DataFrame({"Text": text_data, "Prediction": y_pred}))

            # Pie chart
            plot_prediction_pie(y_pred)

        else:
            st.warning("The uploaded file is empty!")
    except Exception as e:
        st.error(f"Error processing prediction file: {e}")

# ==============================
# Direct user input for single prediction
# ==============================
st.subheader("Or enter text directly:")
user_input = st.text_area("Type your text here:")

if user_input:
    try:
        X_input = vectorizer.transform([user_input])
        y_pred = model.predict(X_input)

        st.subheader("📊 Prediction for input text")
        st.write(f"**Prediction:** {y_pred[0]}")

        # Pie chart for single input
        plot_prediction_pie(y_pred)

    except Exception as e:
        st.error(f"Error processing input text: {e}")
