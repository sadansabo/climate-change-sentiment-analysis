import gradio as gr
import joblib
import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords

# Download stopwords if not already downloaded
try:
    nltk.data.find('corpora/stopwords')
except nltk.downloader.DownloadError:
    nltk.download('stopwords')
except LookupError:
    nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# Define the cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)  # remove URLs
    text = re.sub(r"@\w+", "", text)     # remove mentions
    text = re.sub(r"#", "", text)        # remove hashtags symbol
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)  # remove punctuation
    text = re.sub(r"\d+", "", text)      # remove numbers
    text = " ".join([w for w in text.split() if w not in stop_words]) # remove stopwords
    return text


# Load the saved model and vectorizer
# Assuming these files were saved in the previous steps
try:
    best_lr_model = joblib.load("best_logistic_regression_model.joblib")
    tfidf_vectorizer = joblib.load("tfidf_vectorizer.joblib")
except FileNotFoundError:
    raise FileNotFoundError("Model or vectorizer file not found. Make sure 'best_logistic_regression_model.joblib' and 'tfidf_vectorizer.joblib' are in the same directory.")


# Define a function to predict sentiment
def predict_sentiment(text):
    # Clean the input text
    cleaned_text = clean_text(text)

    # Preprocess the cleaned text using the loaded vectorizer
    # The vectorizer expects an iterable (e.g., a list or pandas Series)
    text_series = pd.Series([cleaned_text])
    text_tfidf = tfidf_vectorizer.transform(text_series)

    # Predict the sentiment using the loaded model
    prediction = best_lr_model.predict(text_tfidf)

    # Map the numerical prediction to a sentiment label
    # Assuming the model was trained on filtered data (0, 1, 2)
    # based on cell d2HFgT_DfJ0G and uQ9ySCUIg1W7
    sentiment_map = {0: "Neutral", 1: "Positive", 2: "News"} # Adjusted mapping based on filtered data and common interpretations

    return sentiment_map.get(prediction[0], "Unknown Sentiment") # Use .get() for safety


# Create the Gradio interface
demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(lines=3, placeholder="Enter text to analyze sentiment..."),
    outputs="text",
    title="Climate Change Sentiment Analysis",
    description="Predict the sentiment of text related to climate change using a trained Logistic Regression model."
)

# Launch the interface
if __name__ == "__main__":
    demo.launch()
