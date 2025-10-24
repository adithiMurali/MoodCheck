#!/usr/bin/env python3
import joblib, sys, re, os
from afinn import Afinn

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mlp_sentiment_model.joblib")
VEC_PATH = os.path.join(os.path.dirname(__file__), "tfidf_vectorizer.joblib")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)
afinn = Afinn()

def clean_text(text):
    text = re.sub(r"<.*?>", " ", str(text))
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text

def get_sentiment_with_afinn(text):
    """Get sentiment using AFINN lexicon with neutral classification"""
    afinn_score = afinn.score(text)
    
    # Define thresholds for neutral sentiment
    if abs(afinn_score) <= 1:  # Scores close to zero are neutral
        return "neutral", afinn_score, "Neutral"
    elif afinn_score > 1:
        return "positive", afinn_score, "Positive"
    else:
        return "negative", afinn_score, "Negative"

if __name__ == '__main__':
    if len(sys.argv) > 1:
        review = " ".join(sys.argv[1:])
    else:
        review = input("Enter review text: ")
    
    if review.strip():
        review_clean = clean_text(review)
        
        # Get AFINN sentiment
        afinn_sentiment, afinn_score, afinn_result = get_sentiment_with_afinn(review)
        
        # Get MLP prediction
        X = vectorizer.transform([review_clean])
        mlp_pred = model.predict(X)[0]
        mlp_result = "Positive" if mlp_pred == 1 else "Negative"
        
        # Improved hybrid logic: Use AFINN for strong sentiments, MLP for ambiguous cases
        if afinn_sentiment == "neutral":
            print(f"Prediction: {afinn_result} (AFINN Score: {afinn_score:.2f})")
        elif abs(afinn_score) >= 2:  # Strong AFINN sentiment (positive or negative)
            # Trust AFINN for strong sentiments
            print(f"Prediction: {afinn_result} (AFINN Score: {afinn_score:.2f} - Strong {afinn_sentiment})")
        else:
            # Use MLP for moderate sentiments where AFINN is less confident
            print(f"Prediction: {mlp_result} (MLP) | AFINN Score: {afinn_score:.2f}")
    else:
        print("Please provide some text to analyze.")