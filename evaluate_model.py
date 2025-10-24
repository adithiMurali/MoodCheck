#!/usr/bin/env python3
"""
Model Evaluation Script
Tests the accuracy of the sentiment analysis model on sample data
"""

import joblib
import os
import re
from afinn import Afinn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# Load the model and vectorizer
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
        return "neutral", afinn_score
    elif afinn_score > 1:
        return "positive", afinn_score
    else:
        return "negative", afinn_score

def predict_sentiment(text):
    """Predict sentiment using the hybrid approach"""
    if not text.strip():
        return "neutral"
    
    review_clean = clean_text(text)
    
    # Get AFINN sentiment
    afinn_sentiment, afinn_score = get_sentiment_with_afinn(text)
    
    # Get MLP prediction
    X = vectorizer.transform([review_clean])
    mlp_pred = model.predict(X)[0]
    
    # Combine results - use AFINN for neutral detection, MLP for positive/negative
    if afinn_sentiment == "neutral":
        return "neutral"
    else:
        return "positive" if mlp_pred == 1 else "negative"

# Sample test data with known labels
test_data = [
    # Positive examples
    ("I absolutely love this movie! It's fantastic and amazing!", "positive"),
    ("This is the best film I've ever seen. Highly recommended!", "positive"),
    ("Wonderful performance by all actors. Great story!", "positive"),
    ("Excellent movie with brilliant cinematography.", "positive"),
    ("Outstanding! I was completely blown away.", "positive"),
    
    # Negative examples
    ("This movie is terrible and awful. I hate it completely!", "negative"),
    ("Worst film ever made. Complete waste of time.", "negative"),
    ("Horrible acting and boring plot. Don't watch it.", "negative"),
    ("Disappointing and poorly executed. Very bad.", "negative"),
    ("Terrible movie with no redeeming qualities.", "negative"),
    
    # Neutral examples
    ("This is a neutral statement about the weather.", "neutral"),
    ("The movie was okay, nothing special.", "neutral"),
    ("It's a regular film with average quality.", "neutral"),
    ("The weather is nice today.", "neutral"),
    ("This is just a normal day.", "neutral"),
    
    # Edge cases
    ("The movie was good but not great.", "neutral"),
    ("I liked some parts but disliked others.", "neutral"),
    ("It's an average movie with mixed feelings.", "neutral"),
    ("The film was decent but forgettable.", "neutral"),
    ("Not bad, but not good either.", "neutral"),
]

def evaluate_model():
    """Evaluate the model on test data"""
    print("Sentiment Analysis Model Evaluation")
    print("=" * 50)
    
    # Separate text and labels
    texts = [item[0] for item in test_data]
    true_labels = [item[1] for item in test_data]
    
    # Get predictions
    predictions = [predict_sentiment(text) for text in texts]
    
    # Calculate accuracy
    accuracy = accuracy_score(true_labels, predictions)
    
    print(f"Overall Accuracy: {accuracy:.2%}")
    print()
    
    # Detailed classification report
    print("Classification Report:")
    print(classification_report(true_labels, predictions, target_names=['negative', 'neutral', 'positive']))
    
    # Confusion matrix
    print("Confusion Matrix:")
    cm = confusion_matrix(true_labels, predictions, labels=['negative', 'neutral', 'positive'])
    print("True\\Pred    Negative  Neutral  Positive")
    print("Negative     ", cm[0][0], "     ", cm[0][1], "     ", cm[0][2])
    print("Neutral      ", cm[1][0], "     ", cm[1][1], "     ", cm[1][2])
    print("Positive     ", cm[2][0], "     ", cm[2][1], "     ", cm[2][2])
    print()
    
    # Per-class accuracy
    print("Per-Class Analysis:")
    for label in ['negative', 'neutral', 'positive']:
        label_indices = [i for i, l in enumerate(true_labels) if l == label]
        if label_indices:
            label_predictions = [predictions[i] for i in label_indices]
            label_accuracy = sum(1 for i, pred in enumerate(label_predictions) 
                               if pred == true_labels[label_indices[i]]) / len(label_indices)
            print(f"{label.capitalize()}: {label_accuracy:.2%} ({sum(1 for p in label_predictions if p == label)}/{len(label_indices)})")
    
    print()
    print("Sample Predictions:")
    print("-" * 80)
    for i, (text, true_label) in enumerate(test_data[:10]):  # Show first 10 examples
        pred = predictions[i]
        status = "CORRECT" if pred == true_label else "WRONG"
        print(f"{status:7} True: {true_label:8} | Pred: {pred:8} | Text: {text[:50]}...")
    
    return accuracy

if __name__ == "__main__":
    accuracy = evaluate_model()
    print(f"\nFinal Model Accuracy: {accuracy:.2%}")
