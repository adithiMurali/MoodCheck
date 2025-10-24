from flask import Flask, request, render_template_string
import joblib, os, re
from afinn import Afinn

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "mlp_sentiment_model.joblib")
VEC_PATH = os.path.join(os.path.dirname(__file__), "tfidf_vectorizer.joblib")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)
afinn = Afinn()

HTML = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Advanced Sentiment Analysis</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
        }
        
        .container {
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            padding: 40px;
            max-width: 800px;
            width: 100%;
            text-align: center;
        }
        
        .header {
            margin-bottom: 30px;
        }
        
        .header h1 {
            color: #333;
            font-size: 2.5em;
            margin-bottom: 10px;
            font-weight: 300;
        }
        
        .header p {
            color: #666;
            font-size: 1.1em;
        }
        
        .form-group {
            margin-bottom: 30px;
        }
        
        .form-group label {
            display: block;
            margin-bottom: 10px;
            color: #333;
            font-weight: 500;
            font-size: 1.1em;
        }
        
        textarea {
            width: 100%;
            padding: 20px;
            border: 2px solid #e1e5e9;
            border-radius: 15px;
            font-size: 16px;
            font-family: inherit;
            resize: vertical;
            min-height: 150px;
            transition: all 0.3s ease;
        }
        
        textarea:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        .btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            font-size: 18px;
            border-radius: 50px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
        }
        
        .result {
            margin-top: 30px;
            padding: 25px;
            border-radius: 15px;
            font-size: 1.3em;
            font-weight: 600;
            animation: fadeIn 0.5s ease;
        }
        
        .result.positive {
            background: linear-gradient(135deg, #4CAF50, #45a049);
            color: white;
        }
        
        .result.negative {
            background: linear-gradient(135deg, #f44336, #d32f2f);
            color: white;
        }
        
        .result.neutral {
            background: linear-gradient(135deg, #ff9800, #f57c00);
            color: white;
        }
        
        .result-details {
            margin-top: 15px;
            font-size: 0.9em;
            opacity: 0.9;
        }
        
        .features {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-top: 30px;
        }
        
        .feature {
            padding: 20px;
            background: #f8f9fa;
            border-radius: 10px;
            text-align: center;
        }
        
        .feature h3 {
            color: #333;
            margin-bottom: 10px;
        }
        
        .feature p {
            color: #666;
            font-size: 0.9em;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        @media (max-width: 600px) {
            .container {
                padding: 20px;
            }
            
            .header h1 {
                font-size: 2em;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎭 Advanced Sentiment Analysis</h1>
            <p>Analyze text sentiment with AI-powered classification</p>
        </div>
        
        <form method="post">
            <div class="form-group">
                <label for="review">Enter your text for sentiment analysis:</label>
                <textarea name="review" id="review" placeholder="Type or paste your text here... (e.g., movie reviews, social media posts, customer feedback)"></textarea>
            </div>
            <button type="submit" class="btn">🔍 Analyze Sentiment</button>
        </form>
        
        {% if result %}
            <div class="result {{ result_class }}">
                <div>{{ result }}</div>
                {% if result_details %}
                    <div class="result-details">{{ result_details }}</div>
                {% endif %}
            </div>
        {% endif %}
        
        <div class="features">
            <div class="feature">
                <h3>🤖 AI-Powered</h3>
                <p>Uses advanced MLP neural network with TF-IDF vectorization</p>
            </div>
            <div class="feature">
                <h3>📊 Three-Class</h3>
                <p>Detects Positive, Negative, and Neutral sentiments</p>
            </div>
            <div class="feature">
                <h3>⚡ Real-time</h3>
                <p>Instant analysis with AFINN lexicon integration</p>
            </div>
        </div>
    </div>
</body>
</html>
"""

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
        return "neutral", afinn_score, "Neutral 😐"
    elif afinn_score > 1:
        return "positive", afinn_score, "Positive 😊"
    else:
        return "negative", afinn_score, "Negative 😞"

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    result_class = None
    result_details = None
    
    if request.method == 'POST':
        review = request.form.get('review', '')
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
                result = afinn_result
                result_class = "neutral"
                result_details = f"AFINN Score: {afinn_score:.2f} (Neutral range: -1 to 1)"
            elif abs(afinn_score) >= 2:  # Strong AFINN sentiment (positive or negative)
                # Trust AFINN for strong sentiments
                result = afinn_result
                result_class = afinn_sentiment
                result_details = f"AFINN Score: {afinn_score:.2f} (Strong {afinn_sentiment} sentiment)"
            else:
                # Use MLP for moderate sentiments where AFINN is less confident
                if mlp_pred == 1:
                    result = "Positive 😊"
                    result_class = "positive"
                else:
                    result = "Negative 😞"
                    result_class = "negative"
                result_details = f"MLP Prediction: {mlp_result} | AFINN Score: {afinn_score:.2f}"
    
    return render_template_string(HTML, result=result, result_class=result_class, result_details=result_details)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860, debug=False)
