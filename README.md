# Advanced Sentiment Analysis App

A modern sentiment analysis application with three-class classification (Positive, Negative, Neutral) using AFINN lexicon and MLP neural network.

## Features

- **Modern UI**: Beautiful, responsive web interface with gradient backgrounds and animations
- **Three-Class Sentiment**: Detects Positive, Negative, and Neutral sentiments
- **Hybrid Approach**: Combines AFINN lexicon for neutral detection with MLP neural network for positive/negative classification
- **Real-time Analysis**: Instant sentiment analysis with detailed scoring information
- **CLI Support**: Command-line interface for batch processing

## How It Works

1. **Neutral Detection**: Uses AFINN lexicon to identify neutral sentiments (scores between -1 and 1)
2. **Strong Sentiment Detection**: For strong AFINN scores (≥2 or ≤-2), trusts AFINN lexicon over MLP model
3. **Moderate Sentiment Classification**: Uses trained MLP neural network with TF-IDF vectorization for ambiguous cases
4. **Hybrid Intelligence**: Combines lexicon-based and machine learning approaches for optimal accuracy

## Installation

1. Activate the virtual environment:
   ```bash
   .\venv\Scripts\activate
   ```

2. Install additional dependencies:
   ```bash
   pip install afinn
   ```

## Usage

### Web Interface
```bash
python app.py
```
Then open your browser to `http://localhost:7860`

### Command Line Interface
```bash
# Interactive mode
python predict_cli.py

# Direct text analysis
python predict_cli.py "Your text here"
```

## Examples

- **Neutral**: "This is a neutral statement about the weather." → Neutral (AFINN Score: 0.00)
- **Positive**: "I absolutely love this movie! It's fantastic!" → Positive (MLP) | AFINN Score: 11.00
- **Negative**: "This movie is terrible and awful. I hate it!" → Negative (MLP) | AFINN Score: -9.00

## Model Performance

- **Overall Accuracy**: 76% on comprehensive test dataset
- **Negative Sentiment**: 100% accuracy (12/12 correct)
- **Positive Sentiment**: 92% accuracy (12/13 correct)  
- **Neutral Sentiment**: 56% accuracy (14/25 correct)
- **Total Test Cases**: 50 diverse examples

## Technical Details

- **AFINN Lexicon**: Used for neutral sentiment detection with threshold of ±1
- **MLP Neural Network**: Trained model for positive/negative classification
- **TF-IDF Vectorization**: Text preprocessing and feature extraction
- **Hybrid Classification**: Combines lexicon-based and machine learning approaches

## UI Improvements

- Modern gradient design with smooth animations
- Responsive layout for mobile and desktop
- Color-coded results (Green: Positive, Red: Negative, Orange: Neutral)
- Detailed scoring information
- Feature highlights and explanations
