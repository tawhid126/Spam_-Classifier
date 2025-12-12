# Email Spam Classifier

A lightweight machine learning project that detects spam emails using Natural Language Processing and Naive Bayes classification.

## What It Does

This classifier analyzes email messages and predicts whether they're **spam** or **ham** (legitimate emails) with over 95% accuracy. Built with scikit-learn and trained on real email data.

## Quick Start
### 1. Setup Environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn
```

### 2. Train the Model

```bash
python Spam.py
```

This will:
- Load and preprocess the spam dataset
- Train a Multinomial Naive Bayes classifier
- Save the trained model (`spam_classifier_model.pkl`)
- Display accuracy metrics and confusion matrix

### 3. Test Your Own Messages

```bash
python spam_test_by_user.py
```

Type any message to check if it's spam. Type `exit` to quit.

## How It Works

1. **Data Preprocessing**: Converts email text into numerical features using TF-IDF (Term Frequency-Inverse Document Frequency)
2. **Model Training**: Uses Naive Bayes algorithm - perfect for text classification
3. **Prediction**: New messages are vectorized and classified in real-time

## Tech Stack

- **Python 3.13**
- **pandas** - Data manipulation
- **scikit-learn** - Machine learning
- **pickle** - Model serialization

## Performance

- **Accuracy**: ~97%
- **Features**: 3000 TF-IDF features
- **Algorithm**: Multinomial Naive Bayes

## Example Predictions

```
SPAM: Congratulations! You've won a free iPhone...
HAM: Hey, are we still meeting for lunch tomorrow?
SPAM: URGENT: Your account will be closed...
HAM: Can you pick up some milk on your way home?
```

## Files

- `Spam.py` - Training script
- `spam_test_by_user.py` - Interactive testing interface
- `spam.csv` - Training dataset

---

**Built with ❤️ for learning ML fundamentals**
