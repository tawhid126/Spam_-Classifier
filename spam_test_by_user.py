import pickle

def predict_spam(message):
    """Predict if a message is spam or not"""
    model = pickle.load(open('spam_classifier_model.pkl', 'rb'))
    vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
    
    message_vec = vectorizer.transform([message])
    prediction = model.predict(message_vec)[0]
    
    return "SPAM" if prediction == 1 else "HAM"



while True : 
    msg = input("type your msg : ")
    
    if msg == 'exit' : 
        break
    result = predict_spam(msg)
    print(f"{result}: {msg[:60]}...")


