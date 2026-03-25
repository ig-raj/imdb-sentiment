import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

max_length = 200

# load model
model = load_model(r"C:\Users\91774\Desktop\grow\IMDB Review Sentiment Analysis Project\lstm_model.h5")

# load tokenizer
with open(r"tokenizer.pkl","rb") as f:
    tokenizer = pickle.load(f)


def predict_sentiment(text):

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_length, padding='post')

    pred = model.predict(padded)[0][0]

    if pred > 0.5:
        sentiment = "Positive"
    else:
        sentiment = "Negative"

    return {
        "sentiment": sentiment,
        "confidence": float(pred)
    }
