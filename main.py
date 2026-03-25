from fastapi import FastAPI
from pydantic import BaseModel
from Predict import predict_sentiment

app = FastAPI(title="RNN Sentiment API")

class Review(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "Sentiment API running"}


@app.post("/predict")
def predict(review: Review):

    result = predict_sentiment(review.text)

    return result
