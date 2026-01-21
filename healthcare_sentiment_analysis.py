import pandas as pd
import numpy as np
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

nltk.download('stopwords')
nltk.download('wordnet')

data = {
    "review": [
        "Doctor was very caring and supportive",
        "The hospital staff was rude and unhelpful",
        "Excellent treatment and friendly nurses",
        "Very long waiting time and poor service",
        "The doctor explained everything clearly",
        "Bad experience, will not recommend this hospital",
        "doctor is rude, not helpful"
    ],
    "sentiment": ["positive", "negative", "positive", "negative", "positive", "negative","negative"]
}

df = pd.DataFrame(data)
print(df)

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = text.lower()                      # lowercase
    text = re.sub(r"[^a-z\s]", "", text)     # remove special characters
    words = text.split()                     # tokenization
    words = [lemmatizer.lemmatize(word) 
             for word in words 
             if word not in stop_words]      # remove stopwords + lemmatize
    return " ".join(words)

df["clean_review"] = df["review"].apply(preprocess_text)

print(df[["review", "clean_review"]])

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_review"])
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
sample_review = ["The doctor was very rude and not helpful"]
sample_clean = [preprocess_text(sample_review[0])]
sample_vector = vectorizer.transform(sample_clean)

prediction = model.predict(sample_vector)
print("Sentiment:", prediction[0])
