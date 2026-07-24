# ============================================
# AI-Driven Phishing Email Detection Using NLP
# Step 8 : MLP Classifier
# ============================================

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from sklearn.neural_network import MLPClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# --------------------------------------------
# Load Dataset
# --------------------------------------------

df = pd.read_csv("dataset/cleaned_dataset.csv")

# Remove rows with empty clean_text
df = df.dropna(subset=["clean_text"])

print(df["clean_text"].isnull().sum())   # Should print 0
print("Dataset Loaded Successfully!\n")

# --------------------------------------------
# TF-IDF
# --------------------------------------------

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_text"])

y = df["label"]

print("TF-IDF Completed!\n")

# --------------------------------------------
# Train Test Split
# --------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Train Test Split Completed!\n")

# --------------------------------------------
# Train MLP
# --------------------------------------------

print("Training MLP...\n")

model = MLPClassifier(
    hidden_layer_sizes=(100,),
    max_iter=20,
    random_state=42
)

model.fit(X_train, y_train)

print("Training Completed!\n")

# --------------------------------------------
# Prediction
# --------------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy :", accuracy)

print("\nClassification Report\n")

print(classification_report(y_test, y_pred))

print("\nConfusion Matrix\n")

print(confusion_matrix(y_test, y_pred))