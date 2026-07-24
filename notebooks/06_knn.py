# ============================================
# AI-Driven Phishing Email Detection Using NLP
# Step 6 : KNN Classifier
# ============================================

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Load dataset
df = pd.read_csv("dataset/cleaned_dataset.csv")

# Remove empty rows
df = df.dropna(subset=["clean_text"])

# Convert to string
df["clean_text"] = df["clean_text"].astype(str)

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("Training KNN...\n")

model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train, y_train)

print("Training Completed!\n")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy :", accuracy)

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, y_pred))