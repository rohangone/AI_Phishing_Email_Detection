# ============================================
# AI-Driven Phishing Email Detection Using NLP
# Step 4 : Train Test Split
# ============================================

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_dataset.csv")

# Remove empty rows
df = df.dropna(subset=["clean_text"])

# Convert to string
df["clean_text"] = df["clean_text"].astype(str)

print("Dataset Loaded Successfully!\n")

# TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_text"])

y = df["label"]

print("TF-IDF Completed!\n")

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Train Test Split Completed!\n")

print("Training Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)