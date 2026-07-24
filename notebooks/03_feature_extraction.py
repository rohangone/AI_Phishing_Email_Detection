# ============================================
# AI-Driven Phishing Email Detection Using NLP
# Step 3 : TF-IDF Feature Extraction
# ============================================

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

# Load cleaned dataset

df = pd.read_csv("dataset/cleaned_dataset.csv")
# Remove rows having empty clean_text
df = df.dropna(subset=["clean_text"])

# Convert clean_text to string
df["clean_text"] = df["clean_text"].astype(str)
print("Dataset Loaded Successfully!\n")

print(df.head())
# ============================================
# Create TF-IDF Vectorizer
# ============================================

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_text"])

print("\nTF-IDF Feature Extraction Completed!\n")

print("Shape of Feature Matrix:")
print(X.shape)