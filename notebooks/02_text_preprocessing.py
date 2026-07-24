# ============================================
# AI-Driven Phishing Email Detection Using NLP
# Step 2 : Text Preprocessing
# ============================================

# Import libraries

import pandas as pd
import re
import string

from bs4 import BeautifulSoup

import nltk
from nltk.corpus import stopwords
nltk.download("stopwords")
# Load dataset

df = pd.read_csv("dataset/final_dataset.csv")
# ============================================
# Function to clean text
# ============================================

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove extra spaces
    text = " ".join(text.split())

    # Remove stopwords
    stop_words = set(stopwords.words("english"))

    words = text.split()

    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# ============================================
# Apply preprocessing
# ============================================

print("\nCleaning text... Please wait...\n")

df["clean_text"] = df["text"].apply(clean_text)

print("Text preprocessing completed successfully!\n")
# ============================================
# Compare original and cleaned text
# ============================================

print("========== ORIGINAL TEXT ==========\n")
print(df["text"].iloc[0])

print("\n========== CLEANED TEXT ==========\n")
print(df["clean_text"].iloc[0])
# ============================================
# Save cleaned dataset
# ============================================

df.to_csv("dataset/cleaned_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")