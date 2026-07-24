# ============================================
# AI-Driven Phishing Email Detection Using NLP
# Step 1 : Dataset Exploration
# ============================================

# Import pandas library
import pandas as pd

# Load dataset
df = pd.read_csv("dataset/final_dataset.csv")

# Display first 5 rows
print("\n========== FIRST 5 ROWS ==========\n")
print(df.head())

# Display column names
print("\n========== COLUMN NAMES ==========\n")
print(df.columns)

# Dataset information
print("\n========== DATASET INFO ==========\n")
df.info()

# Shape of dataset
print("\n========== DATASET SHAPE ==========\n")
print(df.shape)

# Missing values
print("\n========== MISSING VALUES ==========\n")
print(df.isnull().sum())

# Label distribution
print("\n========== LABEL DISTRIBUTION ==========\n")
print(df["label"].value_counts())

# Display sample messages from each label

print("\n========== SAMPLE FROM LABEL 0 ==========\n")
print(df[df["label"] == 0]["text"].head(3))

print("\n========== SAMPLE FROM LABEL 1 ==========\n")
print(df[df["label"] == 1]["text"].head(3))

print("\n========== SAMPLE FROM LABEL 2 ==========\n")
print(df[df["label"] == 2]["text"].head(3))