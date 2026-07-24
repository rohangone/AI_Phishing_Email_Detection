# ==========================================
# AI Phishing Email Detection Using NLP
# Step 9 : Save Best Model
# ==========================================
from pathlib import Path
import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# Load Dataset
# -------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE_DIR / "dataset" / "final_dataset.csv")

df = df.dropna(subset=["text"])

# -------------------------
# TF-IDF
# -------------------------

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["text"])

y = df["label"]

# -------------------------
# Train Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------
# Train MLP
# -------------------------

model = RandomForestClassifier(
    n_estimators=10,
    random_state=42,
    n_jobs=-1
)


print("Training Best Model...")

model.fit(X_train, y_train)

print("Training Completed!")

# -------------------------
# Save Model
# -------------------------pickle.dump(model, open(BASE_DIR / "models" / "phishing_model.pkl", "wb"))
pickle.dump(vectorizer, open(BASE_DIR / "models" / "tfidf_vectorizer.pkl", "wb"))

print("\nModel Saved Successfully!")