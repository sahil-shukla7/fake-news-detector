import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("=" * 50)
print("   Fake News Detector - Training Script")
print("=" * 50)

# ── Load dataset ───────────────────────────────────
print("\n[1/5] Loading WELFake dataset...")
try:
    df = pd.read_csv("WELFake_Dataset.csv")
    print(f"      Loaded {len(df)} articles.")
except FileNotFoundError:
    print("\n ERROR: WELFake_Dataset.csv not found!")
    print("        Download from: https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification")
    print("        Place it in the same folder as train.py")
    exit()

# ── Clean data ─────────────────────────────────────
print("\n[2/5] Cleaning data...")
df = df.dropna(subset=["label"])
df["title"] = df["title"].fillna("")
df["text"]  = df["text"].fillna("")

# Combine title + text for richer signal
df["content"] = df["title"] + " " + df["text"]
df = df[df["content"].str.strip() != ""]

print(f"      {len(df)} articles after cleaning.")
print(f"      Real news : {(df['label'] == 1).sum()}")
print(f"      Fake news : {(df['label'] == 0).sum()}")

# ── Vectorize ──────────────────────────────────────
print("\n[3/5] Vectorizing text (TF-IDF)...")
X = df["content"]
y = df["label"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    min_df=2,
    ngram_range=(1, 2),   # unigrams + bigrams
    max_features=100000,
    sublinear_tf=True,
)
X_vect = vectorizer.fit_transform(X)
print(f"      Vocabulary size: {len(vectorizer.vocabulary_):,} features")

# ── Split ──────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_vect, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train ──────────────────────────────────────────
print("\n[4/5] Training Logistic Regression model...")
model = LogisticRegression(max_iter=1000, solver="lbfgs", C=5.0, n_jobs=-1)
model.fit(X_train, y_train)

# ── Evaluate ───────────────────────────────────────
print("\n[5/5] Evaluating model...")
y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
print(f"\n      Accuracy : {acc * 100:.2f}%")
print("\n" + classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

# ── Save ───────────────────────────────────────────
os.makedirs("model", exist_ok=True)
pickle.dump(model,      open("model/model.pkl",      "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("=" * 50)
print("   Model saved to /model folder!")
print("   Now run:  streamlit run app.py")
print("=" * 50)
