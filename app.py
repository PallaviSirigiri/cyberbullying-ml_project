from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import os
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)

# ==============================
# APP SETUP
# ==============================
app = Flask(__name__)
CORS(app)

# ==============================
# LOAD DATASET
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "train.csv")

data = pd.read_csv(csv_path, encoding="utf-8")

# Clean column names
data.columns = (
    data.columns
    .str.strip()
    .str.replace('"', '', regex=False)
    .str.replace('\ufeff', '', regex=False)
    .str.lower()
)

# ==============================
# FEATURES + LABEL
# ==============================
X = data["comment_text"]
y = data["toxic"]

# ==============================
# TRAIN TEST SPLIT
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==============================
# TEXT VECTORIZATION
# ==============================
vectorizer = CountVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ==============================
# TRAIN MODEL
# ==============================
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ==============================
# PERFORMANCE EVALUATION
# ==============================
y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1 Score :", round(f1 * 100, 2), "%")

# ==============================
# CONFUSION MATRIX DISPLAY
# ==============================
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# ==============================
# ROC CURVE DISPLAY
# ==============================
y_prob = model.predict_proba(X_test_vec)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

# ==============================
# API
# ==============================
@app.route('/predict', methods=['POST'])
def predict():
    req_data = request.json
    text = req_data.get("text", "")

    vec = vectorizer.transform([text])

    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]

    # Severity logic
    if prediction == 0:
        severity = "none"
    elif prob > 0.8:
        severity = "severe"
    elif prob > 0.5:
        severity = "mild"
    else:
        severity = "low"

    return jsonify({
        "is_bullying": bool(prediction),
        "confidence": round(float(prob), 4),
        "severity": severity,
        "label_display": ["Toxic"] if prediction else []
    })

# ==============================
# RUN APP
# ==============================
if __name__ == "__main__":
    app.run(debug=True)