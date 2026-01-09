# Import necessary libraries
import re
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

# -----------------------------
# Step 1: Load dataset from Desktop
# -----------------------------
DATA_PATH = r"C:\Users\ttset\OneDrive\Desktop\t_tsetskhladze25_98745 (2).csv"
data = pd.read_csv(DATA_PATH)

# Select features and label
X = data[["words", "links", "capital_words", "spam_word_count"]]
y = data["is_spam"]

# -----------------------------
# Step 2: Train-test split (70% / 30%)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# -----------------------------
# Step 3: Train Logistic Regression
# -----------------------------
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# -----------------------------
# Step 4: Print coefficients
# -----------------------------
print("\nModel Coefficients:")
print("Intercept:", model.intercept_[0])
for feature, coef in zip(X.columns, model.coef_[0]):
    print(f"{feature}: {coef:.4f}")

# -----------------------------
# Step 5: Validate on test set
# -----------------------------
y_pred = model.predict(X_test)

conf_matrix = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)

print("\nConfusion Matrix:")
print(conf_matrix)
print(f"\nAccuracy: {accuracy:.2%}")

# -----------------------------
# Step 6: Extract features from raw email text
# -----------------------------
SPAM_WORDS = {"free", "win", "winner", "money", "offer", "urgent", "click", "bonus", "claim"}
URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)

def extract_features(email_text: str) -> pd.DataFrame:
    tokens = re.findall(r"[A-Za-z0-9']+", email_text)
    words = len(tokens)
    links = len(URL_PATTERN.findall(email_text))
    capital_words = sum(1 for t in tokens if len(t) >= 2 and t.isupper())
    spam_word_count = sum(1 for t in map(str.lower, tokens) if t in SPAM_WORDS)

    return pd.DataFrame([[words, links, capital_words, spam_word_count]],
                        columns=X.columns)

# -----------------------------
# Step 7: Classify new email text
# -----------------------------
def classify_email(email_text: str):
    features = extract_features(email_text)
    prediction = model.predict(features)[0]
    label = "Spam" if prediction == 1 else "Legitimate"

    print("\nEmail classification:", label)
    print("Extracted features:")
    print(features.to_string(index=False))

# Spam email example
spam_email = (
    "URGENT!!! YOU ARE A WINNER! Click now to CLAIM your FREE money. "
    "Visit https://free-offer.example now!"
)
classify_email(spam_email)

# Legitimate email example
legit_email = (
    "Hi team, please find attached the meeting notes from yesterday. "
    "Let me know if you have any questions."
)
classify_email(legit_email)

# -----------------------------
# Visualization 1: Class distribution
# -----------------------------
plt.figure(figsize=(6, 4))
sns.countplot(x="is_spam", data=data)
plt.title("Spam vs Legitimate Email Distribution")
plt.xlabel("Class (0 = Legitimate, 1 = Spam)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# -----------------------------
# Visualization 2: Confusion matrix heatmap
# -----------------------------
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix Heatmap")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks([0.5, 1.5], ["Legitimate", "Spam"])
plt.yticks([0.5, 1.5], ["Legitimate", "Spam"], rotation=0)
plt.tight_layout()
plt.show()
