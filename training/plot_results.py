import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

# =========================
# Load CSV
# =========================
df = pd.read_csv(r"C:\Users\admin\Documents\CV_LAB\logs\evaluation_log.csv")

# =========================
# Accuracy và F1-score
# =========================
accuracy = accuracy_score(df['true'], df['pred'])
f1 = f1_score(df['true'], df['pred'], average='weighted')

print(f"Accuracy: {accuracy:.4f}")
print(f"F1-score: {f1:.4f}")

# =========================
# Thêm cột đúng/sai
# =========================
df['correct'] = df['true'] == df['pred']

# =========================
# Biểu đồ 1: Correct vs Incorrect
# =========================
plt.figure(figsize=(6, 5))

sns.countplot(x='correct', data=df)

plt.title('Correct vs Incorrect Predictions')
plt.xlabel('Prediction Result')
plt.ylabel('Count')

plt.show()

# =========================
# Biểu đồ 2: Distribution của score
# =========================
plt.figure(figsize=(8, 5))

sns.histplot(df['score'], bins=30, kde=True)

plt.title('Score Distribution')
plt.xlabel('Score')
plt.ylabel('Frequency')

plt.show()

# =========================
# Biểu đồ 3: Score đúng vs sai
# =========================
plt.figure(figsize=(8, 5))

sns.boxplot(x='correct', y='score', data=df)

plt.show()