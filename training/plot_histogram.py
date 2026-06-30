import pandas as pd
import matplotlib.pyplot as plt

# đọc file log
df = pd.read_csv("logs/evaluation_log.csv")

# tách đúng / sai
correct = df[df["true"] == df["pred"]]["score"]
wrong = df[df["true"] != df["pred"]]["score"]

# vẽ histogram
plt.figure()

plt.hist(correct, bins=20, alpha=0.6, label="Correct")
plt.hist(wrong, bins=20, alpha=0.6, label="Wrong")

plt.xlabel("Cosine Similarity")
plt.ylabel("Frequency")
plt.title("Cosine Similarity Distribution")

plt.legend()

plt.show()