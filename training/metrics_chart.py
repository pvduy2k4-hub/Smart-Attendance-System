import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

# =========================
# Đọc CSV
# =========================
df = pd.read_csv("logs/evaluation_log.csv")

# =========================
# Lấy ground truth & prediction
# =========================
y_true = df["true"]
y_pred = df["pred"]

# =========================
# Tính metrics
# =========================
accuracy = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred, average='macro')

print(f"Accuracy: {accuracy:.4f}")
print(f"F1-score: {f1:.4f}")

# =========================
# Vẽ biểu đồ
# =========================
metrics = ['Accuracy', 'F1-score']
values = [accuracy, f1]

plt.figure()
bars = plt.bar(metrics, values)

plt.title("Model Evaluation Metrics")
plt.ylabel("Score")
plt.ylim(0, 1)

# Hiển thị giá trị trên cột
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             yval + 0.01,
             f"{yval:.2f}",
             ha='center')

# =========================
# Lưu ảnh
# =========================
plt.savefig("logs/metrics_chart.png")

plt.show()