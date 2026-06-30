import os
import cv2
import numpy as np
import csv
import matplotlib.pyplot as plt

from sklearn.metrics import ConfusionMatrixDisplay
from utils.face_utils import get_faces
from utils.similarity import cosine_similarity

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# =========================
# Load database
# =========================
def load_database(path):
    return np.load(path, allow_pickle=True).item()


# =========================
# Evaluate
# =========================
def evaluate(dataset_path, database, threshold=0.5, save_csv=True):
    y_true = []
    y_pred = []

    scores = []
    correct_scores = []
    wrong_scores = []

    log_rows = []

    for person in os.listdir(dataset_path):
        person_path = os.path.join(dataset_path, person)

        if not os.path.isdir(person_path):
            continue

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            img = cv2.imread(img_path)

            if img is None:
                continue

            faces = get_faces(img)

            if len(faces) == 0:
                continue

            emb = faces[0].embedding

            # =========================
            # Predict
            # =========================
            best_name = "Unknown"
            best_score = -1

            for name, db_emb in database.items():
                score = cosine_similarity(emb, db_emb)

                if score > best_score:
                    best_score = score
                    best_name = name

            if best_score < threshold:
                best_name = "Unknown"

            # =========================
            # Save results
            # =========================
            y_true.append(person)
            y_pred.append(best_name)
            scores.append(best_score)

            if best_name == person:
                correct_scores.append(best_score)
            else:
                wrong_scores.append(best_score)

            # in ra từng ảnh
            print(f"[{img_name}] True: {person} | Pred: {best_name} | Score: {best_score:.3f}")

            log_rows.append([img_name, person, best_name, best_score])

    # =========================
    # Metrics
    # =========================
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')

    print("\n===== OVERALL METRICS =====")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1-score : {f1:.4f}")

    # =========================
    # Cosine stats
    # =========================
    print("\n===== COSINE SIMILARITY =====")
    print(f"Mean score      : {np.mean(scores):.4f}")
    print(f"Correct mean    : {np.mean(correct_scores):.4f}")
    print(f"Wrong mean      : {np.mean(wrong_scores):.4f}")

    # =========================
    # Confusion Matrix
    # =========================
    print("\n===== CONFUSION MATRIX =====")

    labels = list(database.keys()) + ["Unknown"]

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    # =========================
    # Plot confusion matrix
    # =========================
    fig, ax = plt.subplots(figsize=(10, 8))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    disp.plot(
        cmap="Blues",
        ax=ax,
        xticks_rotation=45
    )

    plt.title("Confusion Matrix - ArcFace")

    # lưu ảnh
    os.makedirs("logs", exist_ok=True)

    plt.savefig(
        "logs/confusion_matrix.png",
        dpi=300,
        bbox_inches='tight'
    )

    print("\nSaved confusion matrix to logs/confusion_matrix.png")

    # hiện ảnh
    plt.show()

    # =========================
    # Save CSV
    # =========================
    if save_csv:
        os.makedirs("logs", exist_ok=True)

        with open("logs/evaluation_log.csv", mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["image", "true", "pred", "score"])
            writer.writerows(log_rows)

        print("\nSaved log to logs/evaluation_log.csv")

    return acc, f1

# =========================
# RUN
# =========================
if __name__ == "__main__":
    db = load_database("database/face_db.npy")

    evaluate(
        dataset_path="dataset_small/test",
        database=db,
        threshold=0.5
    )