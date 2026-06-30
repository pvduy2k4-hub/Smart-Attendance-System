import cv2
import numpy as np
from utils.face_utils import get_faces
from utils.similarity import cosine_similarity

database = np.load("database/face_db.npy", allow_pickle=True).item()

def recognize(emb):
    best_name = "Unknown"
    best_score = -1

    for name, db_emb in database.items():
        score = cosine_similarity(emb, db_emb)

        if score > best_score:
            best_score = score
            best_name = name

    if best_score < 0.5:
        return "Unknown", best_score

    return best_name, best_score


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    faces = get_faces(frame)

    for face in faces:
        emb = face.embedding
        name, score = recognize(emb)

        x1, y1, x2, y2 = map(int, face.bbox)

        cv2.putText(frame, f"{name} ({score:.2f})",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.rectangle(frame, (x1, y1), (x2, y2),
                      (0,255,0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) == 27:
        break