import numpy as np
import os
import cv2
from utils.face_utils import get_faces

def build_database(dataset_path):
    database = {}

    for person in os.listdir(dataset_path):
        embeddings = []

        for img_name in os.listdir(os.path.join(dataset_path, person)):
            img = cv2.imread(os.path.join(dataset_path, person, img_name))
            faces = get_faces(img)

            if len(faces) > 0:
                embeddings.append(faces[0].embedding)

        if embeddings:
            database[person] = np.mean(embeddings, axis=0)

    return database


db = build_database("dataset_small/train")
np.save("database/face_db.npy", db)
print("Saved database!")