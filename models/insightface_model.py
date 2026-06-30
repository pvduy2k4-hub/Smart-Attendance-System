import insightface
import numpy as np
import cv2


class InsightFaceModel:
    def __init__(self, model_name='buffalo_l', device='cpu'):
        """
        model_name: buffalo_l (ResNet50 ArcFace)
        device: 'cpu' hoặc 'cuda'
        """
        self.device = device

        # chọn provider
        if device == 'cuda':
            providers = ['CUDAExecutionProvider']
            ctx_id = 0
        else:
            providers = ['CPUExecutionProvider']
            ctx_id = -1

        # load model
        self.app = insightface.app.FaceAnalysis(
            name=model_name,
            providers=providers
        )

        self.app.prepare(ctx_id=ctx_id)
        print(f"[INFO] Loaded InsightFace model ({model_name}) on {device}")

    # =========================
    # Detect + extract faces
    # =========================
    def get_faces(self, image):
        """
        Input: image (BGR - OpenCV)
        Output: list face objects
        """
        return self.app.get(image)

    # =========================
    # Get embedding from image
    # =========================
    def get_embedding(self, image):
        """
        Input: image (BGR)
        Output: embedding vector (512-d) hoặc None
        """
        faces = self.get_faces(image)

        if len(faces) == 0:
            return None

        return faces[0].embedding

    # =========================
    # Get all embeddings in image
    # =========================
    def get_all_embeddings(self, image):
        """
        Return:
        [
            {
                "bbox": (x1, y1, x2, y2),
                "embedding": vector
            },
            ...
        ]
        """
        faces = self.get_faces(image)
        results = []

        for face in faces:
            x1, y1, x2, y2 = map(int, face.bbox)

            results.append({
                "bbox": (x1, y1, x2, y2),
                "embedding": face.embedding
            })

        return results

    # =========================
    # Draw faces (debug)
    # =========================
    def draw_faces(self, image):
        """
        Vẽ bounding box (debug)
        """
        faces = self.get_faces(image)

        for face in faces:
            x1, y1, x2, y2 = map(int, face.bbox)

            cv2.rectangle(image, (x1, y1), (x2, y2),
                          (0, 255, 0), 2)

        return image

    # =========================
    # Cosine similarity
    # =========================
    @staticmethod
    def cosine_similarity(a, b):
        """
        Input: 2 vector
        Output: similarity score
        """
        a = np.array(a)
        b = np.array(b)

        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))