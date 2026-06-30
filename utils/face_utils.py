import insightface

app = insightface.app.FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)

def get_faces(img):
    return app.get(img)