from flask import Flask, render_template, Response, jsonify
import cv2
import numpy as np
import datetime
import requests
import threading
import os

from utils.face_utils import get_faces
from utils.similarity import cosine_similarity

# ================= LINE CONFIG =================
CHANNEL_ACCESS_TOKEN = "" # 🔥 thay token của bạn
USER_ID = "" # 🔥 thay user id của bạn

NGROK_URL = "" # 🔥 thay link của bạn

# ================= SEND LINE =================
def send_line(name, time, image_url):
    url = "https://api.line.me/v2/bot/message/push"

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {CHANNEL_ACCESS_TOKEN}"
    }

    data = {
        "to": USER_ID,
        "messages": [
            {
                "type": "text",
                "text": f"✅ {name} đã điểm danh lúc {time}"
            },
            {
                "type": "image",
                "originalContentUrl": image_url,
                "previewImageUrl": image_url
            }
        ]
    }

    requests.post(url, headers=headers, json=data)


def send_async(name, time, image_url):
    threading.Thread(target=send_line, args=(name, time, image_url)).start()


# ================= INIT =================
app = Flask(__name__)

@app.after_request
def add_header(response):
    response.headers['ngrok-skip-browser-warning'] = 'true'
    return response

camera = cv2.VideoCapture(1)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Tạo thư mục static nếu chưa có
if not os.path.exists("static"):
    os.makedirs("static")

# Load database
database = np.load("database/face_db.npy", allow_pickle=True).item()

attendance_log = []
marked_today = set()
session_history = []

# ================= RECOGNITION =================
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


# ================= VIDEO STREAM =================
def gen_frames():
    global attendance_log, marked_today

    while True:
        success, frame = camera.read()
        if not success or frame is None:
            continue

        frame = cv2.resize(frame, (640, 480))
        faces = get_faces(frame)

        for face in faces:
            emb = face.embedding
            name, score = recognize(emb)

            x1, y1, x2, y2 = map(int, face.bbox)

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            cv2.putText(frame, name,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        color, 2)

            # ================= ĐIỂM DANH =================
            if name != "Unknown" and name not in marked_today:
                now = datetime.datetime.now().strftime("%H-%M-%S")

                attendance_log.append({
                    "name": name,
                    "time": now
                })

                marked_today.add(name)

                # 🔥 CẮT ẢNH KHUÔN MẶT
                face_img = frame[y1:y2, x1:x2]

                filename = f"static/{name}_{now}.jpg"
                cv2.imwrite(filename, face_img)

                # 🔥 TẠO URL
                image_url = f"{NGROK_URL}/{filename}"

                # 🔥 GỬI LINE
                send_async(name, now, image_url)

                if len(attendance_log) > 100:
                    attendance_log.pop(0)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ================= ROUTES =================
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/attendance_page')
def attendance_page():
    return render_template('attendance.html')


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/attendance')
def get_attendance():
    return jsonify(attendance_log)


@app.route('/attendance_full')
def attendance_full():
    all_students = list(database.keys())
    present_list = list(marked_today)

    absent_list = [s for s in all_students if s not in present_list]

    return jsonify({
        "present": present_list,
        "absent": absent_list,
        "log": attendance_log
    })


@app.route('/reset')
def reset():
    global attendance_log, marked_today, session_history

    session_history.append({
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "present": list(marked_today)
    })

    attendance_log = []
    marked_today = set()

    return jsonify({"status": "reset"})


@app.route('/sessions')
def sessions():
    return jsonify(session_history)


@app.route('/stats')
def stats():
    return jsonify({
        "total_students": len(database),
        "present": len(marked_today)
    })


# ================= MAIN =================
if __name__ == '__main__':
    app.run(debug=True)