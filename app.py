from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np
import base64

app = Flask(__name__)

# 🔥 load model (sesuaikan path kamu)
model = YOLO("runs/detect/alat_tulis_model2/weights/best.pt")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/detect", methods=["POST"])
def detect():
    data = request.json["image"]

    # decode base64 → image
    img_data = base64.b64decode(data.split(",")[1])
    np_arr = np.frombuffer(img_data, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model(frame)

    jumlah = 0
    per_jenis = {}

    for r in results:
        boxes = r.boxes
        jumlah = len(boxes)

        # 🔥 hitung per jenis
        for cls in boxes.cls:
            nama = model.names[int(cls)]
            if nama in per_jenis:
                per_jenis[nama] += 1
            else:
                per_jenis[nama] = 1

        frame = r.plot()

    # encode balik ke base64
    _, buffer = cv2.imencode(".jpg", frame)
    encoded = base64.b64encode(buffer).decode("utf-8")

    return jsonify({
        "image": encoded,
        "jumlah": jumlah,
        "per_jenis": per_jenis
    })

if __name__ == "__main__":
    app.run(debug=True)