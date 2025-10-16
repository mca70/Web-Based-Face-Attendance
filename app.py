from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import cv2
import os
import pandas as pd
import numpy as np
from datetime import datetime
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)
CORS(app)

# Paths
KNOWN_FACES_PATH = r'D:\face_attendance\known_faces'
ATTENDANCE_FILE = r'D:\face_attendance\Attendance.csv'
CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'

# Initialize face detector and recognizer
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
recognizer = cv2.face.LBPHFaceRecognizer_create()
label_map = {}
is_trained = False


def prepare_training_data():
    faces = []
    labels = []
    label_mapping = {}
    label_counter = 0

    if not os.path.exists(KNOWN_FACES_PATH):
        os.makedirs(KNOWN_FACES_PATH)
        return faces, labels, label_mapping

    for filename in os.listdir(KNOWN_FACES_PATH):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(KNOWN_FACES_PATH, filename)
            img = cv2.imread(path)
            if img is None:
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            detected_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

            if len(detected_faces) == 0:
                continue

            for (x, y, w, h) in detected_faces:
                face = gray[y:y + h, x:x + w]
                name = os.path.splitext(filename)[0]

                if name not in label_mapping:
                    label_mapping[name] = label_counter
                    label_counter += 1

                faces.append(face)
                labels.append(label_mapping[name])

    return faces, labels, {v: k for k, v in label_mapping.items()}


def train_model():
    global recognizer, label_map, is_trained
    faces, labels, label_map = prepare_training_data()

    if faces:
        recognizer.train(faces, np.array(labels))
        is_trained = True
        return True, len(faces)
    return False, 0


def mark_attendance(name):
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')

    if os.path.exists(ATTENDANCE_FILE):
        df = pd.read_csv(ATTENDANCE_FILE)
    else:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])

    # Check if already marked today
    if not ((df["Name"] == name) & (df["Date"] == date_str)).any():
        df.loc[len(df)] = [name, date_str, time_str]
        df.to_csv(ATTENDANCE_FILE, index=False)
        return True
    return False


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/train', methods=['POST'])
def train():
    success, count = train_model()
    if success:
        return jsonify({
            'status': 'success',
            'message': f'Model trained with {count} face samples',
            'faces_count': count
        })
    return jsonify({
        'status': 'error',
        'message': 'No faces found for training'
    }), 400


@app.route('/api/recognize', methods=['POST'])
def recognize():
    global is_trained

    if not is_trained:
        return jsonify({
            'status': 'error',
            'message': 'Model not trained. Please train first.'
        }), 400

    try:
        # Get image from request
        data = request.json
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)

        # Convert to OpenCV format
        nparr = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        results = []
        for (x, y, w, h) in faces:
            face = gray[y:y + h, x:x + w]
            label, confidence = recognizer.predict(face)

            if confidence < 80:
                name = label_map.get(label, "Unknown")
                marked = mark_attendance(name)
                results.append({
                    'name': name,
                    'confidence': float(confidence),
                    'bbox': [int(x), int(y), int(w), int(h)],
                    'attendance_marked': marked
                })
            else:
                results.append({
                    'name': 'Unknown',
                    'confidence': float(confidence),
                    'bbox': [int(x), int(y), int(w), int(h)],
                    'attendance_marked': False
                })

        return jsonify({
            'status': 'success',
            'faces': results
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/register', methods=['POST'])
def register_face():
    try:
        data = request.json
        name = data['name']
        image_data = data['image'].split(',')[1]

        # Decode image
        image_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Save image
        if not os.path.exists(KNOWN_FACES_PATH):
            os.makedirs(KNOWN_FACES_PATH)

        filename = f"{name}.jpg"
        filepath = os.path.join(KNOWN_FACES_PATH, filename)
        cv2.imwrite(filepath, img)

        return jsonify({
            'status': 'success',
            'message': f'Face registered for {name}'
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/attendance', methods=['GET'])
def get_attendance():
    try:
        if os.path.exists(ATTENDANCE_FILE):
            df = pd.read_csv(ATTENDANCE_FILE)
            records = df.to_dict('records')
            return jsonify({
                'status': 'success',
                'records': records
            })
        return jsonify({
            'status': 'success',
            'records': []
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@app.route('/api/attendance/download', methods=['GET'])
def download_attendance():
    if os.path.exists(ATTENDANCE_FILE):
        return send_file(ATTENDANCE_FILE, as_attachment=True)
    return jsonify({
        'status': 'error',
        'message': 'No attendance file found'
    }), 404


if __name__ == '__main__':
    # Train model on startup
    train_model()
    app.run(debug=True, host='0.0.0.0', port=5000)