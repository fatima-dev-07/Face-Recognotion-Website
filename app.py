import cv2
import numpy as np
import os
import pickle
import face_recognition
import threading
import time
from flask import Flask, render_template, Response, request, redirect, url_for, flash, jsonify
import base64
import mediapipe as mp
from deepface import DeepFace
import csv
from datetime import datetime
import smtplib
from email.message import EmailMessage

app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = 'face_recognition_app_secret_key'

# Global variables
camera = None
is_capturing = False
current_frame = None
frame_lock = threading.Lock()
capture_count = 0
person_name = ""
current_mode = "none"  # none, dataset, detection, training, emotion, attendance

# Paths
DATASET_PATH = "Dataset"
MODEL_PATH_LBPH = "face_recognizer.yml"
LABEL_MAP_PATH = "label_map.npy"
MODEL_PATH_DLIB = "face_encodings.pkl"

# Email Configuration for Attendance
SENDER_EMAIL = "abdullah.s7062@gmail.com"
RECEIVER_EMAIL = "bsai24082@itu.edu.pk" 
APP_PASSWORD = "pfhxibhleyjxtuvr"

# Attendance System Variables
attendance_file = "attendance.csv"
marked_names = set()
intruder_folder = "Intruders"
if not os.path.exists(intruder_folder):
    os.makedirs(intruder_folder)
intruder_count = 0
MATCH_THRESHOLD = 0.5

# Create dataset directory if it doesn't exist
if not os.path.exists(DATASET_PATH):
    os.makedirs(DATASET_PATH)

# Initialize face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Initialize LBPH face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()
label_map = {}

# Variables for emotion detection
mood_label = "Analyzing..."
gesture_detected = None
previous_nose_y = None
nod_threshold = 15
last_mood_time = 0
emotion_scores = {
    "happy": 0.1,
    "sad": 0.1,
    "angry": 0.1,
    "surprised": 0.1,
    "fearful": 0.1,
    "disgusted": 0.1,
    "neutral": 0.1
}

# Setup MediaPipe
mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Initialize attendance file if it doesn't exist
def init_attendance_file():
    try:
        with open(attendance_file, "x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Time"])
    except FileExistsError:
        pass

# Send email alert for intruders
def send_email_alert(image_path, subject, body):
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECEIVER_EMAIL
        msg.set_content(body)

        with open(image_path, "rb") as f:
            img_data = f.read()
            msg.add_attachment(img_data, maintype="image", subtype="jpeg", filename=os.path.basename(image_path))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(SENDER_EMAIL, APP_PASSWORD)
            smtp.send_message(msg)

        print(f"[EMAIL] Alert sent to {RECEIVER_EMAIL} ✅")

    except Exception as e:
        print(f"[ERROR] Failed to send email: {e}")

# Mark attendance
def mark_attendance(name):
    if name not in marked_names:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(attendance_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, now])
        marked_names.add(name)
        print(f"[INFO] Attendance marked for {name}")

# Load LBPH model if exists
def load_lbph_model():
    global recognizer, label_map
    if os.path.exists(MODEL_PATH_LBPH) and os.path.exists(LABEL_MAP_PATH):
        recognizer.read(MODEL_PATH_LBPH)
        label_map = np.load(LABEL_MAP_PATH, allow_pickle=True).item()
        return True
    return False

# Load DLIB model if exists
def load_dlib_model():
    if os.path.exists(MODEL_PATH_DLIB):
        with open(MODEL_PATH_DLIB, "rb") as f:
            known_encodings, known_names = pickle.load(f)
        return known_encodings, known_names
    return [], []

# Start camera
def start_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0)
        
# Release camera
def release_camera():
    global camera
    if camera is not None:
        camera.release()
        camera = None

# Video feed generator for dataset creation
def generate_dataset_frames():
    global current_frame, is_capturing, capture_count
    
    while is_capturing:
        success, frame = camera.read()
        if not success:
            break
            
        # Draw face detection rectangle
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
        # Display capture count
        cv2.putText(frame, f"Captures: {capture_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        with frame_lock:
            current_frame = frame.copy()
            
        # Convert to jpeg
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Video feed generator for face recognition
def generate_detection_frames():
    global current_frame, is_capturing
    
    has_lbph_model = load_lbph_model()
    has_dlib_model = os.path.exists(MODEL_PATH_DLIB)
    dlib_data = load_dlib_model() if has_dlib_model else ([], [])
    known_encodings, known_names = dlib_data
    
    while is_capturing:
        success, frame = camera.read()
        if not success:
            break
            
        # Face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        if has_dlib_model and known_encodings:
            # Use DLIB/face_recognition for recognition if model exists
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_small)
            face_encodings = face_recognition.face_encodings(rgb_small, face_locations)
            
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                # Scale back up face locations
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                # See if the face is a match for the known faces
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                
                if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    distance = face_distances[best_match_index]
                    
                    if distance < MATCH_THRESHOLD:
                        name = known_names[best_match_index]
                        confidence = round((1 - distance) * 100)
                        color = (0, 255, 0)  # Green for recognized faces
                    else:
                        name = "Unknown"
                        confidence = round((1 - distance) * 100)
                        color = (0, 0, 255)  # Red for unknown faces
                else:
                    name = "Unknown"
                    confidence = 0
                    color = (0, 0, 255)
                
                # Draw a box around the face
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                # Draw a label with a name below the face
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                cv2.putText(frame, f"{name} ({confidence}%)", (left + 6, bottom - 6), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
        elif has_lbph_model:
            # Fallback to LBPH if DLIB model doesn't exist
            for (x, y, w, h) in faces:
                face = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face, (100, 100))
                
                label_id, confidence = recognizer.predict(face_resized)
                person_name = label_map.get(label_id, "Unknown")
                
                # Adjust confidence (LBPH returns lower values for better matches)
                confidence_adjusted = min(100, confidence)
                
                color = (0, 255, 0) if confidence < 50 else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{person_name} ({int(confidence_adjusted)}%)", 
                           (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        else:
            # No model available
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(frame, "No Model Loaded", (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        with frame_lock:
            current_frame = frame.copy()
            
        # Convert to jpeg
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Video feed generator for attendance system
def generate_attendance_frames():
    global current_frame, is_capturing, intruder_count
    
    # Initialize attendance file
    init_attendance_file()
    
    # Load face encodings
    known_encodings = []
    known_names = []
    if os.path.exists(MODEL_PATH_DLIB):
        with open(MODEL_PATH_DLIB, "rb") as f:
            known_encodings, known_names = pickle.load(f)
    
    while is_capturing:
        success, frame = camera.read()
        if not success:
            break
        
        # Face detection and recognition for attendance
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)
        
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Scale back up face locations
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4
            
            name = "Unknown"
            if known_encodings:
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)
                if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    distance = face_distances[best_match_index]
                    
                    if distance < MATCH_THRESHOLD:
                        name = known_names[best_match_index]
                        mark_attendance(name)
                        color = (0, 255, 0)  # Green for recognized faces
                    else:
                        # Unknown face detected - save as intruder
                        face_image = frame[top:bottom, left:right]
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        filename = f"{intruder_folder}/intruder_{timestamp}_{intruder_count}.jpg"
                        cv2.imwrite(filename, face_image)
                        print(f"[ALERT] Intruder detected. Image saved as {filename}")
                        threading.Thread(target=send_email_alert, args=(filename, "🚨 Intruder Detected!", "An unknown face was detected. See attached image.")).start()
                        intruder_count += 1
                        color = (0, 0, 255)  # Red for unknown faces
            else:
                color = (0, 0, 255)  # Red for unknown faces
            
            # Draw face box and label
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Add a filled rectangle for the label background
            cv2.rectangle(frame, (left, top - 35), (right, top), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, top - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)
        
        # Add attendance system title
        cv2.putText(frame, "Attendance System", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Show current attendance count
        cv2.putText(frame, f"Attendance Count: {len(marked_names)}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        with frame_lock:
            current_frame = frame.copy()
            
        # Convert to jpeg
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Thumbs up gesture detection
def is_thumbs_up(landmarks):
    # Check for thumbs up gesture based on finger positions
    return all([
        landmarks.landmark[4].y < landmarks.landmark[3].y,  # Thumb is up
        landmarks.landmark[8].y > landmarks.landmark[5].y,  # Index finger is bent
        landmarks.landmark[12].y > landmarks.landmark[5].y,  # Middle finger is bent
        landmarks.landmark[16].y > landmarks.landmark[5].y,  # Ring finger is bent
        landmarks.landmark[20].y > landmarks.landmark[5].y  # Pinky finger is bent
    ])

# Thumbs down gesture detection
def is_thumbs_down(landmarks):
    # Check for thumbs down gesture based on finger positions
    return all([
        landmarks.landmark[4].y > landmarks.landmark[3].y,  # Thumb is down
        landmarks.landmark[8].y > landmarks.landmark[5].y,  # Index finger is bent
        landmarks.landmark[12].y > landmarks.landmark[9].y,  # Middle finger is bent
        landmarks.landmark[16].y > landmarks.landmark[13].y,  # Ring finger is bent
        landmarks.landmark[20].y > landmarks.landmark[17].y  # Pinky finger is bent
    ])

# Pointing gesture detection
def is_pointing(landmarks):
    # Check for pointing gesture (index finger extended, others bent)
    return all([
        landmarks.landmark[8].y < landmarks.landmark[5].y,  # Index finger is extended
        landmarks.landmark[12].y > landmarks.landmark[9].y,  # Middle finger is bent
        landmarks.landmark[16].y > landmarks.landmark[13].y,  # Ring finger is bent
        landmarks.landmark[20].y > landmarks.landmark[17].y  # Pinky finger is bent
    ])

# Open hand gesture detection
def is_open_hand(landmarks):
    # Check for open hand gesture (all fingers extended)
    return all([
        landmarks.landmark[8].y < landmarks.landmark[5].y,   # Index finger is extended
        landmarks.landmark[12].y < landmarks.landmark[9].y,  # Middle finger is extended
        landmarks.landmark[16].y < landmarks.landmark[13].y, # Ring finger is extended
        landmarks.landmark[20].y < landmarks.landmark[17].y  # Pinky finger is extended
    ])

# Mood detection using MediaPipe face landmarks
def detect_mood(frame, landmarks):
    global mood_label, emotion_scores
    try:
        h, w, _ = frame.shape
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks.landmark]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x1, y1 = max(min(xs) - 20, 0), max(min(ys) - 20, 0)
        x2, y2 = min(max(xs) + 20, w), min(max(ys) + 20, h)

        face_roi = frame[y1:y2, x1:x2]
        if face_roi.size == 0:
            mood_label = "Face not clear"
            return

        # Fix for DeepFace - add detector_backend and handle different return types
        result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False, detector_backend='opencv')
        
        # Handle both list and dictionary return types
        if isinstance(result, list):
            mood_label = result[0]['dominant_emotion'].capitalize()
            # Get emotion scores
            scores = result[0]['emotion']
            for emotion, score in scores.items():
                emotion_scores[emotion.lower()] = score / 100.0  # Normalize to 0-1
        else:
            mood_label = result['dominant_emotion'].capitalize()
            # Get emotion scores
            scores = result['emotion']
            for emotion, score in scores.items():
                emotion_scores[emotion.lower()] = score / 100.0  # Normalize to 0-1
    except Exception as e:
        mood_label = "Face not clear"
        print(f"Error detecting mood: {e}")

# Video feed generator for emotion detection
def generate_emotion_frames():
    global current_frame, is_capturing, mood_label, previous_nose_y, last_mood_time, gesture_detected
    
    mp_hands = mp.solutions.hands
    
    with mp_face.FaceMesh(refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh, \
         mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7) as hands:
        while is_capturing:
            success, frame = camera.read()
            if not success:
                break
                
            # Flip the frame
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe face and hands
            face_results = face_mesh.process(rgb)
            hand_results = hands.process(rgb)
            
            # Reset gesture detected
            gesture_detected = None
            
            # Process face landmarks for emotion detection
            if face_results.multi_face_landmarks:
                for face_landmarks in face_results.multi_face_landmarks:
                    # Don't draw the face mesh to keep the UI clean
                    # mp_drawing.draw_landmarks(frame, face_landmarks, mp_face.FACEMESH_TESSELATION)
                    
                    # Mood detection every 1s
                    if time.time() - last_mood_time > 1:
                        # Create a clean copy of the frame for emotion detection
                        clean_frame = frame.copy()
                        threading.Thread(target=detect_mood, args=(clean_frame, face_landmarks)).start()
                        last_mood_time = time.time()
                    break  # Only use first detected face
            
            # Process hand landmarks for gesture detection
            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    
                    # Detect gestures
                    if is_thumbs_up(hand_landmarks):
                        gesture_detected = "thumbs_up"
                        cv2.putText(frame, "Thumbs Up", (10, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    elif is_thumbs_down(hand_landmarks):
                        gesture_detected = "thumbs_down"
                        cv2.putText(frame, "Thumbs Down", (10, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    elif is_pointing(hand_landmarks):
                        gesture_detected = "pointing"
                        cv2.putText(frame, "Pointing", (10, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                    elif is_open_hand(hand_landmarks):
                        gesture_detected = "open_hand"
                        cv2.putText(frame, "Open Hand", (10, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            # Display current emotion
            cv2.putText(frame, f"Emotion: {mood_label}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            with frame_lock:
                current_frame = frame.copy()
                
            # Convert to jpeg
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Flask routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/applications')
def applications():
    return render_template('applications.html')

@app.route('/dashboard')
def dashboard():
    # Get list of persons in dataset
    persons = []
    if os.path.exists(DATASET_PATH):
        persons = [p for p in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, p))]
    
    # Check if models exist
    has_lbph = os.path.exists(MODEL_PATH_LBPH) and os.path.exists(LABEL_MAP_PATH)
    has_dlib = os.path.exists(MODEL_PATH_DLIB)
    
    return render_template('dashboard.html', 
                           persons=persons,
                           has_lbph=has_lbph,
                           has_dlib=has_dlib)

@app.route('/create_dataset', methods=['GET', 'POST'])
def create_dataset():
    global person_name, current_mode
    
    if request.method == 'POST':
        person_name = request.form.get('person_name', '')
        if not person_name:
            flash('Please enter a name', 'error')
            return redirect(url_for('create_dataset'))
        
        # Create directory if it doesn't exist
        directory = os.path.join(DATASET_PATH, person_name)
        if not os.path.exists(directory):
            os.makedirs(directory)
            flash(f'Directory created for {person_name}', 'success')
        else:
            flash(f'Directory already exists for {person_name}', 'info')
        
        current_mode = "dataset"
        return redirect(url_for('dataset_capture'))
    
    return render_template('create_dataset.html')

@app.route('/dataset_capture')
def dataset_capture():
    global is_capturing, capture_count, current_mode
    
    # Reset capture count
    capture_count = 0
    
    # Start camera if not already started
    start_camera()
    is_capturing = True
    current_mode = "dataset"
    
    return render_template('dataset_capture.html', person_name=person_name)

@app.route('/video_feed')
def video_feed():
    global current_mode
    
    if current_mode == "dataset":
        return Response(generate_dataset_frames(),
                      mimetype='multipart/x-mixed-replace; boundary=frame')
    elif current_mode == "detection":
        return Response(generate_detection_frames(),
                      mimetype='multipart/x-mixed-replace; boundary=frame')
    elif current_mode == "emotion":
        return Response(generate_emotion_frames(),
                      mimetype='multipart/x-mixed-replace; boundary=frame')
    elif current_mode == "attendance":
        return Response(generate_attendance_frames(),
                      mimetype='multipart/x-mixed-replace; boundary=frame')
    else:
        # Return empty response or placeholder image
        return Response('', mimetype='text/plain')

@app.route('/capture_image', methods=['POST'])
def capture_image():
    global capture_count, current_frame, person_name
    
    with frame_lock:
        if current_frame is not None:
            # Create directory if it doesn't exist
            directory = os.path.join(DATASET_PATH, person_name)
            if not os.path.exists(directory):
                os.makedirs(directory)
            
            # Save the original color image for better face recognition
            img_path = os.path.join(directory, f"{person_name}_{capture_count}.jpg")
            cv2.imwrite(img_path, current_frame)
            
            capture_count += 1
            
            return jsonify({'status': 'success', 'count': capture_count})
    
    return jsonify({'status': 'error', 'message': 'No frame available'})

@app.route('/train_model', methods=['GET', 'POST'])
def train_model():
    if request.method == 'POST':
        train_type = request.form.get('train_type')
        train_scope = request.form.get('train_scope')
        specific_person = request.form.get('specific_person', '')
        
        if train_type == 'lbph':
            if train_lbph_model(train_scope, specific_person):
                flash('LBPH model trained successfully!', 'success')
            else:
                flash('Error training LBPH model', 'error')
        elif train_type == 'dlib':
            if train_dlib_model(train_scope, specific_person):
                flash('DLIB model trained successfully!', 'success')
            else:
                flash('Error training DLIB model', 'error')
        
        return redirect(url_for('dashboard'))
    
    # Get list of persons in dataset
    persons = []
    if os.path.exists(DATASET_PATH):
        persons = [p for p in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, p))]
    
    return render_template('train_model.html', persons=persons)

def train_lbph_model(train_scope, specific_person=None):
    try:
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        faces = []
        labels = []
        label_id = 0
        label_map = {}
        
        # Function to process a specific person
        def process_person(person_dir, person_name, label_id):
            for image_name in os.listdir(person_dir):
                if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    continue
                
                image_path = os.path.join(person_dir, image_name)
                face_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                
                if face_img is not None:
                    faces.append(face_img)
                    labels.append(label_id)
            
            return label_id + 1
        
        if train_scope == 'all':
            # Train on all persons in dataset
            for person_name in os.listdir(DATASET_PATH):
                person_dir = os.path.join(DATASET_PATH, person_name)
                
                if not os.path.isdir(person_dir):
                    continue
                
                label_map[label_id] = person_name
                label_id = process_person(person_dir, person_name, label_id)
        else:
            # Train on specific person
            if specific_person:
                person_dir = os.path.join(DATASET_PATH, specific_person)
                
                if os.path.isdir(person_dir):
                    label_map[label_id] = specific_person
                    process_person(person_dir, specific_person, label_id)
        
        # If no faces found, return False
        if not faces:
            return False
        
        # Train the model
        recognizer.train(faces, np.array(labels))
        
        # Save the model
        recognizer.write(MODEL_PATH_LBPH)
        np.save(LABEL_MAP_PATH, label_map)
        
        return True
    except Exception as e:
        print(f"Error training LBPH model: {e}")
        return False

def train_dlib_model(train_scope, specific_person=None):
    try:
        # Initialize variables to track progress
        known_encodings = []
        known_names = []
        totalImages = 0
        totalFaces = 0
        
        if train_scope == 'all':
            # Train on all people using the CNN model approach from newmodel.py
            print("Model being trained on the entire inventory")
            for person_name in os.listdir(DATASET_PATH):
                person_dir = os.path.join(DATASET_PATH, person_name)
                
                if not os.path.isdir(person_dir):
                    print(f"Skipping non-directory: {person_dir}")
                    continue
                
                print(f"Processing images for: {person_name}")
                print(f"Files in {person_dir}: {os.listdir(person_dir)}")
                
                for image_name in os.listdir(person_dir):
                    image_path = os.path.join(person_dir, image_name)
                    
                    if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        print(f"Skipping non-image file: {image_name}")
                        continue
                    
                    print(f"Processing: {image_name}")
                    
                    try:
                        image = face_recognition.load_image_file(image_path)
                        # Use CNN model for better accuracy
                        face_locations = face_recognition.face_locations(image, model='cnn')
                        encodings = face_recognition.face_encodings(image, face_locations)
                        
                        # Visualize face detection (for debugging)
                        image_cv = cv2.imread(image_path)
                        
                        for top, right, bottom, left in face_locations:
                            cv2.rectangle(image_cv, (left, top), (right, bottom), (0, 255, 0), 2)
                        
                        if len(encodings) > 0:
                            print(f"Face detected in {image_name}.")
                            known_encodings.append(encodings[0])
                            known_names.append(person_name)
                            totalImages += 1
                            totalFaces += 1
                        else:
                            print(f"No face detected in {image_name}")
                    
                    except Exception as e:
                        print(f"Error processing {image_name}: {e}")
        else:
            # Train on specific person
            if specific_person:
                # First load existing model if it exists
                if os.path.exists(MODEL_PATH_DLIB):
                    with open(MODEL_PATH_DLIB, "rb") as f:
                        known_encodings, known_names = pickle.load(f)
                
                person_dir = os.path.join(DATASET_PATH, specific_person)
                
                if not os.path.exists(person_dir):
                    print(f"No directory found for {specific_person}. Make sure the folder exists in Dataset.")
                    return False
                
                print(f"Processing images for: {specific_person}")
                print(f"Files in {person_dir}: {os.listdir(person_dir)}")
                
                for image_name in os.listdir(person_dir):
                    image_path = os.path.join(person_dir, image_name)
                    
                    if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        print(f"Skipping non-image file: {image_name}")
                        continue
                    
                    print(f"Processing: {image_name}")
                    
                    try:
                        image = face_recognition.load_image_file(image_path)
                        face_locations = face_recognition.face_locations(image, model='cnn')
                        encodings = face_recognition.face_encodings(image, face_locations)
                        
                        # Display the image and mark detected faces
                        image_cv = cv2.imread(image_path)
                        
                        for top, right, bottom, left in face_locations:
                            cv2.rectangle(image_cv, (left, top), (right, bottom), (0, 255, 0), 2)
                        
                        if len(encodings) > 0:
                            print(f"Face detected in {image_name}.")
                            known_encodings.append(encodings[0])
                            known_names.append(specific_person)
                            totalImages += 1
                            totalFaces += 1
                        else:
                            print(f"No face detected in {image_name}")
                    
                    except Exception as e:
                        print(f"Error processing {image_name}: {e}")
        
        # If no encodings found, return False
        if not known_encodings:
            return False
        
        # Save the model
        with open(MODEL_PATH_DLIB, "wb") as f:
            pickle.dump((known_encodings, known_names), f)
        
        print(f"Model trained on {len(set(known_names))} people using {totalImages} images ({totalFaces} faces detected) and saved as {MODEL_PATH_DLIB}!")
        return True
        
    except Exception as e:
        print(f"Error training DLIB model: {e}")
        return False

@app.route('/start_detection')
def start_detection():
    global is_capturing, current_mode
    
    # Start camera if not already started
    start_camera()
    is_capturing = True
    current_mode = "detection"
    
    return render_template('detection.html')

@app.route('/start_emotion_detection')
def start_emotion_detection():
    global is_capturing, current_mode, mood_label
    
    # Reset mood label
    mood_label = "Analyzing..."
    # Start camera if not already started
    start_camera()
    is_capturing = True
    current_mode = "emotion"
    
    return render_template('emotion_detection.html')

@app.route('/start_attendance_system')
def start_attendance_system():
    global is_capturing, current_mode, marked_names
    
    # Reset attendance marked names
    marked_names = set()
    init_attendance_file()
    
    # Start camera if not already started
    start_camera()
    is_capturing = True
    current_mode = "attendance"
    
    return render_template('attendance_system.html')

@app.route('/stop_capture')
def stop_capture():
    global is_capturing
    
    is_capturing = False
    release_camera()
    
    return redirect(url_for('applications'))

@app.route('/check_model')
def check_model():
    has_lbph = os.path.exists(MODEL_PATH_LBPH) and os.path.exists(LABEL_MAP_PATH)
    has_dlib = os.path.exists(MODEL_PATH_DLIB)
    
    return jsonify({
        'has_lbph': has_lbph,
        'has_dlib': has_dlib
    })

@app.route('/face_recognition')
def face_recognition_menu():
    return render_template('face_recognition.html')

@app.route('/get_current_emotion')
def get_current_emotion():
    global mood_label, emotion_scores, gesture_detected
    
    # Create response with the current emotion
    response = {
        'emotion': mood_label,
        'emotion_scores': emotion_scores,
        'gesture': gesture_detected,
        'timestamp': time.time()
    }
    
    return jsonify(response)

@app.route('/get_attendance_data')
def get_attendance_data():
    attendance_data = []
    if os.path.exists(attendance_file):
        with open(attendance_file, "r") as f:
            csv_reader = csv.reader(f)
            next(csv_reader)  # Skip header row
            for row in csv_reader:
                if len(row) >= 2:
                    attendance_data.append({
                        "name": row[0],
                        "time": row[1]
                    })
    
    return jsonify({
        "attendance": attendance_data,
        "total_count": len(marked_names)
    })

@app.route('/get_intruder_images')
def get_intruder_images():
    intruder_images = []
    if os.path.exists(intruder_folder):
        for filename in os.listdir(intruder_folder):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                intruder_images.append(filename)
    
    return jsonify({
        "intruder_images": intruder_images,
        "count": len(intruder_images)
    })

if __name__ == '__main__':
    app.run(debug=True)