from deepface import DeepFace
import cv2
import pickle
import numpy as np
import os

print("=" * 60)
print("LIVE FACE RECOGNITION (DeepFace)")
print("=" * 60)

# ================= LOAD MODEL =================
model_file = 'trained_data/face_encodings_deepface.pkl'

if not os.path.exists(model_file):
    print(f"❌ Model file not found: {model_file}")
    print("Run train_model_deepface.py first!")
    exit()

print("\n📂 Loading trained model...")
with open(model_file, 'rb') as f:
    data = pickle.load(f)
    known_encodings = data['encodings']
    known_names = data['names']

print(f"✅ Loaded {len(known_encodings)} encodings")

known_encodings = np.array(known_encodings)

# ================= CAMERA =================
print("\n📹 Opening camera...")

cap = cv2.VideoCapture(0)   # 🔥 change to 0 / 1 / 2 if needed
print("Camera opened:", cap.isOpened())

if not cap.isOpened():
    print("❌ Camera not accessible!")
    exit()

# ================= FACE DETECTOR =================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

print("\n✅ System ready!")
print("Press Q to quit\n")

frame_count = 0
process_every_n_frames = 5
current_faces = []

# ================= MAIN LOOP =================
while True:
    ret, frame = cap.read()

    if not ret:
        print("❌ Failed to grab frame")
        break

    frame_count += 1

    # Process every few frames (for speed)
    if frame_count % process_every_n_frames == 0:

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.1, 4)

        current_faces = []

        for (x, y, w, h) in faces:
            face_region = frame[y:y+h, x:x+w]

            temp_path = "temp.jpg"
            cv2.imwrite(temp_path, face_region)

            try:
                embedding_objs = DeepFace.represent(
                    img_path=temp_path,
                    model_name='Facenet512',
                    enforce_detection=False,
                    detector_backend='skip'
                )

                if len(embedding_objs) > 0:
                    embedding = np.array(embedding_objs[0]["embedding"])

                    similarities = []
                    for known in known_encodings:
                        sim = np.dot(embedding, known) / (
                            np.linalg.norm(embedding) * np.linalg.norm(known)
                        )
                        similarities.append(sim)

                    best_idx = np.argmax(similarities)
                    best_score = similarities[best_idx]

                    if best_score > 0.5:
                        name = known_names[best_idx]
                        color = (0, 255, 0)
                        confidence = best_score * 100
                    else:
                        name = "Unknown"
                        color = (0, 0, 255)
                        confidence = 0

                    current_faces.append((x, y, w, h, name, confidence, color))

            except Exception as e:
                print("DeepFace error:", e)

            if os.path.exists(temp_path):
                os.remove(temp_path)

    # ================= DRAW =================
    for (x, y, w, h, name, conf, color) in current_faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        label = name if name == "Unknown" else f"{name} ({conf:.1f}%)"

        cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)
        cv2.putText(frame, label, (x+5, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ================= DISPLAY =================
    cv2.putText(frame, "Press Q to quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ================= CLEANUP =================
cap.release()
cv2.destroyAllWindows()

print("\n✅ Recognition stopped")