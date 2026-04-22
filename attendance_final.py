import cv2
import pickle
import numpy as np
from datetime import datetime
import os

print("Starting camera...")

# Quick load
with open('trained_data/face_encodings_deepface.pkl', 'rb') as f:
    data = pickle.load(f)
    known_encodings = np.array(data['encodings'])
    known_names = data['names']

# Camera IMMEDIATELY
cap = cv2.VideoCapture(0)
print("✅ Camera ready! (Google Sheets will connect in background)\n")

# Load other stuff in background
marked_today = set()

# Lazy imports
gspread_loaded = False
sheet = None

def connect_sheets():
    global sheet, gspread_loaded
    if not gspread_loaded:
        print("Connecting to Google Sheets...")
        import gspread
        from oauth2client.service_account import ServiceAccountCredentials
        
        scope = ['https://spreadsheets.google.com/feeds',
                 'https://www.googleapis.com/auth/drive']
        creds = ServiceAccountCredentials.from_json_keyfile_name('credentials.json', scope)
        client = gspread.authorize(creds)
        sheet = client.open('Student Attendance').sheet1
        gspread_loaded = True
        print("✅ Connected to Sheets\n")

DeepFace = None
ai_loaded = False

def load_ai():
    global DeepFace, ai_loaded
    if not ai_loaded:
        print("Loading AI...")
        from deepface import DeepFace as DF
        DeepFace = DF
        ai_loaded = True
        print("✅ AI ready\n")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

frame_count = 0
current_display = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    if frame_count % 30 == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            if not ai_loaded:
                load_ai()
            if not gspread_loaded:
                connect_sheets()
        
        current_display = {}
        
        for idx, (x, y, w, h) in enumerate(faces):
            if not ai_loaded:
                current_display[idx] = {
                    'bbox': (x, y, w, h),
                    'label': 'Loading AI...',
                    'color': (255, 165, 0)
                }
                continue
            
            face_img = frame[y:y+h, x:x+w]
            cv2.imwrite('temp.jpg', face_img)
            
            try:
                emb = DeepFace.represent(
                    img_path='temp.jpg',
                    model_name='Facenet512',
                    enforce_detection=False,
                    detector_backend='skip'
                )[0]['embedding']
                
                sims = np.dot(known_encodings, emb) / (
                    np.linalg.norm(known_encodings, axis=1) * np.linalg.norm(emb)
                )
                
                best = np.argmax(sims)
                
                if sims[best] > 0.45:
                    name = known_names[best]
                    
                    if name not in marked_today and sheet:
                        now = datetime.now()
                        sheet.append_row([
                            name,
                            now.strftime("%Y-%m-%d"),
                            now.strftime("%H:%M:%S"),
                            "Present"
                        ])
                        marked_today.add(name)
                        print(f"✅ {name}")
                        color = (0, 255, 0)
                        label = f"{name} ✓"
                    else:
                        color = (0, 255, 255)
                        label = f"{name}"
                else:
                    color = (0, 0, 255)
                    label = "Unknown"
                
                current_display[idx] = {'bbox': (x, y, w, h), 'label': label, 'color': color}
            except:
                current_display[idx] = {'bbox': (x, y, w, h), 'label': '...', 'color': (128, 128, 128)}
    
    for face in current_display.values():
        x, y, w, h = face['bbox']
        cv2.rectangle(frame, (x, y), (x+w, y+h), face['color'], 3)
        cv2.putText(frame, face['label'], (x+5, y-10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.putText(frame, f'Marked: {len(marked_today)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    cv2.imshow('Attendance', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if os.path.exists('temp.jpg'):
    os.remove('temp.jpg')

print(f"\nMarked: {marked_today}")