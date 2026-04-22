import cv2
import pickle
import numpy as np
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from datetime import datetime, date
import os
import threading

print("🚀 FAST MODE STARTING...")

# Load encodings
print("Loading database...")
with open('trained_data/face_encodings_deepface.pkl', 'rb') as f:
    data = pickle.load(f)
    known_encodings = np.array(data['encodings'])
    known_names = data['names']
print(f"✅ {len(set(known_names))} students loaded")

# Connect to sheets in background thread
sheet = None
marked_today = set()
sheets_ready = False

def connect_sheets_background():
    global sheet, marked_today, sheets_ready
    try:
        scope = ['https://spreadsheets.google.com/feeds',
                 'https://www.googleapis.com/auth/drive']
        creds = ServiceAccountCredentials.from_json_keyfile_name('credentials.json', scope)
        client = gspread.authorize(creds)
        sheet = client.open('Student Attendance').sheet1
        
        # Load today's marked
        today = date.today().strftime("%Y-%m-%d")
        records = sheet.get_all_records()
        for r in records:
            if r.get('Date') == today:
                marked_today.add(r.get('Name'))
        
        sheets_ready = True
        print("✅ Google Sheets connected")
    except Exception as e:
        print(f"⚠️  Sheets error: {e}")

# Start sheets connection in background
threading.Thread(target=connect_sheets_background, daemon=True).start()

# Load DeepFace in background
DeepFace = None
ai_ready = False

def load_ai_background():
    global DeepFace, ai_ready
    try:
        from deepface import DeepFace as DF
        DeepFace = DF
        ai_ready = True
        print("✅ AI model loaded")
    except Exception as e:
        print(f"⚠️  AI error: {e}")

# Start AI loading in background
threading.Thread(target=load_ai_background, daemon=True).start()

# Camera starts IMMEDIATELY
print("📸 Starting camera...")
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera failed!")
    exit()

print("✅ CAMERA READY!\n")
print("=" * 60)
print("Stand in front of camera")
print("Press 'Q' to quit")
print("=" * 60)

frame_count = 0
current_faces = {}
recognition_cooldown = {}  # {name: frame_number}

def mark_attendance(name):
    """Mark attendance"""
    if name in marked_today:
        return False
    
    if not sheets_ready:
        print(f"⏳ {name} - Waiting for sheets...")
        return False
    
    try:
        now = datetime.now()
        sheet.append_row([
            name,
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            "Present"
        ])
        marked_today.add(name)
        print(f"\n✅ MARKED: {name} at {now.strftime('%H:%M:%S')}\n")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # Face detection every 20 frames
    if frame_count % 20 == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(100, 100))
        
        current_faces = {}
        
        for idx, (x, y, w, h) in enumerate(faces):
            
            # Skip if not ready
            if not ai_ready:
                current_faces[idx] = {
                    'bbox': (x, y, w, h),
                    'label': 'AI Loading...',
                    'color': (255, 165, 0)
                }
                continue
            
            # Extract face
            face_img = frame[y:y+h, x:x+w]
            cv2.imwrite('temp.jpg', face_img)
            
            try:
                # Generate embedding
                emb = DeepFace.represent(
                    img_path='temp.jpg',
                    model_name='Facenet512',
                    enforce_detection=False,
                    detector_backend='skip'
                )[0]['embedding']
                
                # Compare
                sims = np.dot(known_encodings, emb) / (
                    np.linalg.norm(known_encodings, axis=1) * np.linalg.norm(emb)
                )
                
                best_idx = np.argmax(sims)
                
                if sims[best_idx] > 0.45:
                    name = known_names[best_idx]
                    
                    # Check cooldown (don't spam recognition)
                    if name in recognition_cooldown:
                        if frame_count - recognition_cooldown[name] < 60:
                            # Still in cooldown
                            if name in marked_today:
                                color = (0, 255, 255)
                                label = f"{name} ✓"
                            else:
                                color = (0, 255, 0)
                                label = f"{name}"
                            
                            current_faces[idx] = {
                                'bbox': (x, y, w, h),
                                'label': label,
                                'color': color
                            }
                            continue
                    
                    # Try to mark
                    recognition_cooldown[name] = frame_count
                    
                    if mark_attendance(name):
                        color = (0, 255, 0)
                        label = f"{name} MARKED!"
                    else:
                        if name in marked_today:
                            color = (0, 255, 255)
                            label = f"{name} ✓"
                        else:
                            color = (255, 255, 0)
                            label = f"{name} (waiting)"
                else:
                    color = (0, 0, 255)
                    label = "Unknown"
                
                current_faces[idx] = {
                    'bbox': (x, y, w, h),
                    'label': label,
                    'color': color
                }
            except Exception as e:
                current_faces[idx] = {
                    'bbox': (x, y, w, h),
                    'label': 'Error',
                    'color': (128, 128, 128)
                }
    
    # Draw boxes
    for face in current_faces.values():
        x, y, w, h = face['bbox']
        label = face['label']
        color = face['color']
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
        
        # Label
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.7, 2)[0]
        cv2.rectangle(frame, (x, y-40), (x+label_size[0]+10, y), color, -1)
        cv2.putText(frame, label, (x+5, y-12),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 2)
    
    # Status bar
    status_h = 120
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (700, status_h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    # Stats
    cv2.putText(frame, f'Marked Today: {len(marked_today)}', (15, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    # System status
    status_y = 75
    if ai_ready:
        cv2.putText(frame, 'AI: Ready', (15, status_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    else:
        cv2.putText(frame, 'AI: Loading...', (15, status_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 1)
    
    if sheets_ready:
        cv2.putText(frame, 'Sheets: Connected', (200, status_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    else:
        cv2.putText(frame, 'Sheets: Connecting...', (200, status_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 1)
    
    cv2.putText(frame, 'Press Q to Quit', (15, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    cv2.imshow('Smart Attendance System', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if os.path.exists('temp.jpg'):
    os.remove('temp.jpg')

print("\n" + "=" * 60)
print("SESSION COMPLETE")
print("=" * 60)
print(f"Total marked: {len(marked_today)}")
if marked_today:
    for name in sorted(marked_today):
        print(f"  ✓ {name}")
print("=" * 60)