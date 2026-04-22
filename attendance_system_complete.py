from deepface import DeepFace
import cv2
import pickle
import numpy as np
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from datetime import datetime, date
import os

print("=" * 60)
print("SMART ATTENDANCE SYSTEM")
print("=" * 60)

# ============================================================
# 1. LOAD FACE RECOGNITION MODEL
# ============================================================

print("\n[1/3] Loading face recognition model...")
with open('trained_data/face_encodings_deepface.pkl', 'rb') as f:
    data = pickle.load(f)
    known_encodings = np.array(data['encodings'])
    known_names = data['names']

unique_students = list(set(known_names))
print(f"✅ Loaded {len(known_encodings)} encodings for {len(unique_students)} students")

# ============================================================
# 2. CONNECT TO GOOGLE SHEETS
# ============================================================

print("\n[2/3] Connecting to Google Sheets...")

scope = [
    'https://spreadsheets.google.com/feeds',
    'https://www.googleapis.com/auth/drive'
]

try:
    creds = ServiceAccountCredentials.from_json_keyfile_name('credentials.json', scope)
    client = gspread.authorize(creds)
    sheet = client.open('Student Attendance').sheet1
    print("✅ Connected to Google Sheets")
except Exception as e:
    print(f"❌ Error: {e}")
    print("Run test_sheets.py first to verify setup")
    exit()

# Ensure headers exist
try:
    headers = sheet.row_values(1)
    if not headers or headers != ['Name', 'Date', 'Time', 'Status']:
        sheet.insert_row(['Name', 'Date', 'Time', 'Status'], 1)
except:
    sheet.insert_row(['Name', 'Date', 'Time', 'Status'], 1)

# ============================================================
# 3. ATTENDANCE TRACKING
# ============================================================

print("\n[3/3] Initializing attendance tracker...")

marked_today = set()
today_date = date.today().strftime("%Y-%m-%d")

# Load today's attendance from sheet
try:
    all_records = sheet.get_all_records()
    for record in all_records:
        if record.get('Date') == today_date:
            marked_today.add(record.get('Name'))
    
    if len(marked_today) > 0:
        print(f"✅ Found {len(marked_today)} students already marked today:")
        for name in marked_today:
            print(f"   - {name}")
    else:
        print("✅ No attendance marked yet today")
except:
    print("✅ Starting fresh attendance")

def mark_attendance(name):
    """Mark attendance for a student"""
    global marked_today
    
    # Check if already marked
    if name in marked_today:
        return False, "Already marked"
    
    # Get current time
    now = datetime.now()
    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")
    
    # Determine status (customize these times for your schedule)
    hour = now.hour
    minute = now.minute
    
    # Class starts at 9:00 AM
    if hour < 9:
        status = "Early"
    elif hour == 9 and minute <= 10:
        status = "Present"
    else:
        status = "Late"
    
    # Add to Google Sheets
    try:
        row_data = [name, current_date, current_time, status]
        sheet.append_row(row_data)
        
        marked_today.add(name)
        
        print(f"\n✅ ATTENDANCE MARKED:")
        print(f"   Name: {name}")
        print(f"   Time: {current_time}")
        print(f"   Status: {status}")
        
        return True, status
    except Exception as e:
        print(f"\n❌ Error marking attendance: {e}")
        return False, "Error"

# ============================================================
# 4. START CAMERA & RECOGNITION
# ============================================================

print("\n" + "=" * 60)
print("SYSTEM ACTIVE")
print("=" * 60)
print("\n📸 Stand in front of camera to mark attendance")
print("🟢 Green box = Recognized & Marked")
print("🟡 Yellow box = Already Marked Today")
print("🔴 Red box = Unknown Person")
print("\n📊 Press 'Q' to quit\n")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot access camera!")
    exit()

frame_count = 0
process_every = 15  # Process every 15th frame
current_faces = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # Process faces
    if frame_count % process_every == 0:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        current_faces = {}
        
        for idx, (x, y, w, h) in enumerate(faces):
            face_img = frame[y:y+h, x:x+w]
            cv2.imwrite('temp_face.jpg', face_img)
            
            try:
                emb = DeepFace.represent(
                    img_path='temp_face.jpg',
                    model_name='Facenet512',
                    enforce_detection=False,
                    detector_backend='skip'
                )[0]['embedding']
                
                # Compare
                similarities = np.dot(known_encodings, emb) / (
                    np.linalg.norm(known_encodings, axis=1) * np.linalg.norm(emb)
                )
                
                best_idx = np.argmax(similarities)
                if similarities[best_idx] > 0.4:  # Threshold
                    name = known_names[best_idx]
                    conf = similarities[best_idx] * 100
                    
                    # Try to mark attendance
                    marked, status = mark_attendance(name)
                    
                    if marked:
                        color = (0, 255, 0)  # Green
                        label = f"{name} - {status}"
                    else:
                        color = (0, 255, 255)  # Yellow
                        label = f"{name} (Already marked)"
                else:
                    name = "Unknown"
                    conf = 0
                    color = (0, 0, 255)  # Red
                    label = "Unknown"
                
                current_faces[idx] = {
                    'bbox': (x, y, w, h),
                    'label': label,
                    'color': color
                }
            except:
                current_faces[idx] = {
                    'bbox': (x, y, w, h),
                    'label': 'Unknown',
                    'color': (0, 0, 255)
                }
    
    # Draw results
    for face_data in current_faces.values():
        x, y, w, h = face_data['bbox']
        label = face_data['label']
        color = face_data['color']
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.rectangle(frame, (x, y-30), (x+w, y), color, -1)
        cv2.putText(frame, label, (x+5, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Stats overlay
    cv2.putText(frame, f'Marked Today: {len(marked_today)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, 'Press Q to Quit', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow('Attendance System', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if os.path.exists('temp_face.jpg'):
    os.remove('temp_face.jpg')

# Final summary
print("\n" + "=" * 60)
print("SESSION SUMMARY")
print("=" * 60)
print(f"Total students marked today: {len(marked_today)}")

if len(marked_today) > 0:
    print("\nAttendance list:")
    for name in sorted(marked_today):
        print(f"   ✓ {name}")

print("\n📈 View complete report at:")
print("   https://docs.google.com/spreadsheets/")
print("\n✅ System closed successfully")