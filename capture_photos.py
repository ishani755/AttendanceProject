import cv2
import os

# Get name
name = input("Enter your name (no spaces, use underscore): ").strip()
if not name:
    print("Name cannot be empty!")
    exit()

# Create folder
folder = os.path.join('dataset', name)
os.makedirs(folder, exist_ok=True)

print(f"\n✅ Saving photos to: {folder}")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Cannot open camera!")
    exit()

count = 0

print("\n📸 INSTRUCTIONS:")
print("  - Position face in frame")
print("  - Press 'S' to save photo")
print("  - Capture 5-10 photos from different angles")
print("  - Press 'Q' when done")
print("\n⚠️  IMPORTANT: Click on the camera window first!")
print("   Then press keys on your keyboard\n")

input("Press ENTER to start camera...")

# Create window and make it active
window_name = 'Capture Photos - Click Here First!'
cv2.namedWindow(window_name)

# Force window to front
cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    
    # Draw rectangle around face
    face_detected = False
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        face_detected = True
    
    # Instructions overlay
    height = frame.shape[0]
    
    if face_detected:
        cv2.putText(frame, f'Photos: {count} | Press S to Save', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(frame, 'NO FACE DETECTED', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.putText(frame, 'Press Q to Quit', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    
    # Big message in center
    if count == 0:
        cv2.putText(frame, 'CLICK THIS WINDOW, THEN PRESS S', 
                    (int(frame.shape[1]/2 - 300), int(height/2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    cv2.imshow(window_name, frame)
    
    # Wait for key press (increased wait time)
    key = cv2.waitKey(100) & 0xFF  # Increased from 1 to 100
    
    # Save on 'S' or 's' press
    if (key == ord('s') or key == ord('S')) and face_detected:
        count += 1
        filename = os.path.join(folder, f'{name}_{count}.jpg')
        cv2.imwrite(filename, frame)
        print(f"✅ Saved: {name}_{count}.jpg")
        
        # Flash effect
        flash = frame.copy()
        flash[:] = (255, 255, 255)
        cv2.imshow(window_name, flash)
        cv2.waitKey(300)
    
    # Quit on 'Q' or 'q'
    if key == ord('q') or key == ord('Q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"\n✅ Captured {count} photos for {name}")
print(f"Location: {folder}")

if count < 3:
    print("⚠️  Warning: Less than 3 photos! Capture 5-10 for better accuracy")
else:
    print("✅ Good! You have enough photos for training")