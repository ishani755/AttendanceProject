import face_recognition
import os
import pickle
import cv2

print("=" * 60)
print("TRAINING FACE RECOGNITION MODEL")
print("=" * 60)

known_encodings = []
known_names = []

dataset_path = 'dataset'

# Get student folders
students = [f for f in os.listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, f))]

if len(students) == 0:
    print("❌ No student folders found!")
    exit()

print(f"\n Found {len(students)} students:")
for name in students:
    print(f"   - {name}")

print("\nTraining...")

total = 0
failed = 0

for student in students:
    folder = os.path.join(dataset_path, student)

    images = [f for f in os.listdir(folder)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    print(f"\n Processing {student}:")

    for img_name in images:
        img_path = os.path.join(folder, img_name)

        try:
            print(f"   Loading {img_name}...", end=" ")

            # Read image using OpenCV
            image = cv2.imread(img_path)

            if image is None:
                print("❌ Could not read image")
                failed += 1
                continue

            # Convert to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Detect face locations
            face_locations = face_recognition.face_locations(rgb_image, model="hog")

            # Encode faces
            encodings = face_recognition.face_encodings(rgb_image, face_locations)

            if len(encodings) == 0:
                print("❌ No face")
                failed += 1
                continue

            # Save encoding
            known_encodings.append(encodings[0])
            known_names.append(student)
            total += 1

            print("✅")

        except Exception as e:
            print(f"❌ {e}")
            failed += 1

# Save model
os.makedirs('trained_data', exist_ok=True)

with open('trained_data/face_encodings.pkl', 'wb') as f:
    pickle.dump({
        'encodings': known_encodings,
        'names': known_names
    }, f)

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
print(f"Students: {len(students)}")
print(f"Successfully encoded: {total}")
print(f"Failed: {failed}")
print("\n✅ Model saved successfully!")