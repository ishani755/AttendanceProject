print("Script started!")

try:
    print("Importing libraries...")
    from deepface import DeepFace
    import os
    import pickle
    import numpy as np
    print("✅ All libraries imported")
except Exception as e:
    print(f"❌ Import error: {e}")
    exit()

print("=" * 60)
print("TRAINING FACE RECOGNITION MODEL (DeepFace)")
print("=" * 60)

known_encodings = []
known_names = []
dataset_path = 'dataset'

print(f"\nLooking for students in: {dataset_path}")

# Check if dataset folder exists
if not os.path.exists(dataset_path):
    print(f"❌ Folder '{dataset_path}' not found!")
    exit()

# Get student folders
try:
    all_items = os.listdir(dataset_path)
    students = [f for f in all_items if os.path.isdir(os.path.join(dataset_path, f))]
except Exception as e:
    print(f"❌ Error reading dataset folder: {e}")
    exit()

if len(students) == 0:
    print("❌ No student folders found in dataset/")
    print("Current contents of dataset/:")
    for item in os.listdir(dataset_path):
        print(f"  - {item}")
    exit()

print(f"\n✅ Found {len(students)} students:")
for name in students:
    print(f"   - {name}")

print("\n⚠️  First run will download AI models (~100 MB)")
print("Press Ctrl+C to cancel\n")

input("Press ENTER to start training...")

print("\nStarting training...\n")

total = 0
failed = 0

for student in students:
    folder = os.path.join(dataset_path, student)
    
    # Get image files
    try:
        all_files = os.listdir(folder)
        images = [f for f in all_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    except Exception as e:
        print(f"❌ Error reading folder {student}: {e}")
        continue
    
    if len(images) == 0:
        print(f"⚠️  No images found in {student}/")
        continue
    
    print(f"Processing {student} ({len(images)} images):")
    
    for img_name in images:
        img_path = os.path.join(folder, img_name)
        
        print(f"  {img_name}... ", end="", flush=True)
        
        try:
            # Generate face embedding
            embedding_objs = DeepFace.represent(
                img_path=img_path,
                model_name='Facenet512',
                enforce_detection=True,
                detector_backend='opencv'
            )
            
            if len(embedding_objs) == 0:
                print("❌ No face")
                failed += 1
                continue
            
            # Get embedding
            embedding = embedding_objs[0]['embedding']
            
            # Store
            known_encodings.append(embedding)
            known_names.append(student)
            total += 1
            print("✅")
            
        except Exception as e:
            print(f"❌ {str(e)[:50]}")
            failed += 1

print("\n" + "=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)

if total == 0:
    print("❌ No faces were successfully encoded!")
    print("Check that:")
    print("  - Images contain visible faces")
    print("  - Images are not corrupted")
    print("  - Faces are front-facing")
    exit()

print(f"Students: {len(students)}")
print(f"Successfully encoded: {total}")
print(f"Failed: {failed}")

# Save model
print("\nSaving model...")
os.makedirs('trained_data', exist_ok=True)

try:
    with open('trained_data/face_encodings_deepface.pkl', 'wb') as f:
        pickle.dump({
            'encodings': known_encodings,
            'names': known_names,
            'model': 'Facenet512'
        }, f)
    print("✅ Model saved to: trained_data/face_encodings_deepface.pkl")
except Exception as e:
    print(f"❌ Error saving model: {e}")
    exit()

# Per-student breakdown
print("\n" + "=" * 60)
print("PER-STUDENT BREAKDOWN")
print("=" * 60)

from collections import Counter
name_counts = Counter(known_names)

for name, count in name_counts.items():
    print(f"   {name}: {count} photos")

print("\n✅ Training complete!")
print("Next: Run recognize_live_deepface.py")