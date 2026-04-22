import os
from PIL import Image

dataset_path = "dataset"

print("Fixing images...")

for person in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person)
    
    if not os.path.isdir(person_path):
        continue
    
    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)
        
        try:
            img = Image.open(img_path).convert("RGB")
            img.save(img_path, "JPEG")
            print(f"Fixed: {img_name}")
        except Exception as e:
            print(f"Error fixing {img_name}: {e}")

print("Done fixing images!")