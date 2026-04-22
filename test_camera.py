import cv2

print("Opening camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot access camera!")
    print("Try changing VideoCapture(0) to VideoCapture(1)")
    exit()

print("✅ Camera working! Press Q to quit")

while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    cv2.putText(frame, "Press Q to Quit", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('Camera Test', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Test complete!")