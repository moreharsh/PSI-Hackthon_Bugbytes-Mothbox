from pathlib import Path

import cv2
from ultralytics import YOLO

# Load your successfully trained model weights
model = YOLO(str(Path(__file__).resolve().parent / "models" / "best.pt"))

# Open your laptop webcam
cap = cv2.VideoCapture(0)

print("Starting webcam detection with trained model... Press 'q' to quit. (Silent mode)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera.")
        break

    # Run inference with verbose=False to keep the console clean
    results = model(frame, conf=0.5, verbose=False)

    # Print to terminal only when an insect is detected
    if len(results[0].boxes) > 0:
        print(f"\n🎯 Detected {len(results[0].boxes)} insect(s)!")
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls_id]
            print(f"   -> Class: {class_name} | Confidence: {conf:.2f}")

    # Display the live window with bounding boxes drawn
    annotated_frame = results[0].plot()
    cv2.imshow("Laptop Webcam - Insect Detection", annotated_frame)

    # Press 'q' to exit the window
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
