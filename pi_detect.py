from pathlib import Path

import cv2
from ultralytics import YOLO

# Load your custom trained weights
model = YOLO(str(Path(__file__).resolve().parent / "models" / "best.pt"))

# Initialize the camera (0 is typically the default USB webcam or libcamera module)
cap = cv2.VideoCapture(0)

# Optional: Set resolution lower (e.g., 640x480) to boost FPS on the Raspberry Pi 5
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Starting Raspberry Pi 5 Insect Detection... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab camera frame.")
        break

    # Run inference (verbose=False keeps terminal clean)
    results = model(frame, conf=0.5, verbose=False)

    # Print to terminal only when an insect is detected
    if len(results[0].boxes) > 0:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls_id]
            print(f"🎯 Detected: {class_name} | Confidence: {conf:.2f}")

    # Draw bounding boxes on the frame
    annotated_frame = results[0].plot()

    # Display the stream (requires Pi desktop environment or VNC)
    cv2.imshow("Raspberry Pi 5 - Insect Detection", annotated_frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
