import cv2
from ultralytics import YOLO
import serial
import time


# 1. Load your trained model
model = YOLO("runs/classify/ewaste_2class/weights/best.pt")  # e.g., runs/classify/ewaste_4class/weights/best.pt


# 2. Webcam
CAM_INDEX = 0


# 3. Serial (Arduino)
SERIAL_PORT = "COM3"      # change to your Arduino port
BAUD_RATE = 115200

# 4. E‑waste class names (must match training)
EWASTE_CLASSES = ["mobile", "battery", "pcb", "mouse"]


# --- Open webcam
cap = cv2.VideoCapture(CAM_INDEX)
if not cap.isOpened():
    print("Error: Cannot open webcam.")
    exit()


# --- Open serial to Arduino
def open_serial():
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)  # let Arduino reset
        return ser
    except Exception as e:
        print("Serial error:", e)
        return None


ser = open_serial()
print("Starting e‑waste detector (press SPACE to capture, 'q' to quit).")


while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Show live preview
    cv2.imshow("E‑waste Detection (SPACE = snap, 'q' = quit)", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    # --- Capture snapshot when spacebar is pressed
    if key == ord(" ") or key == 32:
        print("📸 Snapshot taken, running AI...")

        results = model(frame)
        found_ewaste = False

        if results and results[0].probs:
            top_class_id = int(results[0].probs.top1)
            top_class_name = results[0].names[top_class_id]
            conf = float(results[0].probs.top1conf)

            print(f"Class: {top_class_name}, Confidence: {conf:.3f}")

            if top_class_name in EWASTE_CLASSES and conf >= 0.5:
                found_ewaste = True

        # --- If valid e‑waste, send OPEN_DOOR to Arduino
        if found_ewaste and ser:
            print(f"Valid {top_class_name} detected -> sending OPEN_DOOR")
            try:
                ser.write(b"OPEN_DOOR\n")
            except Exception as e:
                print("Serial write error:", e)

        # Optional: show top label on frame
        label = f"{top_class_name} {conf:.2f}" if found_ewaste else "No e‑waste"
        cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("E‑waste Detection (SPACE = snap, 'q' = quit)", frame)


cap.release()
cv2.destroyAllWindows()
if ser:
    ser.close()