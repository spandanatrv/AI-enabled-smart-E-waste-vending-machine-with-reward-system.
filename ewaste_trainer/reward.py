import cv2
from ultralytics import YOLO
import serial
import time

# 1. Load your trained model
model = YOLO("runs/classify/ewaste_2class/weights/best.pt")  # change path if needed

# 2. Webcam
CAM_INDEX = 0

# 3. Serial (Arduino)
SERIAL_PORT = "COM3"      # change to your Arduino port
BAUD_RATE = 115200

# 4. E‑waste class names (must match training)
EWASTE_CLASSES = ["mobile", "battery", "pcb", "mouse"]

# 5. Points for each e‑waste class
POINTS_MAP = {
    "mobile": 20,
    "battery": 35,
    "pcb": 50,
    "mouse": 25
}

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

# Variables to control reward display
show_reward = False
reward_class = ""
reward_points = 0
reward_frames = 0
REWARD_DISPLAY_FRAMES = 60  # display reward for ~1–2 seconds at 30 fps

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- Live preview (always show)
    window_name = "E‑waste Detection (SPACE = snap, 'q' = quit)"
    cv2.imshow(window_name, frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    # --- Capture snapshot when spacebar is pressed
    if key == ord(" ") or key == 32:
        print("📸 Snapshot taken, running AI...")

        results = model(frame)
        found_ewaste = False
        top_class_id = -1
        top_class_name = "No e‑waste"
        conf = 0.0

        if results and results[0].probs:
            top_class_id = int(results[0].probs.top1)
            top_class_name = results[0].names[top_class_id]
            conf = float(results[0].probs.top1conf)

            print(f"Class: {top_class_name}, Confidence: {conf:.3f}")

            if top_class_name in EWASTE_CLASSES and conf >= 0.5:
                found_ewaste = True

        # --- If valid e‑waste, send OPEN_DOOR and set reward
        if found_ewaste and ser:
            points = POINTS_MAP.get(top_class_name, 0)
            print(f"Valid {top_class_name} detected -> sending OPEN_DOOR (Points: {points})")
            try:
                ser.write(b"OPEN_DOOR\n")

                # Trigger reward display
                show_reward = True
                reward_class = top_class_name
                reward_points = points
                reward_frames = REWARD_DISPLAY_FRAMES

            except Exception as e:
                print("Serial write error:", e)

        # --- Optional: show top label on frame
        label = f"{top_class_name} {conf:.2f}" if found_ewaste else "No e‑waste"
        cv2.putText(frame, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(window_name, frame)

    # --- Show reward text for a few frames
    if show_reward and reward_frames > 0:
        reward_text = f"You earned {reward_points} points for {reward_class}!"
        cv2.putText(frame, reward_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
        cv2.imshow(window_name, frame)
        reward_frames -= 1
        if reward_frames == 0:
            show_reward = False

cap.release()
cv2.destroyAllWindows()
if ser:
    ser.close()