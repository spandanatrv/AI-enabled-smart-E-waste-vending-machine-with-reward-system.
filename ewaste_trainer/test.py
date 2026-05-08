import cv2
from ultralytics import YOLO

# 1. Load your trained 4‑class e‑waste model
model = YOLO("runs/classify/mouse_mobile_pcb_battery_4class/weights/best.pt")

# 2. Webcam
cam_index = 0
cap = cv2.VideoCapture(cam_index)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

CONF_THRESH   = 0.7
VALID_CLASSES = ["mouse", "mobile", "pcb", "battery"]

print("4‑class e‑waste snapshot tester (no hardware, only print)")
print("Press SPACE to take snapshot, 'q' to quit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Show live feed to user
    cv2.putText(frame, "Press SPACE to take snapshot", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("4‑class snapshot tester", frame)

    # 3. Wait for key press
    key = cv2.waitKey(1) & 0xFF

    if key == ord(' '):  # SPACE key pressed
        print("📸 Snapshot taken...")

        snap = frame.copy()
        results = model(snap, imgsz=224)

        top_class_id = results[0].probs.top1
        top_conf      = results[0].probs.top1conf.item()
        top_name      = results[0].names[top_class_id]

        if top_name in VALID_CLASSES and top_conf >= CONF_THRESH:
            status = "✅ VALID e‑waste"
        else:
            status = "❌ INVALID (not e‑waste)"

        print(f"Class: {top_name:10} | Conf: {top_conf:.4f} | Status: {status}")

        # Optional: show result on screenq
        cv2.putText(snap, f"{top_name}: {top_conf:.2f} ({status.split()[0]})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Last snapshot result", snap)
        cv2.waitKey(2000)
        cv2.destroyWindow("Last snapshot result")

    elif key == ord('q'):  # Quit on 'q'
        break

cap.release()
cv2.destroyAllWindows()