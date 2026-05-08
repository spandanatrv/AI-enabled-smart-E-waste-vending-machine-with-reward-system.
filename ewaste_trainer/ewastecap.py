import cv2
import os
import time

# 1. Folder to save images
root = "ewaste_webcam_data"
classes = ["mouse", "mobile", "pcb", "battery"]

# 2. Webcam
cam_index = 0
cap = cv2.VideoCapture(cam_index)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

# 3. Create folders
for cls in classes:
    cls_dir = os.path.join(root, cls)
    if not os.path.isdir(cls_dir):
        os.makedirs(cls_dir)

print("Classes:", classes)
print("Press:")
print("  s → save snapshot")
print("  n → next class")
print("  q → quit")

cls_idx = 0
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    current_cls = classes[cls_idx]
    text = f"CLASS: {current_cls} | Press s to save, n to next, q to quit"
    cv2.putText(frame, text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Capture from webcam", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):  # Save snapshot
        cls_dir = os.path.join(root, current_cls)
        img_path = os.path.join(cls_dir, f"{current_cls}_{count}.jpg")
        cv2.imwrite(img_path, frame)
        print(f"Saved {img_path}")
        count += 1

        # Show saved frame briefly
        cv2.putText(frame, "SAVED", (100, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.imshow("Capture from webcam", frame)
        cv2.waitKey(300)

    elif key == ord('n'):  # Next class
        cls_idx = (cls_idx + 1) % len(classes)
        count = 0
        print(f"Switched to class: {classes[cls_idx]}")

    elif key == ord('q'):  # Quit
        break

cap.release()
cv2.destroyAllWindows()