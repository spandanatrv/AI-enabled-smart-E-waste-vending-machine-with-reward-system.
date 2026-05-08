import cv2
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO
import serial
import time
import threading

# 1. Load your trained model
MODEL_PATH = "runs/classify/ewaste_2class/weights/best.pt"  # change to your model
try:
    model = YOLO(MODEL_PATH)
except Exception as e:
    print(f"Model load failed: {e}")
    model = None

# 2. Webcam
CAM_INDEX = 0

# 3. Serial (Arduino)
SERIAL_PORT = "COM3"      # change to your Arduino port
BAUD_RATE = 115200

# 4. E‑waste class names
EWASTE_CLASSES = ["mobile", "battery", "pcb", "mouse"]

# 5. Points per class
POINTS_MAP = {
    "mobile": 20,
    "battery": 35,
    "pcb": 50,
    "mouse": 25
}

# 6. Global app state
class AppState:
    def __init__(self):
        self.ser = None
        self.running = False
        self.cap = None
        self.reward_class = ""
        self.reward_points = 0
        self.show_reward = False
        self.last_cmd = ""

app_state = AppState()

# 7. Open serial
def open_serial():
    if app_state.ser:
        return

    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        app_state.ser = ser
        app_state.last_cmd = "Connected"
        update_status()
    except Exception as e:
        print("Serial error:", e)
        messagebox.showerror("Error", f"Serial error: {e}")

# 8. Close serial
def close_serial():
    if app_state.ser:
        try:
            app_state.ser.close()
            app_state.ser = None
            app_state.last_cmd = "Disconnected"
            update_status()
        except Exception as e:
            print("Serial close error:", e)

# 9. Send command to Arduino
def send_command(cmd: str):
    if app_state.ser:
        try:
            app_state.ser.write(f"{cmd}\n".encode())
            app_state.last_cmd = cmd
            update_status()
        except Exception as e:
            app_state.last_cmd = "Send error"
            print("Serial write error:", e)

# 10. Serial reader (background thread)
def serial_reader():
    while app_state.running:
        try:
            if app_state.ser and app_state.ser.in_waiting > 0:
                line = app_state.ser.readline().decode().strip()
                app_state.last_cmd = line
                update_status()
        except:
            pass
        time.sleep(0.1)

# 11. Update status labels
def update_status():
    status_label.config(
        text=f"Status: {app_state.last_cmd}"
    )
    if app_state.ser:
        conn_label.config(text="✅ Connected")
    else:
        conn_label.config(text="❌ Disconnected")

# 12. Start webcam capture
def start_webcam():
    if app_state.running:
        return

    app_state.cap = cv2.VideoCapture(CAM_INDEX)
    if not app_state.cap.isOpened():
        messagebox.showerror("Error", "Cannot open webcam.")
        return

    app_state.running = True
    if "serial_thread" not in app_state.__dict__:
        app_state.serial_thread = threading.Thread(target=serial_reader, daemon=True)
        app_state.serial_thread.start()

    update_frame()

# 13. Stop webcam capture
def stop_webcam():
    app_state.running = False
    if app_state.cap:
        app_state.cap.release()
        app_state.cap = None

# 14. Update frame loop (Tkinter / OpenCV)
def update_frame():
    if not app_state.running or not app_state.cap:
        return

    ret, frame = app_state.cap.read()
    if not ret:
        stop_webcam()
        return

    # Resize frame to fit Tkinter label
    frame = cv2.resize(frame, (640, 400))
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --- Classification (SPACE is simulated by a button now)
    if capture_triggered.get():
        capture_triggered.set(False)
        if model:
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

            label = f"{top_class_name} {conf:.2f}" if found_ewaste else "No e‑waste"
            label_text.set(f"Prediction: {label}")

            if found_ewaste:
                points = POINTS_MAP.get(top_class_name, 0)
                reward_text.set(f"You earned {points} points for {top_class_name}!")
                send_command("OPEN_DOOR")

                app_state.reward_class = top_class_name
                app_state.reward_points = points
                app_state.show_reward = True
        else:
            label_text.set("Model not loaded!")

    # --- Show reward text on frame
    if app_state.show_reward:
        reward_str = f"You earned {app_state.reward_points} points for {app_state.reward_class}!"
        cv2.putText(frame_rgb, reward_str, (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    # Convert to Tkinter image
    img = Image.fromarray(frame_rgb)
    imgtk = ImageTk.PhotoImage(image=img)

    video_label.imgtk = imgtk
    video_label.configure(image=imgtk)

    # Call next frame after 10 ms
    if app_state.running:
        video_label.after(10, update_frame)

# 15. Capture on button press (SPACE equivalent)
def trigger_capture():
    capture_triggered.set(True)

# 16. Tkinter GUI layout
root = tk.Tk()
root.title("E‑waste Vending Door Dashboard")
root.geometry("1000x600")

# Global toggle for capture
capture_triggered = tk.BooleanVar(value=False)

# Left panel: controls
left_frame = ttk.Frame(root, padding=10)
left_frame.pack(side="left", fill="y", padx=10, pady=10)

ttk.Label(left_frame, text="E‑waste Vending Door", font=("Arial", 14, "bold")).pack(pady=10)

# Buttons
ttk.Button(left_frame, text="Connect to Arduino", command=open_serial).pack(pady=5)
ttk.Button(left_frame, text="Disconnect", command=close_serial).pack(pady=5)
ttk.Button(left_frame, text="Start Camera", command=start_webcam).pack(pady=5)
ttk.Button(left_frame, text="Stop Camera", command=stop_webcam).pack(pady=5)

ttk.Button(left_frame, text="Take Snapshot & Detect",
           command=trigger_capture).pack(pady=10)

# Status labels
status_label = ttk.Label(left_frame, text="Status: ---")
status_label.pack(pady=5)

conn_label = ttk.Label(left_frame, text="⚠️ Not connected")
conn_label.pack(pady=5)

# Prediction label
label_text = tk.StringVar(value="Prediction: ---")
ttk.Label(left_frame, textvariable=label_text).pack(pady=5)

# Reward label (summary)
reward_text = tk.StringVar(value="No reward yet.")
ttk.Label(left_frame, textvariable=reward_text, foreground="orange").pack(pady=10)

# Right panel: video feed
right_frame = ttk.Frame(root)
right_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)

video_label = ttk.Label(right_frame)
video_label.pack(padx=10, pady=10)

ttk.Label(right_frame, text="Live Camera Feed (OpenCV + Tkinter)").pack(pady=5)

# Cleanup on close
def on_closing():
    stop_webcam()
    close_serial()
    root.destroy()

root.protocol("WM_DELETE_WINDOW", on_closing)

# Start main loop
root.mainloop()