from ultralytics import YOLO

model = YOLO("yolov8n-cls.pt")

model.train(
    data="C:/Users/shrad/OneDrive/Desktop/project/datasets/ewaste_dataset",
    epochs=100,
    imgsz=224,
    batch=16,
    name="mouse_mobile_pcb_battery_4class"
)