from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model.predict(
    source="data/kitti/images/val/000000.png",
    save=True,
    project="results",
    name="baseline",
    conf=0.25
)
print("Done")
