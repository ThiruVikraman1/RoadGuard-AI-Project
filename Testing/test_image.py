from ultralytics import YOLO

model = YOLO(r"D:\HOPE AI\Deep Learning\Road Guard AI Project\Saved Models\best.pt")  # Trained model path

model.predict(
    source=r"D:\HOPE AI\Deep Learning\Road Guard AI Project\Testing\Testing inputs",  # testing images path
    conf=0.30,
    save=True,
    project=r"D:\HOPE AI\Deep Learning\Road Guard AI Project\Testing",
    name="Testing outputs",
    exist_ok=True,
)
print("Done!")