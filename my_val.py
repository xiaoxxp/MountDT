from ultralytics import RTDETR

if __name__ == "__main__":
    model = RTDETR("")
    model.val(data="", imgsz=640, split="test")
