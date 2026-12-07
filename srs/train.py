from ultralytics import YOLO

DATA = "/content/dataset_final"
PROJECT = "/content/drive/MyDrive/walksafe_runs"
NAME = "cls_final_v1"


def main():
    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=DATA,
        epochs=10,
        imgsz=224,
        batch=16,
        project=PROJECT,
        name=NAME,
    )


if __name__ == "__main__":
    main()
