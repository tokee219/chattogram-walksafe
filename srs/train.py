"""
Fine-tune a pretrained YOLOv8n classification model on the 3-class dataset
(Encroached, NotFootpath, Unencroached).

Run in Colab (GPU is faster, CPU also works):
    python src/train.py
The best weights are saved to Google Drive in:
    walksafe_runs/cls_final_v2/weights/best.pt
"""
from ultralytics import YOLO

DATA = "/content/dataset_v2"
PROJECT = "/content/drive/MyDrive/walksafe_runs"
NAME = "cls_final_v2"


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

    # check the best model on the validation images
    metrics = model.val()
    print("Validation accuracy:", metrics.top1)


if __name__ == "__main__":
    main()
