import os
from ultralytics import YOLO

WEIGHTS = "/content/drive/MyDrive/walksafe_runs/cls_final_v1/weights/best.pt"
TEST_DIR = "/content/dataset_final/test"
CLASSES = ["Encroached", "Unencroached"]  # same order as the model's class ids


def main():
    model = YOLO(WEIGHTS)

    y_true, y_pred = [], []
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(TEST_DIR, cls)
        for name in os.listdir(folder):
            result = model.predict(os.path.join(folder, name), verbose=False)[0]
            y_true.append(idx)
            y_pred.append(result.probs.top1)

    correct = sum(t == p for t, p in zip(y_true, y_pred))
    print("Test images:", len(y_true))
    print("Test accuracy:", round(correct / len(y_true), 3))


if __name__ == "__main__":
    main()
