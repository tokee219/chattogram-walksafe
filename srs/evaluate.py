"""
Test the trained model on the test folder and print precision, recall,
F1 and the confusion matrix. Also saves the confusion matrix as a picture.

Run in Colab:
    python src/evaluate.py
"""
import os

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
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

    print(classification_report(y_true, y_pred, target_names=CLASSES))
    print(confusion_matrix(y_true, y_pred))

    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=CLASSES)
    plt.savefig("confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
