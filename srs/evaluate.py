"""
Test the trained 3-class model on the test folder and print precision,
recall, F1 and the confusion matrix. Also saves the confusion matrix picture.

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

WEIGHTS = "/content/drive/MyDrive/walksafe_runs/cls_final_v2/weights/best.pt"
TEST_DIR = "/content/dataset_v2/test"
# YOLO sorts class folders alphabetically, so the ids follow this order
CLASSES = ["Encroached", "NotFootpath", "Unencroached"]


def main():
    model = YOLO(WEIGHTS)
    print("Model classes:", model.names)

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
    plt.savefig("confusion_matrix_v2.png", dpi=150)


if __name__ == "__main__":
    main()
