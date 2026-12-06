"""Nomor 3 - Membuat confusion matrix (Bintang).
Jalankan:  python confusionMatrix.py
Output: confusion_matrix.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from logregHujan import load_and_split
from perbandingan_model import DATA_PATH, load_models

UTAMA = ["Logistic Regression", "Random Forest", "Gradient Boosting"]


def main(path):
    _, X_te, _, y_te = load_and_split(path)
    models = load_models()

    for n in UTAMA:
        cm = confusion_matrix(y_te, models[n].predict(X_te))
        print(f"\n{n}  [[TN FP] [FN TP]]:\n{cm}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, n in zip(axes, UTAMA):
        ConfusionMatrixDisplay.from_estimator(
            models[n], X_te, y_te, display_labels=["Tidak Hujan", "Hujan"],
            cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(n)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("\nTersimpan: confusion_matrix.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_PATH)
