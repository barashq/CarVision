"""Итоговая оценка лучшей эпохи на официальном test."""
import argparse
from pathlib import Path

import torch
from torchvision.datasets import ImageFolder

from config import DATA, get_device
from dataset import make_loader, read_rgb, transform
from model import MODEL_NAMES, load_model


def save_report(truth, predicted, classes, folder):
    from matplotlib.figure import Figure
    from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report

    labels = list(range(len(classes)))
    scores = classification_report(truth, predicted, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    lines = [f"Accuracy {accuracy_score(truth, predicted):.4f}",
             f"Macro F1 {scores['macro avg']['f1-score']:.4f}", "",
             "Марка           Precision    Recall        F1    Количество"]
    for brand in classes:
        row = scores[brand]
        lines.append(f"{brand:15} {row['precision']:9.4f} {row['recall']:9.4f} "
                     f"{row['f1-score']:9.4f} {int(row['support']):13}")
    report = "\n".join(lines)
    print(report)
    (folder / "report.txt").write_text(report, encoding="utf-8")

    fig = Figure(figsize=(11, 9), layout="constrained")
    ax = fig.subplots()
    ConfusionMatrixDisplay.from_predictions(
        truth, predicted, labels=labels, display_labels=classes, ax=ax,
        cmap="Blues", xticks_rotation=45, values_format="d", colorbar=False
    )
    ax.set(title="Матрица ошибок на тестовой выборке",
           xlabel="Предсказанная марка", ylabel="Истинная марка")
    fig.savefig(folder / "confusion_matrix.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="папка запуска")
    parser.add_argument("--cpu", action="store_true", help="оценить на CPU")
    parser.add_argument("--checkpoint", default="best.pth", choices=["best.pth", "best_accuracy.pth", "last.pth"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--overwrite", action="store_true", help="заменить существующий отчёт и матрицу")
    args = parser.parse_args()
    if not args.overwrite and any((args.run / name).exists() for name in ("report.txt", "confusion_matrix.png")):
        parser.error("Отчёт уже существует. Для замены укажите --overwrite.")
    device = torch.device("cpu") if args.cpu else get_device()
    model, classes, settings = load_model(args.run / args.checkpoint, device)
    print("Модель", MODEL_NAMES[model.architecture], "на", device, "вход", settings["size"])
    test = ImageFolder(DATA / "test", transform(settings), loader=read_rgb)
    if test.class_to_idx != {brand: i for i, brand in enumerate(classes)}:
        raise ValueError("Марки в test не совпадают с классами сети")
    loader = make_loader(test, args.batch_size, args.workers, device)
    truth, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device, non_blocking=True))
            truth.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).tolist())
    save_report(truth, predicted, classes, args.run)


if __name__ == "__main__":
    main()
