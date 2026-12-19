"""Предсказание трёх наиболее вероятных марок по одному фото."""
import argparse
from pathlib import Path

import torch

from config import RUNS, get_device
from dataset import read_rgb, transform
from model import MODEL_NAMES, load_model

WARNING = "Сеть всегда выбирает среди известных марок и может ошибаться на других брендах."
COMMAND = r".\.venv\Scripts\python.exe train.py --name main --epochs 30"


@torch.inference_mode()
def predict(image, loaded):
    model, classes, settings = loaded
    device = next(model.parameters()).device
    # Добавляем размерность батча, даже если на входе одна фотография.
    batch = transform(settings)(image).unsqueeze(0).to(device)
    probabilities = model(batch).softmax(dim=1)[0]
    scores, indices = probabilities.topk(3)
    return [(classes[i], score) for i, score in zip(indices.tolist(), scores.tolist())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="путь к фотографии")
    parser.add_argument("--run", type=Path, default=RUNS / "main", help="папка запуска")
    parser.add_argument("--cpu", action="store_true", help="загрузить веса и выполнить прогноз на CPU")
    parser.add_argument("--checkpoint", default="best.pth", choices=["best.pth", "best_accuracy.pth", "last.pth"])
    args = parser.parse_args()
    path = args.run / args.checkpoint
    if not path.is_file():
        raise SystemExit(f"Нет весов {path}. Команда основного обучения\n{COMMAND}")
    loaded = load_model(path, "cpu" if args.cpu else get_device())
    print("Модель", MODEL_NAMES[loaded[0].architecture], "на", next(loaded[0].parameters()).device)
    for brand, score in predict(read_rgb(args.image), loaded):
        print(f"{brand:15} {score:.2%}")
    print(WARNING)


if __name__ == "__main__":
    main()
