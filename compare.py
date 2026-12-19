"""Сравнение реальных историй обучения без обращения к тестовым данным."""
import csv
import json

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from config import RUNS

NAMES = {"main": "CNN · main", "experiment2": "CNN · experiment2",
         "resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0"}
METRICS = {
    "val_accuracy": "Точность на валидации",
    "val_loss": "Ошибка на валидации",
    "train_accuracy": "Точность при обучении",
    "train_loss": "Ошибка при обучении",
}


def compare():
    histories = {}
    summary = []
    for name in NAMES:
        path = RUNS / name / "history.csv"
        if not path.exists():
            print(f"Пока нет истории {name}")
            continue
        with path.open(encoding="utf-8-sig", newline="") as file:
            rows = [{k: float(r[k]) for k in ("epoch", "seconds", *METRICS)} for r in csv.DictReader(file)]
        if not rows:
            continue
        histories[name] = rows
        best_loss = min(rows, key=lambda r: r["val_loss"])
        best_acc = max(rows, key=lambda r: r["val_accuracy"])
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        weights = path.parent / "best.pth"
        summary.append({
            "run": name, "epochs": len(rows),
            "parameters": config["parameters"],
            "training_seconds": sum(row["seconds"] for row in rows),
            "best_pth_mib": weights.stat().st_size / (1024 ** 2),
            "max_train_accuracy": max(r["train_accuracy"] for r in rows),
            "min_train_loss": min(r["train_loss"] for r in rows),
            "max_val_accuracy": best_acc["val_accuracy"], "accuracy_epoch": int(best_acc["epoch"]),
            "min_val_loss": best_loss["val_loss"], "loss_epoch": int(best_loss["epoch"]),
            "val_accuracy_at_min_loss": best_loss["val_accuracy"],
        })

    if not summary:
        return
    # Сохраняем исходное сравнение трёх экспериментов без изменений.
    folder = RUNS / "comparison4"
    folder.mkdir(exist_ok=True)
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print("Эксперимент    Эпох   Max train acc   Max val acc   Min val loss   Acc при min loss   Параметры   Время, с   Вес, МиБ")
    for r in summary:
        print(f"{r['run']:14} {r['epochs']:4} {r['max_train_accuracy']:15.2%} "
              f"{r['max_val_accuracy']:13.2%} {r['min_val_loss']:14.4f} "
              f"{r['val_accuracy_at_min_loss']:17.2%} {r['parameters']:11d} "
              f"{r['training_seconds']:10.1f} {r['best_pth_mib']:10.2f}")

    for metric, title in METRICS.items():
        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        for name, rows in histories.items():
            ax.plot([r["epoch"] for r in rows], [r[metric] for r in rows],
                    label=NAMES[name], marker="." if len(rows) == 1 else None)
        if metric.endswith("accuracy"):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if metric == "train_loss" and histories.keys() & {"resnet18", "efficientnet_b0"}:
            ax.set_xlabel("Эпоха\nСглаживание меток у предобученных сетей влияет на ошибку обучения")
        else:
            ax.set_xlabel("Эпоха")
        ax.set_ylabel(title)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(folder / f"{metric}.png", dpi=150)
    print("Сравнение сохранено в", folder)


if __name__ == "__main__":
    compare()
