"""Обучение новой сети. Тестовая выборка в цикле не используется."""
import argparse
import csv
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from config import IMAGENET, PREPROCESS, RUNS, get_device
from dataset import make_loader, prepare, split_data
from model import MODEL_NAMES, build_model


def arguments(argv=None):
    choice = argparse.ArgumentParser(add_help=False)
    choice.add_argument("--model", choices=list(MODEL_NAMES), default="cnn", help="архитектура")
    selected, _ = choice.parse_known_args(argv)
    parser = argparse.ArgumentParser(parents=[choice], description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--name", required=True, help="имя новой папки в runs")
    parser.add_argument("--epochs", type=int, default=30, help="максимум эпох")
    parser.add_argument("--batch-size", type=int, default=64, help="фотографий в батче")
    parser.add_argument("--workers", type=int, default=2, help="процессов загрузки")
    parser.add_argument("--lr", type=float, default=0.001, help="скорость обучения")
    parser.add_argument("--weight-decay", type=float, default=0.0001, help="регуляризация AdamW")
    parser.add_argument("--patience", type=int, default=7, help="эпох без улучшения val_loss")
    parser.add_argument("--seed", type=int, default=42, help="начальное число генераторов")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="доля валидации")
    parser.add_argument("--dropout", type=float, default=0.4, help="вероятность отключения")
    parser.add_argument("--size", type=int, default=PREPROCESS["size"], help="сторона изображения")
    parser.add_argument("--flip", type=float, default=0.5, help="вероятность отражения")
    parser.add_argument("--rotation", type=float, default=8, help="предел поворота в градусах")
    parser.add_argument("--jitter", type=float, default=0.1, help="амплитуда изменения цвета")
    parser.add_argument("--freeze-epochs", type=int, default=0, help="эпох обучения только классификатора")
    parser.add_argument("--erasing", type=float, default=0, help="вероятность стирания участка изображения")
    parser.add_argument("--backbone-lr", type=float, default=0.00005, help="скорость основной части на этапе B")
    parser.add_argument("--classifier-lr", type=float, default=0.0003, help="скорость классификатора на этапе B")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="сглаживание меток при обучении")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False, help="смешанная точность CUDA")
    if selected.model != "cnn":
        parser.set_defaults(epochs=40, batch_size=32, patience=10, dropout=0.3, size=224,
                            jitter=0.15, freeze_epochs=5, label_smoothing=0.1, amp=True)
    if selected.model == "efficientnet_b0":
        parser.set_defaults(epochs=50, weight_decay=0.001, patience=12, dropout=0.4,
                            jitter=0.2, erasing=0.15)
    args = parser.parse_args(argv)
    if not 0 <= args.erasing <= 1:
        parser.error("Вероятность стирания должна быть от 0 до 1")
    if args.model != "cnn" and args.val_fraction != 0.2:
        parser.error("Предобученные сети используют готовое разбиение main с долей 0.2")
    if args.model == "cnn" and args.freeze_epochs:
        parser.error("Заморозка доступна только для предобученных сетей")
    if args.freeze_epochs < 0 or min(args.backbone_lr, args.classifier_lr) <= 0 or not 0 <= args.label_smoothing < 1:
        parser.error("Проверьте длительность заморозки, скорости обучения и сглаживание")
    if not args.name or Path(args.name).name != args.name or args.name == "..":
        parser.error("Укажите простое имя запуска без пути")
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.workers < 0 or args.size < 16:
        parser.error("Проверьте число эпох, размер батча, patience, workers и размер изображения")
    if not (0 < args.val_fraction < 1 and 0 <= args.dropout < 1 and 0 <= args.flip <= 1):
        parser.error("Проверьте долю валидации, dropout и вероятность отражения")
    if args.lr <= 0 or min(args.weight_decay, args.rotation, args.jitter) < 0:
        parser.error("Проверьте скорость обучения, регуляризацию, поворот и цвет")
    return args


def setup_stage(model, args, frozen):
    """В момент разморозки создаём новый AdamW с двумя группами параметров."""
    model.requires_grad_(not frozen)
    classifier = model.fc if args.model == "resnet18" else model.classifier
    if frozen:
        classifier.requires_grad_(True)
        params = classifier.parameters()
    elif args.model != "cnn":
        head = set(classifier.parameters())
        backbone = [p for p in model.parameters() if p not in head]
        params = [{"params": backbone, "lr": args.backbone_lr},
                  {"params": classifier.parameters(), "lr": args.classifier_lr}]
    else:
        params = model.parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if not frozen and args.model != "cnn":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.freeze_epochs
        )
    return optimizer, scheduler


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, frozen=False):
    training = optimizer is not None
    if training:
        model.train()
        if frozen:
            # В EfficientNet также отключаем случайное пропускание остаточных блоков.
            if hasattr(model, "features"):
                model.features.eval()
            # requires_grad не блокирует обновление статистик BatchNorm.
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
    else:
        model.eval()
    total_loss = correct = count = 0
    # Валидация не строит граф градиентов и не изменяет веса.
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad()
            # На валидации оставляем полную точность для сравнения с CNN.
            with torch.autocast("cuda", enabled=scaler is not None):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                if scaler is None:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

            # Последний батч может быть меньше остальных.
            count += len(labels)
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / count, correct / count


def plot_history(history, best_epoch, folder):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    epochs = [row["epoch"] for row in history]
    for metric, title in [("loss", "Средняя ошибка (Loss)"), ("accuracy", "Доля верных ответов (Accuracy)")]:
        fig = Figure(figsize=(8, 5), layout="constrained")
        ax = fig.subplots()
        for split, label in [("train", "Обучение"), ("val", "Валидация")]:
            values = [row[f"{split}_{metric}"] for row in history]
            ax.plot(epochs, values, "o-", label=label, markersize=4)
        ax.axvline(best_epoch, linestyle="--", color="green", label=f"Минимум val_loss, эпоха {best_epoch}")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set(xlabel="Эпоха", ylabel=title)
        ax.grid(alpha=0.2)
        ax.legend()
        fig.savefig(folder / f"{metric}.png", dpi=150)

    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    ax.plot(epochs, [r["classifier_lr"] for r in history], "o-", label="Классификатор", markersize=3)
    ax.plot(epochs, [r["backbone_lr"] for r in history], "--", label="Свёрточные слои")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(xlabel="Эпоха", ylabel="Скорость обучения")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(folder / "learning_rate.png", dpi=150)


def main():
    args = arguments()
    folder = RUNS / args.name
    if folder.exists():
        raise SystemExit(f"{folder} уже существует. Выберите другое --name.")
    prepare()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    hardware = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("Устройство", hardware, flush=True)
    transfer = args.model != "cnn"
    settings = dict(IMAGENET if transfer else PREPROCESS, size=args.size)
    augmentation = {"flip": args.flip, "rotation": args.rotation, "jitter": args.jitter,
                    "erasing": args.erasing}
    folder.mkdir(parents=True)
    train, val, classes = split_data(settings, augmentation, args.val_fraction, args.seed,
                                     folder / "split.csv", reuse=transfer)
    train_loader = make_loader(train, args.batch_size, args.workers, device, shuffle=True)
    val_loader = make_loader(val, args.batch_size, args.workers, device)

    model = build_model(args.model, len(classes), args.dropout, pretrained=transfer).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Всего параметров {params}, train {len(train)}, validation {len(val)}", flush=True)
    scaler = torch.amp.GradScaler("cuda") if args.amp and device.type == "cuda" else None
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()
    config = dict(vars(args), preprocess=settings, device=hardware, parameters=params, optimizer="AdamW",
                  amp_active=scaler is not None, scheduler="CosineAnnealingLR" if transfer else None,
                  split_source="runs/main/split.csv" if transfer else "stratified",
                  weights={"resnet18": "ResNet18_Weights.DEFAULT",
                           "efficientnet_b0": "EfficientNet_B0_Weights.DEFAULT"}.get(args.model))
    for name, data in [("config", config), ("classes", classes)]:
        (folder / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    best_loss = float("inf")
    best_epoch = 0
    best_accuracy = -1
    stale_epochs = 0
    history = []
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as file:
        for epoch in range(1, args.epochs + 1):
            frozen = epoch <= args.freeze_epochs
            if epoch == 1 or epoch == args.freeze_epochs + 1:
                optimizer, scheduler = setup_stage(model, args, frozen)
                print("Обучаемых параметров", sum(p.numel() for p in model.parameters() if p.requires_grad))
            backbone_lr = 0.0 if frozen else optimizer.param_groups[0]["lr"]
            classifier_lr = optimizer.param_groups[-1]["lr"]
            start = perf_counter()
            train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, scaler, frozen)
            val_loss, val_acc = run_epoch(model, val_loader, val_criterion, device)
            if scheduler is not None:
                scheduler.step()
            seconds = perf_counter() - start
            row = dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                       val_loss=val_loss, val_accuracy=val_acc, seconds=seconds,
                       backbone_lr=backbone_lr, classifier_lr=classifier_lr)
            if epoch == 1:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            history.append(row)
            print(f"Эпоха {epoch}/{args.epochs} | train loss {train_loss:.4f} accuracy {train_acc:.2%} "
                  f"| val loss {val_loss:.4f} accuracy {val_acc:.2%} | {seconds:.1f} с", flush=True)

            checkpoint = dict(architecture=args.model, state_dict=model.state_dict(), epoch=epoch, classes=classes,
                              preprocess=settings, dropout=args.dropout)
            torch.save(checkpoint, folder / "last.pth")
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                stale_epochs = 0
                torch.save(checkpoint, folder / "best.pth")
            elif not frozen:
                stale_epochs += 1
            if val_acc > best_accuracy:
                best_accuracy = val_acc
                torch.save(checkpoint, folder / "best_accuracy.pth")
            plot_history(history, best_epoch, folder)
            if stale_epochs >= args.patience:
                print("Ранняя остановка")
                break
    print(f"Лучшая эпоха {best_epoch}, val_loss {best_loss:.4f}. Результаты в {folder}")
    if transfer and args.name == args.model:
        from compare import compare
        compare()


if __name__ == "__main__":
    main()
