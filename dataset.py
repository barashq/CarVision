"""Подготовка данных, разбиение и отдельная проверка исходных фотографий."""
import csv
import hashlib
import shutil
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import DATA, ROOT, RUNS


def prepare():
    # Готовые данные только читаем. Исходную папку сохраняем.
    if DATA.exists():
        if not all((DATA / s).is_dir() for s in ("train", "test")):
            raise RuntimeError("Неполная папка data. Проверьте train и test.")
        return

    source = ROOT / "CarBrands10"
    with TemporaryDirectory(dir=ROOT) as temp:
        target = Path(temp) / "data"
        if source.is_dir():
            for split in ("train", "test"):
                shutil.copytree(source / split, target / split)
        else:
            with zipfile.ZipFile(ROOT / "CarBrands10.zip") as archive:
                for entry in archive.infolist():
                    parts = entry.filename.replace("\\", "/").split("/")
                    if parts[0] == "CarBrands10":
                        parts = parts[1:]
                    if entry.is_dir():
                        continue
                    if (len(parts) != 3 or parts[0] not in ("train", "test")
                            or any(p in ("", ".", "..") or ":" in p for p in parts)
                            or not parts[-1].lower().endswith((".jpg", ".jpeg"))):
                        raise ValueError(f"Недопустимый путь в архиве {entry.filename}")
                    path = target.joinpath(*parts)
                    if not path.resolve().is_relative_to(target.resolve()):
                        raise ValueError(entry.filename)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as src, path.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
        for split in ("train", "test"):
            if not (target / split).is_dir():
                raise ValueError(f"Отсутствует {split}")
        target.rename(DATA)


def read_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def transform(settings, augmentation=None):
    size = settings["size"]
    if "resize" not in settings:
        steps = [transforms.Resize((size, size))]
    elif augmentation:
        steps = [transforms.RandomResizedCrop(size, scale=(0.8, 1.0))]
    else:
        steps = [transforms.Resize(settings["resize"]), transforms.CenterCrop(size)]
    if augmentation:
        jitter = augmentation["jitter"]
        steps.extend([
            transforms.RandomHorizontalFlip(augmentation["flip"]),
            transforms.RandomRotation(augmentation["rotation"]),
            transforms.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter),
        ])
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(settings["mean"], settings["std"]),
    ])
    if augmentation and augmentation.get("erasing", 0) > 0:
        steps.append(transforms.RandomErasing(p=augmentation["erasing"]))
    return transforms.Compose(steps)


def saved_split(dataset):
    """Восстанавливаем порядок снимков и сверяем предыдущие эксперименты."""
    source = RUNS / "main" / "split.csv"
    if source.read_bytes() != (RUNS / "experiment2" / "split.csv").read_bytes():
        raise ValueError("Разбиения main и experiment2 различаются.")
    resnet_split = RUNS / "resnet18" / "split.csv"
    if resnet_split.exists() and source.read_bytes() != resnet_split.read_bytes():
        raise ValueError("Разбиения main и resnet18 различаются.")
    remaining = {Path(path).relative_to(ROOT).as_posix(): i
                 for i, (path, _) in enumerate(dataset.samples)}
    groups = {"train": [], "validation": []}
    with source.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            path = row["path"]
            index = remaining.pop(path, None)
            if index is None:
                raise ValueError(f"Файл отсутствует или повторяется в разбиении {path}")
            label = dataset.targets[index]
            if int(row["label"]) != label or row["brand"] != dataset.classes[label]:
                raise ValueError(f"Изменилась метка {path}")
            groups[row["split"]].append(index)
    if remaining or not all(groups.values()):
        raise ValueError("Состав данных не совпадает с исходным разбиением.")
    return groups["train"], groups["validation"]


def split_data(settings, augmentation, fraction, seed, csv_path, reuse=False):
    from sklearn.model_selection import train_test_split

    train = datasets.ImageFolder(DATA / "train", transform(settings, augmentation), loader=read_rgb)
    val = datasets.ImageFolder(DATA / "train", transform(settings), loader=read_rgb)
    if train.samples != val.samples:
        raise RuntimeError("Список фотографий изменился во время чтения.")

    # Сохраняем пропорции марок при разбиении. Файлы остаются на месте.
    if reuse:
        train_ids, val_ids = saved_split(train)
    else:
        train_ids, val_ids = train_test_split(
            range(len(train)), test_size=fraction, random_state=seed, stratify=train.targets
        )
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "path", "label", "brand"])
        for name, ids in [("train", train_ids), ("validation", val_ids)]:
            for index in ids:
                path, label = train.samples[index]
                writer.writerow([name, Path(path).relative_to(ROOT).as_posix(), label, train.classes[label]])
    return Subset(train, train_ids), Subset(val, val_ids), train.classes


def make_loader(dataset, batch_size, workers, device, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, persistent_workers=workers > 0,
                      pin_memory=device.type == "cuda")


def audit():
    prepare()
    train = datasets.ImageFolder(DATA / "train")
    test = datasets.ImageFolder(DATA / "test")
    if train.class_to_idx != test.class_to_idx:
        raise ValueError("Разные марки или порядок меток в train и test")
    a, b = Counter(train.targets), Counter(test.targets)
    print("Марка           train test")
    for brand, label in train.class_to_idx.items():
        print(f"{brand:15} {a[label]:5} {b[label]:4}")
    print(f"Всего           {len(train):5} {len(test):4}")

    seen = {}
    duplicates = 0
    for dataset in (train, test):
        for path, _ in dataset.samples:
            try:
                read_rgb(path)
            except Exception as error:
                raise ValueError(f"Ошибка чтения {path}") from error
            digest = hashlib.sha256(Path(path).read_bytes()).digest()
            if dataset is train:
                seen[digest] = path
            elif digest in seen:
                print("Точное совпадение", seen[digest], path)
                duplicates += 1
    print("Все изображения читаются. Совпадений train и test", duplicates)


if __name__ == "__main__":
    audit()
