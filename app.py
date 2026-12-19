"""Локальная демонстрация CarVision."""
import json

import streamlit as st

from config import RUNS, get_device
from dataset import read_rgb
from model import MODEL_NAMES, load_model
from predict import COMMAND, WARNING, predict


@st.cache_resource
def cached_model(path, modified, cpu):
    # При обновлении best.pth время изменения даст новый ключ кеша.
    return load_model(path, "cpu" if cpu else get_device())


def model_label(folder):
    config = folder / "config.json"
    data = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    architecture = MODEL_NAMES.get(data.get("model", folder.name), "CNN")
    return f"{architecture} · {folder.name}"


def main():
    st.set_page_config(page_title="CarVision", page_icon="🚗")
    st.title("CarVision")
    st.write("Распознавание марки автомобиля по фотографии")
    st.info(WARNING)
    paths = sorted(RUNS.glob("*/best.pth"), key=lambda p: (p.parent.name != "main", p.parent.name))
    if not paths:
        st.write("Весов пока нет. Выполните в PowerShell")
        st.code(COMMAND, language="powershell")
        return
    folder = st.selectbox("Модель и эксперимент", [p.parent for p in paths], format_func=model_label)
    files = [name for name in ("best.pth", "best_accuracy.pth", "last.pth") if (folder / name).is_file()]
    path = folder / st.selectbox("Веса", files)
    cpu = st.checkbox("Выполнять на CPU")
    if path.parent.name == "smoke":
        st.warning("Выбрано проверочное обучение на двух эпохах. Для основной сети выполните")
        st.code(COMMAND, language="powershell")
    photo = st.file_uploader("Загрузите фотографию", type=["jpg", "jpeg", "png", "webp"])
    if photo is None:
        return
    try:
        image = read_rgb(photo)
    except (OSError, ValueError):
        st.error("Не удалось прочитать изображение. Выберите другой файл.")
        return
    st.image(image, width="stretch")
    loaded = cached_model(path, path.stat().st_mtime_ns, cpu)
    st.subheader("Три марки с наибольшими оценками softmax")
    for brand, score in predict(image, loaded):
        st.progress(score, text=f"{brand} · {score:.2%}")


if __name__ == "__main__":
    main()
