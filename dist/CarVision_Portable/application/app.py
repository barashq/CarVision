"""Локальная демонстрация CarVision."""
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from inference import load, predict

RESULTS = Path(__file__).resolve().parents[1] / "results"
EXPERIMENTS = {"main": "CNN · main", "experiment2": "CNN · experiment2",
               "resnet18": "ResNet18", "efficientnet_b0": "EfficientNet-B0"}


@st.cache_resource
def cached_model():
    return load()


def main():
    st.set_page_config(page_title="CarVision", page_icon="🚗")
    st.title("CarVision")
    st.write("Распознавание марки автомобиля по фотографии")
    st.info("Сеть всегда выбирает среди известных марок и может ошибаться на других брендах.")
    st.caption("EfficientNet-B0 · best.pth · CPU")
    photo = st.file_uploader("Загрузите фотографию", type=["jpg", "jpeg", "png", "webp"])
    if photo is not None:
        try:
            with Image.open(photo) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Не удалось прочитать изображение. Выберите другой файл.")
        else:
            st.image(image, width="stretch")
            st.subheader("Три марки с наибольшими оценками softmax")
            for brand, score in predict(image, cached_model()):
                st.progress(score, text=f"{brand} · {score:.2%}")

    with st.expander("Графики обучения"):
        name = st.selectbox("Эксперимент", list(EXPERIMENTS), index=3, format_func=EXPERIMENTS.get)
        for key in ["loss", "accuracy", "learning_rate"]:
            path = RESULTS / name / f"{key}.png"
            if path.exists():
                st.image(path.read_bytes(), width="stretch")
    with st.expander("Результаты тестирования и матрица ошибок"):
        final = RESULTS / "efficientnet_b0"
        st.write("EfficientNet-B0 · 1 961 фотография")
        st.code((final / "report.txt").read_text(encoding="utf-8"), language=None)
        st.image((final / "confusion_matrix.png").read_bytes(), width="stretch")
    with st.expander("Сравнение четырёх экспериментов"):
        folder = RESULTS / "comparison4"
        for key in ["val_accuracy", "val_loss", "train_accuracy", "train_loss"]:
            st.image((folder / f"{key}.png").read_bytes(), width="stretch")


if __name__ == "__main__":
    main()
