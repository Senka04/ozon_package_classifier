"""Streamlit app: batch classification of box photos with ResNet18."""
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from src.feature_extraction import build_transforms
from src.model import load_checkpoint

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pth"

CLASS_LABELS = {
    "intact": "Целая коробка",
    "damaged": "Повреждённая коробка",
}
CLASS_COLORS = {
    "intact": "#16803c",
    "damaged": "#c62828",
}
SUPPORTED_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

st.set_page_config(
    page_title="Классификация коробок",
    page_icon="📦",
    layout="wide",
)

st.title("📦 Классификация состояния коробок")
st.write(
    "Загрузите одну или несколько фотографий. "
    "Модель ResNet18 определит, целая коробка или повреждённая."
)

with st.sidebar:
    st.header("Настройки")
    threshold = st.slider(
        "Порог уверенности (%)",
        min_value=50,
        max_value=99,
        value=70,
        step=1,
        help="Если вероятность предсказанного класса ниже порога, результат будет отмечен как требующий проверки.",
    )

if not MODEL_PATH.is_file():
    st.error(
        f"Не найдена модель: `{MODEL_PATH}`. "
        "Поместите обученный файл best_model.pth в папку models."
    )
    st.stop()


@st.cache_resource
def get_model(checkpoint_path: str, modified_time: float, device_name: str):
    return load_checkpoint(checkpoint_path, device_name)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, class_names = get_model(
    str(MODEL_PATH), MODEL_PATH.stat().st_mtime, str(device)
)
preprocess = build_transforms(training=False)

uploaded_files = st.file_uploader(
    "Выберите фотографии коробок",
    type=SUPPORTED_TYPES,
    accept_multiple_files=True,
)

if uploaded_files:
    st.subheader(f"Результаты: {len(uploaded_files)} изображений")

    # Three image cards per row, retaining the selected order.
    for start in range(0, len(uploaded_files), 3):
        row_files = uploaded_files[start:start + 3]
        columns = st.columns(3, gap="large")

        for column, uploaded in zip(columns, row_files):
            with column:
                try:
                    image = Image.open(uploaded).convert("RGB")
                    tensor = preprocess(image).unsqueeze(0).to(device)

                    with torch.inference_mode():
                        probabilities = model(tensor).softmax(dim=1)[0].cpu()

                    predicted_index = int(probabilities.argmax().item())
                    predicted_class = class_names[predicted_index]
                    confidence = float(probabilities[predicted_index].item())
                    color = CLASS_COLORS.get(predicted_class, "#455a64")
                    label = CLASS_LABELS.get(predicted_class, predicted_class)
                    needs_review = confidence * 100 < threshold

                    st.image(image, use_container_width=True)

                    if needs_review:
                        st.warning(
                            f"⚠️ Низкая уверенность: {confidence:.1%}. "
                            "Рекомендуется проверить вручную."
                        )
                    else:
                        st.markdown(
                            f"""
                            <div style="
                                border: 2px solid {color};
                                border-radius: 9px;
                                padding: 10px 12px;
                                margin: 4px 0 10px 0;
                                background: {color}14;
                            ">
                                <div style="font-weight:700;color:{color};font-size:1.05rem">
                                    {label}
                                </div>
                                <div style="font-size:1.45rem;font-weight:700;color:{color}">
                                    Уверенность: {confidence:.1%}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.caption(uploaded.name)

                    # Show both class probabilities as percentages.
                    st.write("Вероятности:")
                    for index, name in enumerate(class_names):
                        probability = float(probabilities[index].item())
                        display_name = CLASS_LABELS.get(name, name)
                        st.progress(probability, text=f"{display_name}: {probability:.1%}")

                except Exception as error:
                    st.error(f"Не удалось обработать {uploaded.name}: {error}")
else:
    st.info("Загрузите фотографии через поле выше — результаты появятся по три в строке.")

st.caption(
    "Важно: ResNet18 классифицирует фотографию целиком. "
    "Она не определяет координаты повреждения и не рисует рамку вокруг него."
)
