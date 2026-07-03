import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import json
from pathlib import Path
from datetime import datetime

st.set_page_config(page_title="Face Mask Checker", layout="wide")

CLASS_NAMES = ["mask_weared_incorrect", "with_mask", "without_mask"]
MODEL_PATH = "models/squeezenet1_1.pth"
RESULTS_PATH = Path("results/results.json")

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

@st.cache_resource
def load_model():
    model = models.squeezenet1_1(weights=None)
    model.classifier[1] = nn.Conv2d(512, 3, kernel_size=1)
    model.num_classes = 3
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model

def predict(image, model):
    image = image.convert("RGB")
    x = transform(image).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        out = torch.flatten(out, 1)
        probs = torch.softmax(out, dim=1)[0]
        conf, idx = torch.max(probs, dim=0)
    return CLASS_NAMES[idx.item()], float(conf.item()), probs.tolist()

def save_result(filename, pred_class, confidence):
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    record = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename,
        "prediction": pred_class,
        "confidence": round(confidence, 4)
    }

    if RESULTS_PATH.exists():
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            history = json.load(f)
    else:
        history = []

    history.append(record)

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

st.title("Проверка маски на лице")
st.write("Загрузи изображение, и приложение определит один из трёх классов: маска, без маски, маска надета неправильно.")

if not Path(MODEL_PATH).exists():
    st.error(f"Не найден файл модели: {MODEL_PATH}")
    st.stop()

model = load_model()

uploaded_file = st.file_uploader("Выбери изображение", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Исходное изображение")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Результат модели")
        pred_class, confidence, probs = predict(image, model)

        st.success(f"Предсказанный класс: {pred_class}")
        st.write(f"Уверенность: {confidence:.2%}")

        df_probs = pd.DataFrame({
            "class": CLASS_NAMES,
            "probability": probs
        })
        st.bar_chart(df_probs.set_index("class"))

        save_result(uploaded_file.name, pred_class, confidence)

st.divider()
st.subheader("История запусков")

if RESULTS_PATH.exists():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)

    if history:
        df_hist = pd.DataFrame(history)
        st.dataframe(df_hist, use_container_width=True)
        st.write("Количество запусков:", len(df_hist))
    else:
        st.info("Пока нет результатов.")
else:
    st.info("Пока нет результатов.")
