"""Streamlit inference app for the Deepfake Face Detection notebook.

Expects the exported checkpoints in models/:
    models/nn_best.pth
    models/cnn_best.pth
    models/resnet18_best.pth
and optionally test_metrics.csv next to this file.

The notebook uses one output logit with BCEWithLogitsLoss, and sigmoid(logit) = P(real)
because ImageFolder maps fake=0, real=1.
"""
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageOps, UnidentifiedImageError


st.set_page_config(page_title="Deepfake Face Detection", page_icon="🛡️", layout="wide")
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODEL_FILES = {
    "NN": "nn_best.pth",
    "CNN": "cnn_best.pth",
    "ResNet18": "resnet18_best.pth",
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def create_model(name: str) -> nn.Module:
    """Recreate the exact one-logit architectures from the training notebook."""
    if name == "NN":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(96 * 96 * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )
    if name == "CNN":
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * 12 * 12, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
    if name == "ResNet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    raise ValueError(f"Unknown model: {name}")


@st.cache_resource(show_spinner=False)
def load_model(name: str, checkpoint_path: str, last_modified: int) -> nn.Module:
    """Load and cache a notebook checkpoint; last_modified invalidates stale cache."""
    model = create_model(name)
    state_dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE)
    model.eval()
    return model


def get_transform(name: str):
    size = (224, 224) if name == "ResNet18" else (96, 96)
    steps = [transforms.Resize(size), transforms.ToTensor()]
    if name == "ResNet18":
        steps.append(transforms.Normalize(MEAN, STD))
    return transforms.Compose(steps)


def predict(name: str, image: Image.Image):
    checkpoint = MODELS_DIR / MODEL_FILES[name]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    model = load_model(name, str(checkpoint), checkpoint.stat().st_mtime_ns)
    tensor = get_transform(name)(image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        logit = model(tensor).reshape(-1)
        real_probability = torch.sigmoid(logit)[0].item()
    fake_probability = 1.0 - real_probability
    label = "real" if real_probability >= 0.5 else "fake"
    confidence = max(real_probability, fake_probability)
    return label, fake_probability, real_probability, confidence


st.title("🛡️ Deepfake Face Detection")
st.write("Classify a face image as **Real** or **Fake** using the trained NN, CNN, or ResNet18 model.")
st.caption(
    "Training data: the selected real-vs-fake face dataset. Predictions are model estimates, "
    "not proof of authenticity; performance on unseen generators and face swaps is not established."
)

available = [name for name, filename in MODEL_FILES.items() if (MODELS_DIR / filename).is_file()]
with st.sidebar:
    st.header("Settings")
    selected_model = st.selectbox("Choose model", list(MODEL_FILES), index=2)
    compare_all = st.checkbox("Compare all available models", value=False)
    st.caption(f"Running on: {DEVICE}")
    st.divider()
    st.write("**Checkpoint status**")
    for name, filename in MODEL_FILES.items():
        exists = (MODELS_DIR / filename).is_file()
        st.write(f"{'✅' if exists else '⚪'} {name} — `{filename}`")
    st.caption("Place the exported .pth files in the app/models/ folder.")

tab_detect, tab_metrics = st.tabs(["🔎 Detect an image", "📊 Test-set results"])
with tab_detect:
    source = st.radio("Image source", ["Upload image", "Take a photo"], horizontal=True)
    if source == "Upload image":
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
    else:
        uploaded = st.camera_input("Take a photo")

    if uploaded is None:
        st.info("Upload an image or take a photo to start.")
    else:
        try:
            if uploaded.size > 15 * 1024 * 1024:
                raise ValueError("Image is larger than 15 MB. Please upload a smaller image.")
            image = ImageOps.exif_transpose(Image.open(BytesIO(uploaded.getvalue()))).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"Could not process this image: {exc}")
            st.stop()

        left, right = st.columns([1, 1.1], gap="large")
        with left:
            st.image(image, caption="Input image", use_container_width=True)
        with right:
            st.write(f"**Selected model:** {selected_model}")
            if st.button("Analyze image", type="primary", use_container_width=True):
                models_to_run = available if compare_all else [selected_model]
                if not models_to_run:
                    st.error("No checkpoints found. Add the .pth files to the models/ folder.")
                elif not compare_all and selected_model not in available:
                    st.error(f"Missing checkpoint: models/{MODEL_FILES[selected_model]}")
                else:
                    results = []
                    with st.spinner("Analyzing image..."):
                        try:
                            for model_name in models_to_run:
                                label, fake_score, real_score, confidence = predict(model_name, image)
                                results.append({
                                    "Model": model_name,
                                    "Prediction": label.upper(),
                                    "Confidence (%)": round(confidence * 100, 2),
                                    "Fake score (%)": round(fake_score * 100, 2),
                                    "Real score (%)": round(real_score * 100, 2),
                                })
                        except Exception as exc:
                            st.error(f"Inference failed: {exc}")
                            st.info("Confirm that each checkpoint was exported from this exact notebook architecture.")
                            st.stop()

                    if len(results) == 1:
                        result = results[0]
                        st.subheader(f"Prediction: {result['Prediction']}")
                        st.metric("Model confidence (uncalibrated)", f"{result['Confidence (%)']:.2f}%")
                        st.write(f"Fake score: **{result['Fake score (%)']:.2f}%**")
                        st.progress(result["Fake score (%)"] / 100)
                        st.write(f"Real score: **{result['Real score (%)']:.2f}%**")
                        st.progress(result["Real score (%)"] / 100)
                    else:
                        st.subheader("Model comparison for this image")
                        st.dataframe(pd.DataFrame(results), hide_index=True, use_container_width=True)
                    st.warning(
                        "This demo does not verify that the image contains a face. Scores are uncalibrated, "
                        "and the models have not been shown to detect every AI generator or face-swap method."
                    )

with tab_metrics:
    st.subheader("Held-out test-set evaluation")
    st.caption("These are notebook test-set metrics, not measurements for the image uploaded above.")
    metrics_path = BASE_DIR / "test_metrics.csv"
    if metrics_path.is_file():
        try:
            metrics = pd.read_csv(metrics_path)
            if "Model" not in metrics.columns and len(metrics.columns) > 0:
                first_col = metrics.columns[0]
                if str(first_col).startswith("Unnamed"):
                    metrics = metrics.rename(columns={first_col: "Model"})
            st.dataframe(metrics, hide_index=True, use_container_width=True)
            if "Accuracy" in metrics.columns:
                accuracy = pd.to_numeric(metrics["Accuracy"], errors="coerce")
                chart = pd.DataFrame({"Accuracy (%)": accuracy * 100}, index=metrics.get("Model", metrics.index))
                st.bar_chart(chart)
        except Exception as exc:
            st.error(f"Could not read test_metrics.csv: {exc}")
    else:
        st.info("test_metrics.csv was not found. Export it from the notebook into the same folder as app.py.")
    st.caption("The best model should be selected using validation data; the test set is reserved for final evaluation.")

st.divider()
st.caption("Deep Learning course project • PyTorch + Streamlit • Labels: fake=0, real=1 • Output: one logit")
