import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Medan Udara - SkyView",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

    html, body, .stApp, p, label, button, input, textarea,
    h1, h2, h3, h4, h5, h6, [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {
        font-family: 'Poppins', sans-serif !important;
    }

    h1, h2, h3 {
        font-weight: 700 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

    /* Background halaman luar (Lapisan 1: Hijau Sage) */
    .stApp {
        background-color: #A8CFB6;
    }

    /* Sembunyikan background putih header bawaan atas */
    header[data-testid="stHeader"] {
        background-color: transparent;
    }

    /* Font Poppins global (aman untuk ikon bawaan Streamlit) */
    html, body, .stApp, p, label, button, input, textarea,
    h1, h2, h3, h4, h5, h6, [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {
        font-family: 'Poppins', sans-serif !important;
    }

    /* Judul utama di atas background hijau sage */
    .stApp h1 {
        color: #113C34 !important;
        font-weight: 700 !important;
        margin-bottom: 1rem;
    }

    /* Bingkai Teal (Lapisan 2) */
    .st-key-outer_teal {
        background-color: #3E8374;
        border-radius: 22px;
        padding: 36px;
        box-shadow: 0 10px 28px rgba(17, 60, 52, 0.14);
    }

    /* Merapikan warna teks di dalam kartu putih */
    .st-key-inner_white h2,
    .st-key-inner_white h3,
    .st-key-inner_white p,
    .st-key-inner_white label {
        color: #172B27;
    }

    /* Container Gambar Sampel (senada dengan header) */
.st-key-sample_card {
    background-color: #3E8374;
    border-radius: 18px;
    padding: 20px 24px;
    box-shadow: 0 8px 22px rgba(17, 60, 52, 0.14);
}

/* Teks judul di dalam container sampel */
.st-key-sample_card p,
.st-key-sample_card strong,
.st-key-sample_card span {
    color: #FFFFFF !important;
}

/* Badge `src/samples/` di judul agar tetap terbaca */
.st-key-sample_card code {
    background-color: rgba(255, 255, 255, 0.18) !important;
    color: #E4EEEA !important;
}

/* Tombol nama file (011.jpg - 073.jpg) */
.st-key-sample_card button {
    background-color: #123B36 !important;
    border: 1px solid #123B36 !important;
    color: #E4EEEA !important;
    border-radius: 8px !important;
}

.st-key-sample_card button p {
    color: #E4EEEA !important;
    font-size: 0.8rem !important;
}

.st-key-sample_card button:hover {
    background-color: #0B2824 !important;
    border-color: #0B2824 !important;
}

/* Sedikit sudut membulat pada thumbnail gambar */
.st-key-sample_card img {
    border-radius: 8px;
}

    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
SAMPLES_DIR = BASE_DIR / "samples"


def choice_chips(label: str, options: list[str], default: str, key: str) -> str:
    """Pilihan gaya chip menggunakan st.pills dengan fallback tombol biasa."""
    if hasattr(st, "pills"):
        selected = st.pills(label, options, default=default, key=key)
        return selected if selected is not None else default
    return st.selectbox(label, options, index=options.index(default), key=key)


@st.cache_resource
def load_models():
    resnet = tf.keras.models.load_model(MODELS_DIR / "resnet50_best.keras")
    mobilenet = tf.keras.models.load_model(MODELS_DIR / "mobilenetv2_best.keras")
    return {"ResNet50": resnet, "MobileNetV2": mobilenet}


@st.cache_data
def load_metadata():
    with open(MODELS_DIR / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)
    with open(MODELS_DIR / "evaluation_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return class_names, metrics


def get_sample_images():
    if not SAMPLES_DIR.exists():
        return []
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in exts)


def predict_image(img: Image.Image, model, class_names: list[str], top_k: int = 5):
    rgb = img.convert("RGB").resize((224, 224))
    arr = np.array(rgb, dtype=np.float32)  # tetap 0-255 (preprocess sudah di dalam model)
    batch = np.expand_dims(arr, axis=0)

    start = time.perf_counter()
    probs = model.predict(batch, verbose=0)[0]
    infer_ms = (time.perf_counter() - start) * 1000

    top_idx = np.argsort(probs)[::-1][:top_k]
    top_preds = [
        {"Kelas": class_names[i], "Confidence (%)": round(float(probs[i]) * 100, 2)}
        for i in top_idx
    ]
    return {
        "predicted_class": top_preds[0]["Kelas"],
        "confidence": top_preds[0]["Confidence (%)"],
        "infer_time_ms": round(infer_ms, 2),
        "top_k": top_preds,
    }


def render_prediction_card(model_name: str, result: dict):
    st.subheader(model_name)
    m1, m2, m3 = st.columns(3)
    m1.metric("Prediksi", result["predicted_class"])
    m2.metric("Confidence", f"{result['confidence']:.2f}%")
    m3.metric("Waktu Prediksi", f"{result['infer_time_ms']:.2f} ms")

    if result["confidence"] < 50.0:
        st.warning(
            "Confidence di bawah 50%. Pastikan gambar diambil dari sudut pandang atas "
            "(aerial/satelit) dan termasuk dalam 15 kategori SkyView."
        )

    df_top = pd.DataFrame(result["top_k"]).set_index("Kelas")
    st.bar_chart(df_top, horizontal=True)


st.set_page_config(page_title="Klasifikasi Medan Udara - SkyView", layout="wide")

st.markdown(
    """
    <style>
    /* ...CSS Poppins, background, outer_teal yang sudah ada... */

    .st-key-outer_teal h1,
    .st-key-outer_teal h1 span {
        color: #E4EEEA !important;
    }

    .st-key-outer_teal [data-testid="stCaptionContainer"],
    .st-key-outer_teal [data-testid="stCaptionContainer"] p {
        color: #E2F1EC !important;
    }

    /* Pill TIDAK AKTIF */
    .st-key-nav_page button,
    .st-key-model_mode button,
    [data-testid="stButtonGroup"] button {
        background-color: #3E8E7E !important;
        border: 1px solid #3E8E7E !important;
        color: #E4EEEA !important;
    }

    .st-key-nav_page button p,
    .st-key-model_mode button p,
    [data-testid="stButtonGroup"] button p {
        color: #E4EEEA !important;
    }

    /* Efek Hover */
    .st-key-nav_page button:hover,
    .st-key-model_mode button:hover,
    [data-testid="stButtonGroup"] button:hover {
        background-color: #2E6F62 !important;
        border-color: #2E6F62 !important;
        color: #E4EEEA !important;
    }

    /* Pill AKTIF (sedang digunakan) */
    .st-key-nav_page button[aria-pressed="true"],
    .st-key-model_mode button[aria-pressed="true"],
    .st-key-nav_page button[aria-checked="true"],
    .st-key-model_mode button[aria-checked="true"],
    .st-key-nav_page button[data-testid="stBaseButton-pillsActive"],
    .st-key-model_mode button[data-testid="stBaseButton-pillsActive"],
    [data-testid="stButtonGroup"] button[aria-pressed="true"],
    [data-testid="stButtonGroup"] button[aria-checked="true"],
    [data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] {
        background-color: #123B36 !important;
        border-color: #123B36 !important;
        color: #E4EEEA !important;
    }

    .st-key-nav_page button[aria-pressed="true"] p,
    .st-key-model_mode button[aria-pressed="true"] p,
    .st-key-nav_page button[aria-checked="true"] p,
    .st-key-model_mode button[aria-checked="true"] p,
    .st-key-nav_page button[data-testid="stBaseButton-pillsActive"] p,
    .st-key-model_mode button[data-testid="stBaseButton-pillsActive"] p,
    [data-testid="stButtonGroup"] button[aria-pressed="true"] p,
    [data-testid="stButtonGroup"] button[aria-checked="true"] p,
    [data-testid="stButtonGroup"] button[data-testid="stBaseButton-pillsActive"] p {
        color: #E4EEEA !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Header & Navigasi ---
with st.container(key="outer_teal"):
    st.title("Drone-View Terrain Recognition")
    st.caption(
        "Perbandingan model Deep Learning ResNet50 dan MobileNetV2 "
        "pada 15 kategori medan udara (12.000 gambar)."
)

page = choice_chips(
    "Menu",
    ["Klasifikasi Gambar", "Evaluasi Model"],
    default="Klasifikasi Gambar",
    key="nav_page",
)

# Muat metadata & cek ketersediaan file
class_names, metrics = load_metadata()

# --- Halaman 1: Klasifikasi Gambar ---
if page == "Klasifikasi Gambar":
    models = load_models()

    model_mode = choice_chips(
        "Mode Model",
        ["Bandingkan Keduanya", "ResNet50", "MobileNetV2"],
        default="Bandingkan Keduanya",
        key="model_mode",
    )

    col_upload, col_sample = st.columns([1.1, 1.3])
    selected_image = None
    image_caption = ""

    with col_upload:
        st.markdown("**Upload Gambar Baru**")
        uploaded = st.file_uploader(
            "Pilih file JPG, JPEG, atau PNG (disarankan tampak atas/satelit)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded is not None:
            selected_image = Image.open(uploaded).convert("RGB")
            image_caption = f"File unggahan: {uploaded.name}"

    with col_sample:
        with st.container(key="sample_card"):
            st.markdown("**Atau Pilih Gambar Sampel (`src/samples/`)**")
            sample_paths = get_sample_images()
            if sample_paths:
                if "chosen_sample" not in st.session_state:
                    st.session_state.chosen_sample = None

                cols = st.columns(len(sample_paths))
                for idx, p in enumerate(sample_paths):
                    with cols[idx]:
                        st.image(str(p), use_container_width=True)
                        if st.button(p.name, key=f"sample_{p.name}", use_container_width=True):
                            st.session_state.chosen_sample = str(p)

                if uploaded is None and st.session_state.chosen_sample:
                    sample_p = Path(st.session_state.chosen_sample)
                    selected_image = Image.open(sample_p).convert("RGB")
                    image_caption = f"Sampel: {sample_p.name}"
            else:
                st.info("Tidak ada gambar ditemukan di folder `src/samples/`.")

    if selected_image is not None:
        st.markdown("### Input Gambar")
        st.image(selected_image, caption=image_caption, width=380)

        if st.button("Jalankan Klasifikasi", type="primary"):
            with st.spinner("Menganalisis gambar..."):
                if model_mode == "Bandingkan Keduanya":
                    res_r50 = predict_image(selected_image, models["ResNet50"], class_names)
                    res_mnv2 = predict_image(selected_image, models["MobileNetV2"], class_names)

                    if res_r50["predicted_class"] == res_mnv2["predicted_class"]:
                        st.success(
                            f"Kedua model sepakat memprediksi: {res_r50['predicted_class']}"
                        )
                    else:
                        st.info(
                            f"Hasil berbeda — ResNet50: {res_r50['predicted_class']}, "
                            f"MobileNetV2: {res_mnv2['predicted_class']}"
                        )

                    c1, c2 = st.columns(2)
                    with c1:
                        render_prediction_card("ResNet50", res_r50)
                    with c2:
                        render_prediction_card("MobileNetV2", res_mnv2)
                else:
                    res = predict_image(selected_image, models[model_mode], class_names)
                    render_prediction_card(model_mode, res)
    else:
        st.info("Upload gambar baru atau klik salah satu tombol sampel di atas untuk mulai.")

# --- Halaman 2: Evaluasi Model ---
else:
    r50 = metrics["resnet50"]
    mnv2 = metrics["mobilenetv2"]

    st.subheader("Ringkasan Performa pada Test Set")
    summary_df = pd.DataFrame(
        [
            {
                "Model": "ResNet50",
                "Test Accuracy (%)": round(r50["test_accuracy"] * 100, 2),
                "Test Loss": r50["test_loss"],
                "Ukuran Model (MB)": r50["size_mb"],
                "Waktu Training (detik)": r50["train_time_sec"],
                "Waktu Prediksi (ms/gambar)": r50["infer_time_ms"],
            },
            {
                "Model": "MobileNetV2",
                "Test Accuracy (%)": round(mnv2["test_accuracy"] * 100, 2),
                "Test Loss": mnv2["test_loss"],
                "Ukuran Model (MB)": mnv2["size_mb"],
                "Waktu Training (detik)": mnv2["train_time_sec"],
                "Waktu Prediksi (ms/gambar)": mnv2["infer_time_ms"],
            },
        ]
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Perbandingan Test Accuracy (%)**")
        acc_df = summary_df.set_index("Model")[["Test Accuracy (%)"]]
        st.bar_chart(acc_df)
    with c2:
        st.markdown("**Perbandingan Ukuran Model (MB)**")
        size_df = summary_df.set_index("Model")[["Ukuran Model (MB)"]]
        st.bar_chart(size_df)

    st.subheader("Confusion Matrix")
    cm1, cm2 = st.columns(2)
    with cm1:
        cm_r50_path = MODELS_DIR / "cm_resnet50.png"
        if cm_r50_path.exists():
            st.image(str(cm_r50_path), caption="ResNet50", use_container_width=True)
    with cm2:
        cm_mnv2_path = MODELS_DIR / "cm_mobilenetv2.png"
        if cm_mnv2_path.exists():
            st.image(str(cm_mnv2_path), caption="MobileNetV2", use_container_width=True)

    st.subheader("Detail Classification Report (15 Kelas)")
    report_model = choice_chips(
        "Pilih Laporan Model",
        ["ResNet50", "MobileNetV2"],
        default="ResNet50",
        key="report_model",
    )
    key_name = "resnet50" if report_model == "ResNet50" else "mobilenetv2"
    report_raw = metrics[key_name]["classification_report"]

    rows = []
    for cls in class_names:
        if cls in report_raw:
            rows.append(
                {
                    "Kelas": cls,
                    "Precision": round(report_raw[cls]["precision"], 2),
                    "Recall": round(report_raw[cls]["recall"], 2),
                    "F1-Score": round(report_raw[cls]["f1-score"], 2),
                    "Support": int(report_raw[cls]["support"]),
                }
            )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Daftar 15 Kategori Medan")
    st.write(", ".join(class_names))