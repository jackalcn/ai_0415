from pathlib import Path
from typing import Any

import joblib  # type: ignore[reportMissingTypeStubs]
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

MODEL_FILES = {
    "KNN": "KNN_model.joblib",
    "羅吉斯迴歸": "Logistic_Regression_model.joblib",
    "高斯貝葉斯": "Gaussian_Naive_Bayes_model.joblib",
    "XGBoost": "XGBoost_model.joblib",
}

CLASS_NAMES = {
    0: "Iris Setosa",
    1: "Iris Versicolor",
    2: "Iris Virginica",
}

IRIS_FEATURE_NAMES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]


def _load_joblib(path: Path) -> Any:
    return joblib.load(path)  # type: ignore[reportUnknownMemberType]


@st.cache_resource
def load_model(model_name: str) -> Any:
    model_path = BASE_DIR / MODEL_FILES[model_name]
    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型檔案: {model_path.name}")
    return _load_joblib(model_path)


@st.cache_resource
def load_scaler() -> tuple[Any, str]:
    preferred = BASE_DIR / "scaler_iris.joblib"
    fallback = BASE_DIR / "scaler.joblib"

    if preferred.exists():
        return _load_joblib(preferred), preferred.name
    if fallback.exists():
        return _load_joblib(fallback), fallback.name

    raise FileNotFoundError("找不到 scaler_iris.joblib 或 scaler.joblib")


def predict_species(model_name: str, features: np.ndarray):
    model = load_model(model_name)
    scaler, scaler_name = load_scaler()

    if hasattr(scaler, "feature_names_in_"):
        feature_names = list(scaler.feature_names_in_)
    else:
        feature_names = IRIS_FEATURE_NAMES

    input_frame = pd.DataFrame(features, columns=feature_names)
    scaled_features = scaler.transform(input_frame)
    prediction = int(model.predict(scaled_features)[0])

    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(scaled_features)))

    return prediction, confidence, scaler_name


def main():
    st.set_page_config(page_title="Iris 分類模型預測", page_icon="🌸", layout="wide")

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Noto+Sans+TC:wght@400;600;700&display=swap');

        :root {
            --bg-0: #060c1a;
            --bg-1: #0c1630;
            --bg-2: #12264d;
            --cyan: #43e6ff;
            --blue: #58a6ff;
            --lime: #8affb2;
            --text: #e8f1ff;
            --muted: #b6c8f2;
        }

        .stApp {
            background:
                radial-gradient(circle at 8% 15%, rgba(67, 230, 255, 0.28) 0%, transparent 35%),
                radial-gradient(circle at 90% 12%, rgba(88, 166, 255, 0.24) 0%, transparent 38%),
                radial-gradient(circle at 75% 85%, rgba(138, 255, 178, 0.16) 0%, transparent 28%),
                linear-gradient(145deg, var(--bg-0) 0%, var(--bg-1) 45%, var(--bg-2) 100%);
            color: var(--text);
        }

        html, body, [class*="css"] {
            font-family: 'Noto Sans TC', sans-serif;
        }

        .hero-wrap {
            position: relative;
            overflow: hidden;
            padding: 1.6rem 1.6rem 1.3rem 1.6rem;
            border-radius: 20px;
            border: 1px solid rgba(88, 166, 255, 0.45);
            background: linear-gradient(120deg, rgba(10, 20, 44, 0.88), rgba(16, 40, 78, 0.78));
            box-shadow: 0 18px 42px rgba(0, 0, 0, 0.35);
            margin-bottom: 1rem;
        }

        .hero-wrap::before {
            content: '';
            position: absolute;
            inset: -45% -10% auto auto;
            width: 320px;
            height: 320px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(67, 230, 255, 0.35), transparent 70%);
            pointer-events: none;
        }

        .hero-label {
            display: inline-block;
            font-family: 'Orbitron', sans-serif;
            letter-spacing: 0.16em;
            font-size: 0.72rem;
            color: var(--cyan);
            padding: 0.3rem 0.55rem;
            border: 1px solid rgba(67, 230, 255, 0.6);
            border-radius: 999px;
            background: rgba(67, 230, 255, 0.08);
            margin-bottom: 0.7rem;
        }

        .hero-title {
            margin: 0;
            font-family: 'Orbitron', sans-serif;
            color: #eef6ff;
            font-size: clamp(1.5rem, 2.3vw, 2.4rem);
            line-height: 1.2;
        }

        .hero-subtitle {
            margin: 0.65rem 0 0.9rem 0;
            color: var(--muted);
            font-size: 1rem;
            max-width: 840px;
        }

        .hero-chip-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }

        .hero-chip {
            font-size: 0.82rem;
            color: #d5e9ff;
            background: rgba(18, 38, 77, 0.8);
            border: 1px solid rgba(88, 166, 255, 0.45);
            border-radius: 999px;
            padding: 0.32rem 0.62rem;
        }

        .stSidebar {
            background: linear-gradient(180deg, rgba(10, 20, 44, 0.92), rgba(12, 22, 48, 0.88));
        }

        .result-card {
            position: relative;
            overflow: hidden;
            padding: 1.05rem 1.2rem;
            border-radius: 14px;
            background: linear-gradient(130deg, rgba(11, 34, 63, 0.9), rgba(15, 51, 87, 0.86));
            border: 1px solid rgba(67, 230, 255, 0.42);
            color: #eaf5ff;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.25);
        }

        .result-card::after {
            content: '';
            position: absolute;
            inset: -120% 0 auto 0;
            height: 40%;
            background: linear-gradient(
                to bottom,
                rgba(67, 230, 255, 0),
                rgba(67, 230, 255, 0.25),
                rgba(67, 230, 255, 0)
            );
            animation: scan-line 2.6s linear infinite;
            pointer-events: none;
        }

        .result-animate {
            animation: result-pop 520ms cubic-bezier(0.2, 0.8, 0.2, 1);
        }

        @keyframes result-pop {
            0% {
                opacity: 0;
                transform: translateY(12px) scale(0.985);
                filter: saturate(0.8);
            }
            100% {
                opacity: 1;
                transform: translateY(0) scale(1);
                filter: saturate(1);
            }
        }

        @keyframes scan-line {
            0% {
                transform: translateY(0%);
            }
            100% {
                transform: translateY(420%);
            }
        }

        [data-testid="stMetricValue"] {
            color: #e6f4ff;
            font-family: 'Orbitron', sans-serif;
        }

        @media (max-width: 768px) {
            .hero-wrap {
                padding: 1.2rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero-wrap">
            <span class="hero-label">AI CLASSIFICATION CONSOLE</span>
            <h1 class="hero-title">Iris Hero 預測介面</h1>
            <p class="hero-subtitle">
                科技風儀表板整合四種分類模型。調整下方特徵參數後，一鍵觸發推論並取得花種判定與信心度。
            </p>
            <div class="hero-chip-row">
                <span class="hero-chip">KNN</span>
                <span class="hero-chip">Logistic Regression</span>
                <span class="hero-chip">Gaussian Naive Bayes</span>
                <span class="hero-chip">XGBoost</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("設定")
    selected_model = st.sidebar.selectbox("選擇分類模型", list(MODEL_FILES.keys()))
    st.sidebar.caption("支援 KNN、羅吉斯迴歸、高斯貝葉斯、XGBoost")

    m1, m2, m3 = st.columns(3)
    m1.metric("模型數量", "4")
    m2.metric("輸入維度", "4 Features")
    m3.metric("資料集", "Iris")

    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.slider("花萼長度 (cm)", min_value=4.0, max_value=8.0, value=5.8, step=0.1)
        sepal_width = st.slider("花萼寬度 (cm)", min_value=2.0, max_value=4.5, value=3.0, step=0.1)
    with col2:
        petal_length = st.slider("花瓣長度 (cm)", min_value=1.0, max_value=7.0, value=4.3, step=0.1)
        petal_width = st.slider("花瓣寬度 (cm)", min_value=0.1, max_value=2.7, value=1.3, step=0.1)

    feature_array = np.array([[sepal_length, sepal_width, petal_length, petal_width]], dtype=float)

    if st.button("啟動 AI 預測", type="primary", use_container_width=True):
        try:
            pred_idx, confidence, scaler_used = predict_species(selected_model, feature_array)
            species_name = CLASS_NAMES.get(pred_idx, f"未知類別 ({pred_idx})")

            if scaler_used != "scaler_iris.joblib":
                st.warning(f"未偵測到 scaler_iris.joblib，目前改用 {scaler_used}。")
            else:
                st.info(f"已使用 {scaler_used} 進行標準化。")

            if confidence is not None:
                confidence_text = f"{confidence * 100:.2f}%"
            else:
                confidence_text = "此模型不提供機率"

            st.markdown(
                f"""
                <div class="result-card result-animate">
                    <h3 style="margin: 0 0 0.4rem 0; color: #9be7ff;">預測結果</h3>
                    <p style="margin: 0; font-size: 1.15rem;"><b>模型：</b> {selected_model}</p>
                    <p style="margin: 0.3rem 0 0 0; font-size: 1.22rem;"><b>品種：</b> {species_name}</p>
                    <p style="margin: 0.3rem 0 0 0;"><b>信心度：</b> {confidence_text}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"預測失敗：{exc}")


if __name__ == "__main__":
    main()
