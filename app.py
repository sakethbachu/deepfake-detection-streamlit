"""
Streamlit demo app for deepfake detection.
Upload an image and get a prediction (Real or Deepfake).
"""

import streamlit as st
import torch
from PIL import Image
from inference import load_model, predict_image, get_device
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

# Page configuration
st.set_page_config(
    page_title="Deepfake Detection Demo",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
    }
    .real-box {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    .deepfake-box {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
    .confidence-text {
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🖼️ Deepfake Detection Demo</h1>', unsafe_allow_html=True)
st.markdown("---")

# ----------------------------
# Download + caching utilities
# ----------------------------

def _secret_or_env(key: str, default: str = "") -> str:
    """Read config from Streamlit secrets first, then environment variables."""
    try:
        v = st.secrets.get(key)  # type: ignore[attr-defined]
        if v is not None:
            return str(v)
    except Exception:
        pass
    return os.environ.get(key, default)


def _default_cache_dir() -> Path:
    # Use a writable cache dir that works locally and on Streamlit Cloud.
    base = Path(_secret_or_env("DEEPFAKE_CACHE_DIR", ""))
    if str(base).strip():
        return base.expanduser()
    return Path.home() / ".cache" / "deepfake_detection"


def _filename_from_url(url: str, fallback: str) -> str:
    try:
        path = urlparse(url).path
        name = Path(path).name
        return name if name else fallback
    except Exception:
        return fallback


def _download_to_path(url: str, dest_path: Path, chunk_size: int = 8 * 1024 * 1024) -> None:
    """Stream-download a file to dest_path with a .part temp file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    req = Request(url, headers={"User-Agent": "streamlit-deepfake-detection/1.0"})
    with urlopen(req) as resp:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else None

        downloaded = 0
        progress = st.progress(0.0) if total_bytes else None
        status = st.empty()

        with open(tmp_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    progress.progress(min(downloaded / total_bytes, 1.0))
                    status.caption(f"Downloading checkpoint… {downloaded/1e6:.1f} / {total_bytes/1e6:.1f} MB")
                else:
                    status.caption(f"Downloading checkpoint… {downloaded/1e6:.1f} MB")

        status.caption("Download complete.")

    tmp_path.replace(dest_path)


def ensure_checkpoint(local_path: str, url: str | None) -> str:
    """
    Return a path to an existing checkpoint.
    If local_path doesn't exist and url is provided, download into cache and return cached path.
    """
    p = Path(local_path)
    if p.exists():
        return str(p)

    if not url:
        raise FileNotFoundError(f"Checkpoint not found at '{local_path}' and no URL provided.")

    cache_dir = _default_cache_dir()
    filename = _filename_from_url(url, fallback=p.name or "checkpoint.pth")
    cached = cache_dir / "models" / filename
    if cached.exists():
        return str(cached)

    st.info("Checkpoint not found locally. Downloading it now (first run only).")
    _download_to_path(url, cached)
    return str(cached)


# Sidebar for model loading
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model type
    model_type = st.selectbox(
        "Model Type",
        options=["xception", "convnext"],
        format_func=lambda x: "Xception (299×299)" if x == "xception" else "ConvNeXt (224×224)",
        help="Architecture used when training the checkpoint"
    )
    
    # ConvNeXt size (only when ConvNeXt selected)
    convnext_size = "tiny"
    if model_type == "convnext":
        convnext_size = st.selectbox(
            "ConvNeXt Size",
            options=["tiny", "small", "base", "large"],
            help="Must match the model you trained"
        )

    st.markdown("---")
    st.subheader("📦 Model checkpoint source")
    st.caption(
        "For public deployment, host your `.pth` files (e.g. on Hugging Face) and set URLs via Streamlit secrets or paste them below."
    )

    # URLs can be provided via Streamlit secrets/env (recommended for Streamlit Cloud)
    default_xception_url = _secret_or_env("XCEPTION_CHECKPOINT_URL", "")
    default_convnext_tiny_url = _secret_or_env("CONVNEXT_TINY_CHECKPOINT_URL", "")
    default_convnext_small_url = _secret_or_env("CONVNEXT_SMALL_CHECKPOINT_URL", "")
    default_convnext_base_url = _secret_or_env("CONVNEXT_BASE_CHECKPOINT_URL", "")
    default_convnext_large_url = _secret_or_env("CONVNEXT_LARGE_CHECKPOINT_URL", "")

    if model_type == "xception":
        xception_url = st.text_input(
            "Xception checkpoint URL",
            value=default_xception_url,
            placeholder="https://.../checkpoint_best.pth",
        ).strip()
        selected_url = xception_url
    else:
        convnext_urls = {
            "tiny": st.text_input(
                "ConvNeXt-Tiny checkpoint URL",
                value=default_convnext_tiny_url,
                placeholder="https://.../checkpoint_best_convnext_tiny.pth",
            ).strip(),
            "small": st.text_input(
                "ConvNeXt-Small checkpoint URL",
                value=default_convnext_small_url,
                placeholder="https://.../checkpoint_best_convnext_small.pth",
            ).strip(),
            "base": st.text_input(
                "ConvNeXt-Base checkpoint URL",
                value=default_convnext_base_url,
                placeholder="https://.../checkpoint_best_convnext_base.pth",
            ).strip(),
            "large": st.text_input(
                "ConvNeXt-Large checkpoint URL",
                value=default_convnext_large_url,
                placeholder="https://.../checkpoint_best_convnext_large.pth",
            ).strip(),
        }
        selected_url = convnext_urls.get(convnext_size, "").strip()
    
    # Model path input (default depends on model type)
    default_path = "outputs/checkpoint_best.pth" if model_type == "xception" else "outputs_convnext/checkpoint_best_convnext.pth"
    model_path = st.text_input(
        "Model Checkpoint Path",
        value=default_path,
        help="Path to the trained model checkpoint (.pth file)"
    )
    
    # Load model button
    if st.button("🔄 Load Model", type="primary"):
        with st.spinner("Preparing checkpoint..."):
            try:
                # Use local path if present; otherwise download from URL into cache.
                resolved_checkpoint = ensure_checkpoint(model_path, selected_url if selected_url else None)
            except Exception as e:
                st.error(f"❌ Unable to access checkpoint: {e}")
                st.session_state['model_loaded'] = False
                resolved_checkpoint = None

        if resolved_checkpoint:
            with st.spinner("Loading model..."):
                try:
                    device = get_device()
                    model, device, image_size = load_model(
                        resolved_checkpoint, device,
                        model_type=model_type,
                        convnext_size=convnext_size if model_type == "convnext" else "tiny"
                    )
                    st.session_state['model'] = model
                    st.session_state['device'] = device
                    st.session_state['image_size'] = image_size
                    st.session_state['model_loaded'] = True
                    st.session_state['model_type'] = model_type
                    st.session_state['checkpoint_path'] = resolved_checkpoint
                    for key in ('prediction', 'confidence', 'probability'):
                        st.session_state.pop(key, None)
                    st.success("✅ Model loaded successfully!")
                    st.info(f"Checkpoint: {resolved_checkpoint}")
                    st.info(f"Using device: {device} • Input size: {image_size}×{image_size}")
                except Exception as e:
                    st.error(f"❌ Error loading model: {str(e)}")
                    st.session_state['model_loaded'] = False
    
    # Show model status
    if 'model_loaded' in st.session_state:
        if st.session_state['model_loaded']:
            st.success("✅ Model Ready")
        else:
            st.warning("⚠️ Model not loaded")
    else:
        st.info("ℹ️ Click 'Load Model' to start")
    
    st.markdown("---")
    st.markdown("### 📊 Model Info")
    st.markdown("""
    - **Architectures**: Xception or ConvNeXt
    - **Input**: 299×299 (Xception) or 224×224 (ConvNeXt)
    - **Task**: Binary Classification
    - **Classes**: Real / Deepfake
    """)

# Main content area
col1, col2 = st.columns([1, 1])

with col1:
    st.header("📤 Upload Image")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload an image to check if it's real or a deepfake"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        # Image info
        st.info(f"📏 Image size: {image.size[0]} × {image.size[1]} pixels")

with col2:
    st.header("🔍 Prediction Results")
    
    if uploaded_file is not None:
        # Check if model is loaded
        if 'model_loaded' not in st.session_state or not st.session_state['model_loaded']:
            st.warning("⚠️ Please load the model first using the sidebar.")
        else:
            # Predict button
            if st.button("🚀 Predict", type="primary", use_container_width=True):
                with st.spinner("Analyzing image..."):
                    try:
                        model = st.session_state['model']
                        device = st.session_state['device']
                        
                        # Run prediction (use correct image size for model type)
                        image_size = st.session_state.get('image_size', 299)
                        prediction, confidence, probability = predict_image(
                            model, uploaded_file, device, image_size=image_size
                        )
                        
                        # Store results in session state
                        st.session_state['prediction'] = prediction
                        st.session_state['confidence'] = confidence
                        st.session_state['probability'] = probability
                        
                    except Exception as e:
                        st.error(f"❌ Error during prediction: {str(e)}")
            
            # Display results if available
            if 'prediction' in st.session_state:
                prediction = st.session_state['prediction']
                confidence = st.session_state['confidence']
                probability = st.session_state['probability']
                
                # Determine box style
                if prediction == 'Real':
                    box_class = "real-box"
                    emoji = "✅"
                    color = "#28a745"
                else:
                    box_class = "deepfake-box"
                    emoji = "⚠️"
                    color = "#dc3545"
                
                # Display prediction
                st.markdown(f"""
                    <div class="prediction-box {box_class}">
                        <h2>{emoji} {prediction}</h2>
                        <div class="confidence-text" style="color: {color};">
                            Confidence: {confidence:.2f}%
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Progress bar
                st.progress(confidence / 100)
                
                # Additional info
                st.markdown("---")
                st.markdown("### 📈 Detailed Results")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Real Probability", f"{(1-probability)*100:.2f}%")
                with col_b:
                    st.metric("Deepfake Probability", f"{probability*100:.2f}%")
                
                # Interpretation
                if confidence >= 90:
                    st.success("🎯 High confidence prediction")
                elif confidence >= 70:
                    st.info("💡 Moderate confidence prediction")
                else:
                    st.warning("⚠️ Low confidence - prediction may be uncertain")
    else:
        st.info("👆 Upload an image to get started")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>Built with Streamlit • Xception / ConvNeXt • Deepfake Detection</p>
</div>
""", unsafe_allow_html=True)
