# Deepfake Detection with Xception

This repository contains a training script for deepfake detection using the Xception model, adapted from a Colab notebook for local training.

## Setup

### Option 1: Using Conda (Recommended)

1. Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate deepfake_detection
```

2. Ensure your dataset is organized as follows:

### Option 2: Using pip

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure your dataset is organized as follows:
```
deepfake_dataset/
├── real/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
└── deepfake/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

## Usage

### Basic Training

Train with default settings:
```bash
python train_xception.py
```

### Custom Configuration

Train with custom parameters:
```bash
python train_xception.py \
    --data_dir deepfake_dataset \
    --output_dir outputs \
    --batch_size 16 \
    --epochs 20 \
    --lr 0.0001 \
    --image_size 299
```

### Resume Training

Resume from a checkpoint:
```bash
python train_xception.py --resume outputs/checkpoint_latest.pth
```

### ConvNeXt Training

You can also train a ConvNeXt model (same dataset and task). ConvNeXt uses **224×224** input by default (ImageNet standard).

**Available ConvNeXt sizes** (in timm):

| Size    | Model name       | Params | Typical use       |
|---------|------------------|--------|-------------------|
| `tiny`  | convnext_tiny    | ~28M   | Fast, lightweight |
| `small` | convnext_small   | ~50M   | Good balance      |
| `base`  | convnext_base    | ~89M   | Strong accuracy   |
| `large` | convnext_large   | ~197M  | Higher accuracy   |
| `xlarge`| convnext_xlarge  | ~350M  | Max capacity      |

**Backends** (same way we support Xception via timm; ConvNeXt can come from three places):

| Backend        | Source              | Sizes              | Notes |
|----------------|---------------------|--------------------|-------|
| `torchvision`  | PyTorch torchvision | tiny, small, base, large | Default |
| `timm`         | PyTorch Image Models | tiny … xlarge      | Use for **xlarge** only |
| `transformers` | Hugging Face        | tiny, small, base, large | Different impl; try `--device mps` on Mac |

For **xlarge** use `--backend timm`. On Apple Silicon, ConvNeXt trains on **MPS by default** (with fallback and gradient checkpointing to improve stability).

**Examples:**
```bash
# ConvNeXt Tiny (default: torchvision, uses MPS on Mac)
python train_convnext.py

# Hugging Face ConvNeXt (different implementation)
python train_convnext.py --backend transformers

# ConvNeXt Base
python train_convnext.py --model base

# Use timm for xlarge
python train_convnext.py --model xlarge --backend timm

# Force CPU if MPS gives issues
python train_convnext.py --device cpu

# ConvNeXt Large with custom output dir
python train_convnext.py --model large --output_dir outputs_convnext_large --batch_size 4
```

**Optional dependency for `--backend transformers`:** `pip install transformers`

Checkpoints are saved to `outputs_convnext/` by default so they don’t overwrite Xception outputs.

## Demo App (Streamlit)

After training, you can run an interactive web demo to test the model on new images:

1. Make sure you have a trained model checkpoint (e.g., `outputs/checkpoint_best.pth`)

2. Launch the Streamlit app:
```bash
streamlit run app.py
```

3. The app will open in your browser (usually at `http://localhost:8501`)

4. In the sidebar:
   - Verify the model path (default: `outputs/checkpoint_best.pth`)
   - Click "🔄 Load Model" to load the trained model

5. Upload an image using the file uploader

6. Click "🚀 Predict" to get the prediction (Real or Deepfake) with confidence score

**Features:**
- Interactive image upload
- Real-time prediction
- Confidence scores and probabilities
- Visual feedback with color-coded results
- Works with JPG, PNG, BMP formats

## Deploy (public link) with both models

Because checkpoints are large, deploy by **hosting the `.pth` files externally** (e.g. Hugging Face) and letting the app download them on first run.

### 1) Host checkpoints (Hugging Face recommended)

Upload your checkpoint files (examples):
- `outputs/checkpoint_best.pth` (Xception)
- `outputs_convnext/checkpoint_best_convnext.pth` (ConvNeXt)

Copy their direct URLs (Hugging Face looks like `https://huggingface.co/<user>/<repo>/resolve/main/<file>.pth`).

### 2) Set Streamlit secrets (Streamlit Community Cloud)

In Streamlit Cloud → **App settings → Secrets**, add:

```toml
XCEPTION_CHECKPOINT_URL = "https://.../checkpoint_best.pth"
CONVNEXT_TINY_CHECKPOINT_URL = "https://.../checkpoint_best_convnext.pth"
```

If your ConvNeXt checkpoint is for `small/base/large`, use one of:
- `CONVNEXT_SMALL_CHECKPOINT_URL`
- `CONVNEXT_BASE_CHECKPOINT_URL`
- `CONVNEXT_LARGE_CHECKPOINT_URL`

### 3) Deploy

Push your code (without `outputs/`, `outputs_convnext/`, `deepfake_dataset/`) to GitHub and deploy on Streamlit Community Cloud with:
- **Main file path**: `app.py`

## Command-Line Arguments

- `--data_dir`: Root directory containing `real/` and `deepfake/` subdirectories (default: `deepfake_dataset`)
- `--output_dir`: Directory to save model checkpoints and outputs (default: `outputs`)
- `--batch_size`: Batch size for training (default: 8)
- `--epochs`: Number of training epochs (default: 10)
- `--lr`: Learning rate (default: 0.001)
- `--image_size`: Input image size (default: 299, Xception standard)
- `--test_size`: Fraction of data for testing (default: 0.15)
- `--num_workers`: Number of data loading workers (default: 4)
- `--deepfake_cap`: Maximum number of deepfake images (None = match real count)
- `--resume`: Path to checkpoint to resume from
- `--seed`: Random seed for reproducibility (default: 42)

## Outputs

The training script generates:

- `checkpoint_latest.pth`: Latest model checkpoint
- `checkpoint_best.pth`: Best model checkpoint (highest validation accuracy)
- `training_metrics_YYYY-MM-DD_HH-MM-SS.png`: Plot of training/validation loss and accuracy (timestamped so runs don’t overwrite)
- `final_metrics.json`: Final test metrics (accuracy, precision, recall, F1, confusion matrix)
- `args.json`: Saved training arguments

## Features

- **Balanced Dataset**: Automatically balances real and deepfake images
- **Data Augmentation**: Random horizontal flips and color jitter for training
- **Checkpointing**: Saves best and latest model checkpoints
- **Resume Training**: Can resume from any checkpoint
- **Comprehensive Metrics**: Tracks accuracy, precision, recall, F1 score, and confusion matrix
- **Visualization**: Generates plots of training progress
- **GPU Support**: Automatically uses CUDA (NVIDIA), MPS (Apple Silicon/Mac GPU), or CPU

## Model Architecture

- **Model**: Xception (pre-trained on ImageNet)
- **Input Size**: 299x299 pixels
- **Output**: Binary classification (real vs deepfake)
- **Loss Function**: BCEWithLogitsLoss
- **Optimizer**: Adam

## Notes

- The script automatically balances the dataset by sampling deepfake images to match the number of real images
- Training uses 85% of data, testing uses 15% (configurable)
- Model checkpoints include optimizer state for seamless resuming
- All random operations are seeded for reproducibility

## Troubleshooting

### Fixing libjpeg Warning on macOS

If you see a warning about `libjpeg.9.dylib` not being found, fix it by installing jpeg in your conda environment:

```bash
conda activate deepfake_detection
conda install -c conda-forge jpeg
```

If that doesn't work, try:
```bash
conda install -c conda-forge libjpeg-turbo
```

Alternatively, if you need to recreate the environment with the fix:

```bash
conda deactivate
conda env remove -n deepfake_detection
conda env create -f environment.yml
conda activate deepfake_detection
```

**Note**: This warning doesn't affect training if you're using PIL/Pillow for image loading (which the script does), but fixing it will eliminate the warning message.

### GPU Acceleration on macOS (Apple Silicon)

The script automatically detects and uses the Apple Silicon GPU (M1/M2/M3) through PyTorch's MPS (Metal Performance Shaders) backend. This leverages the unified memory architecture for faster training.

**Requirements:**
- Apple Silicon Mac (M1, M2, M3, or later)
- PyTorch 1.12+ (included in requirements)
- macOS 12.3+ (for MPS support)

**How it works:**
- The script automatically detects MPS availability and uses it if CUDA is not available
- Unified memory means the GPU and CPU share the same memory pool, eliminating the need for data transfers
- No special configuration needed - just run the script and it will use the GPU automatically

**Device Priority:**
1. CUDA (NVIDIA GPUs) - if available
2. MPS (Apple Silicon GPU) - if available on macOS
3. CPU - fallback option

You'll see a message like "Using device: mps (Apple Silicon GPU)" when MPS is active.
