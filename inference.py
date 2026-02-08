"""
Model inference module for deepfake detection.
Handles model loading and prediction on single images.
Supports Xception (timm) and ConvNeXt (torchvision).
"""

import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as tv_models
import timm
import os

# ConvNeXt sizes supported in app (torchvision)
CONVNEXT_SIZES = ('tiny', 'small', 'base', 'large')


def get_device():
    """Get the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def get_transform(image_size=299):
    """Get image preprocessing transform (same as validation during training)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def _create_convnext_torchvision(size='tiny', num_classes=1):
    """Create ConvNeXt from torchvision with binary head (same as train_convnext.py)."""
    if size not in CONVNEXT_SIZES:
        size = 'tiny'
    fn = getattr(tv_models, f'convnext_{size}', None)
    if fn is None:
        raise ValueError(f"torchvision has no convnext_{size}")
    try:
        weights_cls = getattr(tv_models, f'ConvNeXt_{size.title()}_Weights', None)
        if weights_cls is not None:
            w = getattr(weights_cls, 'IMAGENET1K_V1', getattr(weights_cls, 'DEFAULT', None))
            model = fn(weights=w) if w else fn(weights=None, num_classes=num_classes)
        else:
            model = fn(pretrained=True, num_classes=num_classes)
    except TypeError:
        model = fn(pretrained=True, num_classes=num_classes)
    if hasattr(model, 'classifier') and isinstance(model.classifier[2], nn.Linear):
        in_features = model.classifier[2].in_features
        new_head = nn.Linear(in_features, num_classes)
        nn.init.zeros_(new_head.bias)
        nn.init.xavier_uniform_(new_head.weight)
        model.classifier[2] = new_head
    return model


def load_model(checkpoint_path, device=None, model_type='xception', convnext_size='tiny'):
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to the model checkpoint (.pth file)
        device: Device to load model on (None = auto-detect)
        model_type: 'xception' or 'convnext'
        convnext_size: If model_type is 'convnext', one of tiny, small, base, large
    
    Returns:
        (model, device, image_size)
    """
    if device is None:
        device = get_device()
    
    if model_type == 'xception':
        model = timm.create_model('xception', pretrained=False, num_classes=1)
        image_size = 299
    elif model_type == 'convnext':
        model = _create_convnext_torchvision(size=convnext_size, num_classes=1)
        image_size = 224
    else:
        raise ValueError(f"model_type must be 'xception' or 'convnext', got {model_type}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, device, image_size


def predict_image(model, image_path_or_file, device, image_size=299):
    """
    Predict if an image is real or deepfake.
    
    Args:
        model: Loaded PyTorch model
        image_path_or_file: Path to image file or file-like object
        device: Device to run inference on
        image_size: Input image size (default: 299 for Xception)
    
    Returns:
        tuple: (prediction_label, confidence, probability)
            - prediction_label: 'Real' or 'Deepfake'
            - confidence: Confidence percentage (0-100)
            - probability: Raw probability (0-1)
    """
    # Load and preprocess image
    if isinstance(image_path_or_file, str):
        image = Image.open(image_path_or_file).convert('RGB')
    else:
        # Handle file-like object (e.g., from Streamlit uploader)
        image = Image.open(image_path_or_file).convert('RGB')
    
    # Apply transforms
    transform = get_transform(image_size)
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    image_tensor = image_tensor.to(device)
    
    # Run inference
    with torch.no_grad():
        raw = model(image_tensor)
        output = raw.logits if hasattr(raw, 'logits') else raw
        probability = torch.sigmoid(output).squeeze().item()
    
    # Determine prediction
    # Model outputs: 0 = real, 1 = deepfake
    # If probability > 0.5, it's deepfake; otherwise real
    if probability > 0.5:
        prediction_label = 'Deepfake'
        confidence = probability * 100
    else:
        prediction_label = 'Real'
        confidence = (1 - probability) * 100
    
    return prediction_label, confidence, probability
