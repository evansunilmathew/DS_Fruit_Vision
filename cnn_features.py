from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_weights = models.MobileNet_V2_Weights.DEFAULT
_backbone = models.mobilenet_v2(weights=_weights).features.to(DEVICE)
_backbone.eval()
_pool = torch.nn.AdaptiveAvgPool2d((1, 1)).to(DEVICE)
_preprocess = _weights.transforms()


@torch.no_grad()
def extract_cnn_embedding_from_pil(pil_img: Image.Image) -> np.ndarray:
    img = pil_img.convert("RGB")
    tensor = _preprocess(img).unsqueeze(0).to(DEVICE)
    feat_map = _backbone(tensor)
    pooled = _pool(feat_map).flatten(1)
    emb = pooled.squeeze(0).cpu().numpy().astype(np.float32)
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb /= norm
    return emb


def extract_cnn_embedding_from_path(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as img:
        return extract_cnn_embedding_from_pil(img)
