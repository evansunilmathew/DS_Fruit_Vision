from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

IMG_SIZE = (96, 96)
GRID_SIZE = 4  # 4x4 spatial grid = 16 cells
HSV_BINS = 12  # 12 bins per channel per cell -> 16 * 3 * 12 = 576 features
THUMB_SIZE = (24, 24)  # 576 shape/brightness + 576 edge features


def extract_features_from_pil(pil_img: Image.Image) -> np.ndarray:
    rgb = pil_img.convert("RGB").resize(IMG_SIZE, Image.Resampling.BILINEAR)
    hsv = rgb.convert("HSV")
    gray = rgb.convert("L")

    hsv_arr = np.asarray(hsv, dtype=np.float32)
    h, w, _ = hsv_arr.shape
    cell_h = h // GRID_SIZE
    cell_w = w // GRID_SIZE

    grid_hists = []
    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            y0, y1 = gy * cell_h, (gy + 1) * cell_h
            x0, x1 = gx * cell_w, (gx + 1) * cell_w
            cell = hsv_arr[y0:y1, x0:x1, :]

            for ch in range(3):
                hist, _ = np.histogram(cell[:, :, ch], bins=HSV_BINS, range=(0, 256))
                hist = hist.astype(np.float32)
                s = hist.sum()
                if s > 0:
                    hist /= s
                grid_hists.append(hist)

    thumb = gray.resize(THUMB_SIZE, Image.Resampling.BILINEAR)
    thumb_feat = np.asarray(thumb, dtype=np.float32).flatten() / 255.0

    edges = gray.filter(ImageFilter.FIND_EDGES).resize(THUMB_SIZE, Image.Resampling.BILINEAR)
    edge_feat = np.asarray(edges, dtype=np.float32).flatten() / 255.0

    return np.concatenate(grid_hists + [thumb_feat, edge_feat]).astype(np.float32)


def extract_features_from_path(img_path: Path) -> np.ndarray:
    with Image.open(img_path) as img:
        return extract_features_from_pil(img)
