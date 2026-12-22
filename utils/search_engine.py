
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd

from PIL import Image
from skimage.feature import local_binary_pattern
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. KONFIGURASI DIREKTORI
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset" / "Batik-Indonesia"
FEATURE_DIR = ROOT / "features"
METADATA_DIR = ROOT / "metadata"


# ==========================================
# 2. LOAD DATABASE FITUR
# ==========================================

def load_feature_database():

    metadata_path = (
        FEATURE_DIR / "feature_metadata.json"
    )

    split_path = (
        METADATA_DIR / "split.csv"
    )

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    split = pd.read_csv(split_path)

    hsv = np.load(
        FEATURE_DIR / "hsv_features.npy"
    )

    lbp = np.load(
        FEATURE_DIR / "lbp_features.npy"
    )

    fused = np.load(
        FEATURE_DIR / "fused_features.npy"
    )

    paths = metadata["relative_paths"]

    if not (
        len(paths)
        == len(hsv)
        == len(lbp)
        == len(fused)
    ):
        raise ValueError(
            "Jumlah fitur dan metadata tidak cocok."
        )

    return {
        "metadata": metadata,
        "split": split,
        "paths": paths,
        "hsv": hsv,
        "lbp": lbp,
        "fused": fused
    }


# ==========================================
# 3. PREPROCESSING QUERY
# ==========================================

def preprocess_query(image, size=256):

    image = image.convert("RGB")

    width, height = image.size

    scale = min(
        size / width,
        size / height
    )

    new_width = max(
        1,
        round(width * scale)
    )

    new_height = max(
        1,
        round(height * scale)
    )

    resized = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        (size, size),
        (0, 0, 0)
    )

    x = (size - new_width) // 2
    y = (size - new_height) // 2

    canvas.paste(resized, (x, y))

    mask = Image.new(
        "L",
        (size, size),
        0
    )

    mask.paste(
        255,
        (x, y, x + new_width, y + new_height)
    )

    return canvas, np.asarray(mask)


# ==========================================
# 4. EKSTRAKSI HSV
# ==========================================

def extract_hsv(image, mask):

    rgb = np.asarray(image)

    hsv = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        mask,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )

    hist = hist.flatten().astype(np.float64)

    total = hist.sum()

    if total > 0:
        hist /= total

    return hist


# ==========================================
# 5. EKSTRAKSI LBP
# ==========================================

def extract_lbp(image, mask):

    gray = np.asarray(
        image.convert("L")
    )

    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method="uniform"
    )

    values = lbp[mask > 0]

    hist, _ = np.histogram(
        values,
        bins=10,
        range=(0, 10)
    )

    hist = hist.astype(np.float64)

    total = hist.sum()

    if total > 0:
        hist /= total

    return hist


# ==========================================
# 6. NORMALISASI DAN FUSI
# ==========================================

def normalize_l2(vector):

    norm = np.linalg.norm(vector)

    if norm > 0:
        return vector / norm

    return vector


def extract_query_features(image):

    rgb, mask = preprocess_query(image)

    hsv = extract_hsv(rgb, mask)
    lbp = extract_lbp(rgb, mask)

    hsv = normalize_l2(hsv)
    lbp = normalize_l2(lbp)

    fused = np.concatenate([
        hsv,
        lbp
    ])

    fused = normalize_l2(fused)

    return {
        "HSV": hsv,
        "LBP": lbp,
        "HSV-LBP": fused
    }


# ==========================================
# 7. PENCARIAN COSINE SIMILARITY
# ==========================================

def search_similar_images(
    query_image,
    method="HSV-LBP",
    top_k=5
):

    database = load_feature_database()

    query_features = extract_query_features(
        query_image
    )

    feature_key = {
        "HSV": "hsv",
        "LBP": "lbp",
        "HSV-LBP": "fused"
    }

    if method not in feature_key:
        raise ValueError(
            "Metode pencarian tidak valid."
        )

    gallery = database["split"]

    gallery = gallery[
        gallery["partition"] == "gallery"
    ].copy()

    path_to_index = {
        path: index
        for index, path in enumerate(
            database["paths"]
        )
    }

    gallery = gallery[
        gallery["relative_path"].isin(
            path_to_index
        )
    ].copy()

    indices = [
        path_to_index[path]
        for path in gallery["relative_path"]
    ]

    if not indices:
        raise ValueError(
            "Database gallery kosong."
        )

    matrix = database[
        feature_key[method]
    ][indices]

    query_vector = query_features[method]

    scores = cosine_similarity(
        query_vector.reshape(1, -1),
        matrix
    )[0]

    gallery["similarity"] = scores

    gallery["image_path"] = gallery[
        "relative_path"
    ].apply(
        lambda path: str(
            DATASET_DIR / path
        )
    )

    results = gallery.sort_values(
        "similarity",
        ascending=False
    ).head(
        max(1, int(top_k))
    ).reset_index(drop=True)

    return results
