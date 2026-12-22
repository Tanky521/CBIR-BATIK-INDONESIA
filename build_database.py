
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import pandas as pd

from PIL import Image, UnidentifiedImageError
from skimage.feature import local_binary_pattern
from tqdm import tqdm


# ==================================================
# 1. KONFIGURASI
# ==================================================

ROOT = Path(__file__).resolve().parent

DATASET_DIR = ROOT / "dataset" / "Batik-Indonesia"
METADATA_DIR = ROOT / "metadata"
FEATURE_DIR = ROOT / "features"

SEED = 42
QUERY_FRACTION = 0.2
IMAGE_SIZE = 256
HASH_THRESHOLD = 5

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

for folder in [METADATA_DIR, FEATURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. PERIKSA DATASET
# ==================================================

def check_dataset():

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_DIR}"
        )

    files = [
        p for p in DATASET_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    ]

    if not files:
        raise RuntimeError(
            "Tidak ditemukan gambar dalam folder dataset."
        )

    return files


# ==================================================
# 3. DIFFERENCE HASH
# ==================================================

def dhash(path, hash_size=8):

    with Image.open(path) as img:
        small = img.convert("L").resize(
            (hash_size + 1, hash_size),
            Image.Resampling.LANCZOS
        )

    array = np.asarray(small, dtype=np.int16)

    bits = (
        array[:, 1:] > array[:, :-1]
    ).ravel()

    return sum(
        int(bit) << i
        for i, bit in enumerate(bits)
    )


# ==================================================
# 4. AUDIT DATASET
# ==================================================

def audit_dataset(files):

    rows = []

    print("\nMemeriksa gambar dataset...")

    for path in tqdm(files, desc="Audit dataset"):

        relative = path.relative_to(
            DATASET_DIR
        ).as_posix()

        parts = Path(relative).parts

        label = (
            parts[0]
            if len(parts) > 1
            else "UNLABELED"
        )

        try:

            with Image.open(path) as img:
                img.verify()

            with Image.open(path) as img:
                width, height = img.size
                mode = img.mode

            rows.append({
                "relative_path": relative,
                "label": label,
                "valid": True,
                "width": width,
                "height": height,
                "mode": mode,
                "extension": path.suffix.lower(),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(
                    path.read_bytes()
                ).hexdigest(),
                "dhash": dhash(path)
            })

        except (
            UnidentifiedImageError,
            OSError,
            ValueError
        ) as error:

            rows.append({
                "relative_path": relative,
                "label": label,
                "valid": False,
                "error": str(error)
            })

    inventory = pd.DataFrame(rows)

    inventory.to_csv(
        METADATA_DIR / "inventory.csv",
        index=False
    )

    valid = inventory[
        inventory["valid"].fillna(False).astype(bool)
    ].copy()

    if valid.empty:
        raise RuntimeError(
            "Tidak ada gambar valid dalam dataset."
        )

    if "UNLABELED" in set(valid["label"]):
        raise RuntimeError(
            "Ada gambar tanpa folder kategori. "
            "Periksa struktur folder dataset."
        )

    print("\nAUDIT DATASET SELESAI")
    print("Total file:", len(inventory))
    print("Gambar valid:", len(valid))
    print("Jumlah kategori:", valid["label"].nunique())

    print("\nJumlah gambar per kategori:")
    print(valid["label"].value_counts().to_string())

    return valid


# ==================================================
# 5. DETEKSI DUPLIKASI
# ==================================================

def detect_duplicates(valid):

    pairs = []
    seen = set()

    def add_pair(
        path_a,
        path_b,
        relation,
        distance,
        sha_a,
        sha_b
    ):

        key = frozenset((path_a, path_b))

        if key in seen:
            return

        seen.add(key)

        pairs.append({
            "path_a": path_a,
            "path_b": path_b,
            "relation": relation,
            "distance": distance,
            "sha256_a": sha_a,
            "sha256_b": sha_b
        })

    # Duplikasi identik berdasarkan SHA256
    for sha, group in valid.groupby("sha256"):

        paths = group["relative_path"].tolist()

        for i in range(len(paths)):
            for j in range(i + 1, len(paths)):

                add_pair(
                    paths[i],
                    paths[j],
                    "identical",
                    0,
                    sha,
                    sha
                )

    # Kandidat near-duplicate berdasarkan dHash
    for label, group in valid.groupby("label"):

        records = group[
            ["relative_path", "dhash", "sha256"]
        ].to_numpy()

        for i in tqdm(
            range(len(records)),
            desc=f"Duplicate: {label}"
        ):

            for j in range(i + 1, len(records)):

                distance = (
                    int(records[i][1])
                    ^ int(records[j][1])
                ).bit_count()

                if distance <= HASH_THRESHOLD:

                    add_pair(
                        records[i][0],
                        records[j][0],
                        "near_duplicate",
                        distance,
                        records[i][2],
                        records[j][2]
                    )

    duplicates = pd.DataFrame(
        pairs,
        columns=[
            "path_a",
            "path_b",
            "relation",
            "distance",
            "sha256_a",
            "sha256_b"
        ]
    )

    duplicates.to_csv(
        METADATA_DIR / "duplicates.csv",
        index=False
    )

    print("\nPasangan duplikat:", len(duplicates))

    return duplicates


# ==================================================
# 6. UNION FIND UNTUK GRUP DUPLIKAT
# ==================================================

def create_groups(valid, duplicates):

    parent = {}

    def find(item):

        parent.setdefault(item, item)

        while parent[item] != item:

            parent[item] = parent[parent[item]]
            item = parent[item]

        return item

    def union(a, b):

        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for _, row in duplicates.iterrows():

        union(
            row["path_a"],
            row["path_b"]
        )

    for path in valid["relative_path"]:
        find(path)

    # Hapus salinan identik, pertahankan satu file
    drop_paths = set()

    for _, group in valid.groupby("sha256"):

        keep = group["relative_path"].iloc[0]

        drop_paths.update(
            set(group["relative_path"]) - {keep}
        )

    used = valid[
        ~valid["relative_path"].isin(drop_paths)
    ].copy()

    used["group_id"] = used[
        "relative_path"
    ].map(find)

    unique_groups = {
        gid: idx
        for idx, gid in enumerate(
            sorted(used["group_id"].unique())
        )
    }

    used["group_id"] = used[
        "group_id"
    ].map(unique_groups)

    return used


# ==================================================
# 7. SPLIT QUERY DAN GALLERY
# ==================================================

def create_split(used):

    rng = np.random.default_rng(SEED)

    records = []
    ineligible = []

    for label, group in used.groupby("label"):

        sizes = (
            group.groupby("group_id")
            .size()
            .sort_index()
        )

        group_ids = np.array(
            sizes.index.tolist()
        )

        rng.shuffle(group_ids)

        total = int(sizes.sum())

        target = int(
            round(QUERY_FRACTION * total)
        )

        partition = {}

        if len(group_ids) < 2 or total < 2:

            ineligible.append(label)

            for gid in group_ids:
                partition[int(gid)] = "gallery"

        else:

            chosen = 0

            for gid in group_ids[:-1]:

                if chosen >= target:
                    break

                partition[int(gid)] = "query"
                chosen += int(sizes[gid])

            for gid in group_ids:

                partition.setdefault(
                    int(gid),
                    "gallery"
                )

        for _, row in group.iterrows():

            records.append({
                "relative_path": row["relative_path"],
                "label": label,
                "partition": partition[
                    int(row["group_id"])
                ],
                "group_id": int(row["group_id"]),
                "random_seed": SEED
            })

    split = pd.DataFrame(records)

    split = split.sort_values(
        ["label", "relative_path"]
    ).reset_index(drop=True)

    split.to_csv(
        METADATA_DIR / "split.csv",
        index=False
    )

    pd.DataFrame({
        "label": ineligible
    }).to_csv(
        METADATA_DIR / "ineligible_classes.csv",
        index=False
    )

    print("\nSPLIT DATASET")
    print(split["partition"].value_counts())

    leaks = (
        split.groupby("group_id")["partition"]
        .nunique() > 1
    ).sum()

    print("Grup bocor:", int(leaks))

    if leaks > 0:
        raise RuntimeError(
            "Terdapat grup duplikat pada dua partisi!"
        )

    return split


# ==================================================
# 8. PREPROCESSING LETTERBOX
# ==================================================

def letterbox(
    img,
    size=IMAGE_SIZE,
    pad_color=(0, 0, 0)
):

    width, height = img.size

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

    resized = img.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    canvas = Image.new(
        "RGB",
        (size, size),
        pad_color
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


# ==================================================
# 9. EKSTRAKSI FITUR HSV
# ==================================================

def hsv_feature(rgb, mask):

    array = np.asarray(rgb)

    hsv = cv2.cvtColor(
        array,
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

    return hist / total if total > 0 else hist


# ==================================================
# 10. EKSTRAKSI FITUR LBP
# ==================================================

def lbp_feature(rgb, mask):

    gray = np.asarray(
        rgb.convert("L")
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

    return hist / total if total > 0 else hist


# ==================================================
# 11. NORMALISASI DAN FUSI FITUR
# ==================================================

def l2_rows(matrix):

    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True
    )

    return matrix / np.maximum(
        norms,
        1e-12
    )


def extract_features(rgb, mask):

    hsv = hsv_feature(rgb, mask)
    lbp = lbp_feature(rgb, mask)

    hsv_normalized = l2_rows(
        hsv.reshape(1, -1)
    )[0]

    lbp_normalized = l2_rows(
        lbp.reshape(1, -1)
    )[0]

    fused = l2_rows(
        np.concatenate([
            hsv_normalized,
            lbp_normalized
        ]).reshape(1, -1)
    )[0]

    return hsv, lbp, fused


# ==================================================
# 12. BANGUN DATABASE FITUR
# ==================================================

def build_features(split):

    used = (
        split.drop_duplicates("relative_path")
        .sort_values("relative_path")
        .reset_index(drop=True)
    )

    hsv_features = []
    lbp_features = []
    fused_features = []
    saved_paths = []

    print("\nMulai ekstraksi fitur...")

    for relative in tqdm(
        used["relative_path"].tolist(),
        desc="Ekstraksi fitur"
    ):

        image_path = DATASET_DIR / relative

        with Image.open(image_path) as img:

            rgb, mask = letterbox(
                img.convert("RGB")
            )

        hsv, lbp, fused = extract_features(
            rgb,
            mask
        )

        hsv_features.append(hsv)
        lbp_features.append(lbp)
        fused_features.append(fused)

        saved_paths.append(relative)

    hsv_matrix = np.vstack(hsv_features)
    lbp_matrix = np.vstack(lbp_features)
    fused_matrix = np.vstack(fused_features)

    np.save(
        FEATURE_DIR / "hsv_features.npy",
        hsv_matrix
    )

    np.save(
        FEATURE_DIR / "lbp_features.npy",
        lbp_matrix
    )

    np.save(
        FEATURE_DIR / "fused_features.npy",
        fused_matrix
    )

    metadata = {
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "pad_color": [0, 0, 0],
        "hsv_bins": [8, 8, 8],
        "lbp_P": 8,
        "lbp_R": 1,
        "lbp_method": "uniform",
        "lbp_bins": 10,
        "fusion": {
            "alpha": 1,
            "beta": 1
        },
        "dimensions": {
            "HSV": 512,
            "LBP": 10,
            "HSV-LBP": 522
        },
        "relative_paths": saved_paths
    }

    with open(
        FEATURE_DIR / "feature_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\nBENTUK DATABASE FITUR")
    print("HSV:", hsv_matrix.shape)
    print("LBP:", lbp_matrix.shape)
    print("HSV-LBP:", fused_matrix.shape)


# ==================================================
# 13. MAIN PROGRAM
# ==================================================

def main():

    print("=" * 55)
    print("     BATIK FINDER - FEATURE DATABASE BUILDER")
    print("=" * 55)

    files = check_dataset()

    valid = audit_dataset(files)

    duplicates = detect_duplicates(valid)

    used = create_groups(
        valid,
        duplicates
    )

    print(
        "\nGambar setelah deduplikasi:",
        len(used)
    )

    split = create_split(used)

    build_features(split)

    print("\n" + "=" * 55)
    print("DATABASE FITUR BERHASIL DIBANGUN!")
    print("=" * 55)

    print("\nFile yang dihasilkan:")
    print("- metadata/inventory.csv")
    print("- metadata/duplicates.csv")
    print("- metadata/split.csv")
    print("- metadata/ineligible_classes.csv")
    print("- features/hsv_features.npy")
    print("- features/lbp_features.npy")
    print("- features/fused_features.npy")
    print("- features/feature_metadata.json")


if __name__ == "__main__":
    main()
