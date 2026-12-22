"""
Evaluasi CBIR menggunakan query-gallery split.

Metrik:
- Precision@5, Precision@10, Precision@20
- Recall@5, Recall@10, Recall@20
- AP per query dan mAP per metode

Relevansi ditentukan dari kesamaan label antara query dan gallery.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

from utils.search_engine import (
    DATASET_DIR,
    extract_query_features,
    load_feature_database,
)


TOP_K_VALUES = (5, 10, 20)
METHOD_TO_DB_KEY = {
    "HSV": "hsv",
    "LBP": "lbp",
    "HSV-LBP": "fused",
}


def average_precision(ranked_relevance):
    """AP untuk satu query, dihitung atas seluruh urutan gallery."""
    ranked_relevance = np.asarray(ranked_relevance, dtype=np.int32)
    total_relevant = int(ranked_relevance.sum())

    if total_relevant == 0:
        return np.nan

    cumulative_relevant = np.cumsum(ranked_relevance)
    positions = np.arange(1, len(ranked_relevance) + 1)
    precision_at_positions = cumulative_relevant / positions

    return float(
        np.sum(precision_at_positions * ranked_relevance) / total_relevant
    )


def evaluate_dataset(top_k_values=TOP_K_VALUES, progress_callback=None):
    """
    Evaluasi HSV, LBP, dan HSV-LBP pada seluruh gambar query.

    progress_callback (opsional): fungsi menerima (current, total, message).
    Mengembalikan (summary_df, per_query_df).
    """
    database = load_feature_database()
    split = database["split"].copy()

    required = {"relative_path", "label", "partition"}
    missing = required.difference(split.columns)
    if missing:
        raise ValueError(
            f"Kolom metadata tidak lengkap. Kolom yang hilang: {sorted(missing)}"
        )

    query_df = split[split["partition"] == "query"].copy().reset_index(drop=True)
    gallery_df = split[split["partition"] == "gallery"].copy().reset_index(drop=True)

    if query_df.empty or gallery_df.empty:
        raise ValueError("Partisi query atau gallery kosong.")

    path_to_index = {
        path: index for index, path in enumerate(database["paths"])
    }

    query_df = query_df[
        query_df["relative_path"].isin(path_to_index)
    ].reset_index(drop=True)
    gallery_df = gallery_df[
        gallery_df["relative_path"].isin(path_to_index)
    ].reset_index(drop=True)

    if query_df.empty or gallery_df.empty:
        raise ValueError(
            "Tidak ada path query/gallery yang cocok dengan feature_metadata.json."
        )

    gallery_indices = [
        path_to_index[path] for path in gallery_df["relative_path"]
    ]

    # Ekstraksi fitur query dilakukan satu kali, lalu dipakai oleh ketiga metode.
    query_vectors = {method: [] for method in METHOD_TO_DB_KEY}
    total_queries = len(query_df)

    for i, row in query_df.iterrows():
        image_path = DATASET_DIR / row["relative_path"]
        if not image_path.exists():
            raise FileNotFoundError(f"Gambar query tidak ditemukan: {image_path}")

        with Image.open(image_path) as image:
            features = extract_query_features(image.convert("RGB"))

        for method in METHOD_TO_DB_KEY:
            query_vectors[method].append(features[method])

        if progress_callback and (
            (i + 1) % 10 == 0 or i + 1 == total_queries
        ):
            progress_callback(
                i + 1,
                total_queries,
                f"Mengekstrak fitur query {i + 1}/{total_queries}",
            )

    query_labels = query_df["label"].astype(str).to_numpy()
    gallery_labels = gallery_df["label"].astype(str).to_numpy()

    per_query_rows = []
    summary_rows = []

    for method_number, (method, db_key) in enumerate(METHOD_TO_DB_KEY.items(), start=1):
        gallery_matrix = database[db_key][gallery_indices]
        query_matrix = np.asarray(query_vectors[method], dtype=np.float64)

        # Bentuk hasil: jumlah query x jumlah gallery.
        score_matrix = cosine_similarity(query_matrix, gallery_matrix)

        method_rows = []
        for query_index, scores in enumerate(score_matrix):
            order = np.argsort(-scores, kind="stable")
            ranked_labels = gallery_labels[order]
            relevance = (ranked_labels == query_labels[query_index]).astype(int)

            relevant_total = int(np.sum(gallery_labels == query_labels[query_index]))
            if relevant_total == 0:
                # Query tanpa pasangan relevan tidak bisa dipakai menghitung recall/AP.
                continue

            ap = average_precision(relevance)
            row_result = {
                "method": method,
                "query_path": query_df.iloc[query_index]["relative_path"],
                "query_label": query_labels[query_index],
                "relevant_gallery_total": relevant_total,
                "AP": ap,
            }

            for k in top_k_values:
                actual_k = min(int(k), len(relevance))
                relevant_at_k = int(relevance[:actual_k].sum())
                row_result[f"Precision@{k}"] = relevant_at_k / actual_k
                row_result[f"Recall@{k}"] = relevant_at_k / relevant_total

            method_rows.append(row_result)

        if not method_rows:
            raise ValueError(
                f"Tidak ada query dengan pasangan relevan di gallery untuk metode {method}."
            )

        per_query_rows.extend(method_rows)
        method_df = pd.DataFrame(method_rows)

        summary = {
            "Metode": method,
            "Jumlah query dievaluasi": len(method_df),
            "mAP": method_df["AP"].mean(),
        }
        for k in top_k_values:
            summary[f"Precision@{k}"] = method_df[f"Precision@{k}"].mean()
            summary[f"Recall@{k}"] = method_df[f"Recall@{k}"].mean()

        summary_rows.append(summary)

        if progress_callback:
            progress_callback(
                total_queries,
                total_queries,
                f"Selesai menghitung ranking metode {method} ({method_number}/3)",
            )

    summary_df = pd.DataFrame(summary_rows)
    per_query_df = pd.DataFrame(per_query_rows)

    # Simpan hasil agar bisa diperiksa dan digunakan kembali untuk laporan.
    output_dir = Path(__file__).resolve().parents[1] / "results" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_dir / "evaluation_summary.csv", index=False)
    per_query_df.to_csv(output_dir / "evaluation_per_query.csv", index=False)

    return summary_df, per_query_df


if __name__ == "__main__":
    summary, details = evaluate_dataset()
    print("\n=== RINGKASAN EVALUASI CBIR ===")
    print(summary.to_string(index=False))
    print("\nFile tersimpan di results/evaluation/")
