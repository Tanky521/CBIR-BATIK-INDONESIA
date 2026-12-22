
from pathlib import Path
import pandas as pd

from PIL import Image
from utils.search_engine import search_similar_images


ROOT = Path(__file__).resolve().parent

DATASET_DIR = ROOT / "dataset" / "Batik-Indonesia"

# Ambil satu gambar dari partisi query
split = pd.read_csv(
    ROOT / "metadata" / "split.csv"
)

query_row = split[
    split["partition"] == "query"
].iloc[0]

query_path = DATASET_DIR / query_row["relative_path"]

query_image = Image.open(
    query_path
).convert("RGB")

print("=" * 55)
print("        BATIK FINDER - SEARCH ENGINE TEST")
print("=" * 55)

print("\nGambar query:", query_path.name)
print("Kategori:", query_row["label"])


# Uji ketiga metode
methods = ["HSV", "LBP", "HSV-LBP"]

for method in methods:

    print("\n" + "=" * 55)
    print("METODE:", method)
    print("=" * 55)

    try:

        results = search_similar_images(
            query_image=query_image,
            method=method,
            top_k=5
        )

        print(
            results[
                ["label", "relative_path", "similarity"]
            ].to_string(index=False)
        )

        print("\nStatus:", method, "BERHASIL")

    except Exception as error:

        print("\nStatus:", method, "GAGAL")
        print("Error:", str(error))


print("\n" + "=" * 55)
print("PENGUJIAN SELESAI")
print("=" * 55)
