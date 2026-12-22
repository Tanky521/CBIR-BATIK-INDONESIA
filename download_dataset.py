
from pathlib import Path
from huggingface_hub import snapshot_download

# =====================================
# KONFIGURASI DATASET
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "dataset" / "Batik-Indonesia"

REPO_ID = "muhammadsalmanalfaridzi/Batik-Indonesia"


# =====================================
# DOWNLOAD DATASET
# =====================================

def download_batik_dataset():

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 55)
    print("       BATIK FINDER - DATASET DOWNLOADER")
    print("=" * 55)

    print("\nRepository:", REPO_ID)
    print("Lokasi penyimpanan:", DATASET_DIR)

    try:

        dataset_path = snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            local_dir=str(DATASET_DIR)
        )

        print("\n" + "=" * 55)
        print("DOWNLOAD DATASET BERHASIL!")
        print("=" * 55)

        print("Dataset tersimpan di:")
        print(dataset_path)

        return True

    except Exception as e:

        print("\nDOWNLOAD DATASET GAGAL!")
        print("Penyebab:", str(e))

        return False


# =====================================
# MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    download_batik_dataset()