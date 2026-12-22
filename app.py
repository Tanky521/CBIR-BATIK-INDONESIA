import time
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from utils.search_engine import (
    load_feature_database,
    search_similar_images,
)

from utils.evaluation import evaluate_dataset
from download_dataset import download_batik_dataset

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Batik Finder | CBIR Indonesia",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset" / "Batik-Indonesia"
METADATA_DIR = ROOT / "metadata"


# ==========================================
# LOAD DATABASE
# ==========================================

@st.cache_resource
def get_database():
    """Muat database fitur sekali selama aplikasi berjalan."""
    return load_feature_database()


@st.cache_data
def get_split_data():
    split_path = METADATA_DIR / "split.csv"
    if not split_path.exists():
        return pd.DataFrame()
    return pd.read_csv(split_path)


def get_image_path(relative_path):
    """Bangun path gambar dari path relatif pada metadata."""
    return DATASET_DIR / str(relative_path)


def format_similarity(score):
    return f"{float(score) * 100:.2f}%"


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F5F0E6;
    color: #30251F;
}
header[data-testid="stHeader"] {
    background: transparent;
}
section[data-testid="stSidebar"] {
    background-color: #302019;
}
section[data-testid="stSidebar"] * {
    color: #F5EBDD !important;
}
.sidebar-title {
    font-size: 27px;
    font-weight: 800;
    color: #D9AE62;
    text-align: center;
    margin-bottom: 5px;
}
.sidebar-subtitle {
    text-align: center;
    font-size: 12px;
    color: #D8C5AC;
    margin-bottom: 30px;
}
.hero {
    background: linear-gradient(120deg, #352019, #65402C, #936A42);
    padding: 45px 40px;
    border-radius: 18px;
    color: #FFF8EC;
    margin-bottom: 25px;
    border: 1px solid #B18A50;
}
.hero h1 {
    color: #F1D49A;
    font-size: 42px;
    margin-bottom: 10px;
}
.hero p {
    color: #F5EBDD;
    font-size: 16px;
    line-height: 1.7;
}
.section-title {
    color: #543322;
    font-size: 25px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}
.info-card {
    background-color: #FFFCF5;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E4D5BE;
    min-height: 155px;
}
.info-card h3 {
    color: #81572F;
    font-size: 17px;
}
.info-card p {
    color: #675548;
    font-size: 14px;
    line-height: 1.6;
}
.feature-card {
    background-color: #FFFCF5;
    padding: 22px;
    border-radius: 14px;
    border-left: 5px solid #B68A4A;
    min-height: 145px;
}
.feature-card h3 {
    color: #593A27;
}
.feature-card p {
    color: #776455;
    font-size: 14px;
}
.footer {
    text-align: center;
    color: #8B7865;
    font-size: 12px;
    padding: 30px 0 10px 0;
}
.stButton > button {
    background-color: #80552F;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 600;
}
.stButton > button:hover {
    background-color: #A87942;
    color: white;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #79583E !important;
}
[data-testid="stMetricValue"] {
    color: #543322 !important;
}
[data-testid="stMetricDelta"] {
    color: #80552F !important;
}
.stApp p {
    color: #543D2D;
}
.result-card {
    background: #FFFCF5;
    border: 1px solid #E4D5BE;
    border-radius: 12px;
    padding: 12px;
    margin-bottom: 12px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# CEK KETERSEDIAAN DATABASE
# ==========================================

database = None
database_error = None

try:
    database = get_database()
except Exception as error:
    database_error = str(error)

split_df = get_split_data()


@st.cache_resource
def ensure_dataset():
    """Pastikan seluruh gambar dataset tersedia."""

    if split_df.empty or "relative_path" not in split_df.columns:
        return False

    missing_files = [
        path
        for path in split_df["relative_path"].astype(str)
        if not (DATASET_DIR / path).is_file()
    ]

    if not missing_files:
        return True

    st.info("Dataset belum lengkap. Mengunduh dataset dari Hugging Face...")

    success = download_batik_dataset()

    return success


with st.spinner("Memeriksa dan menyiapkan dataset batik..."):
    dataset_ready = ensure_dataset()

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

def go_to_search():
    st.session_state["main_menu"] = "🔍 Cari Batik"


with st.sidebar:
    st.markdown(
        '<div class="sidebar-title">🎨 BATIK FINDER</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sidebar-subtitle">CONTENT-BASED IMAGE RETRIEVAL</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    menu_options = [
        "🏠 Beranda",
        "🔍 Cari Batik",
        "🖼️ Dataset Batik",
        "📊 Evaluasi Model",
    ]

    if "main_menu" not in st.session_state:
        st.session_state["main_menu"] = menu_options[0]

    menu = st.radio(
        "MENU NAVIGASI",
        menu_options,
        key="main_menu",
        label_visibility="visible",
    )

    st.divider()
    st.markdown("""
    <div style="font-size:12px; color:#D8C5AC;">
        <b>CBIR BATIK INDONESIA</b><br><br>
        Sistem temu kembali citra batik menggunakan
        ekstraksi fitur warna dan tekstur.
    </div>
    """, unsafe_allow_html=True)

    if database is not None:
        st.success("Database fitur siap")
    else:
        st.warning("Database belum dapat dimuat")


# ==========================================
# HALAMAN BERANDA
# ==========================================

if menu == "🏠 Beranda":

    st.markdown("""
    <div class="hero">
        <h1>Batik Finder</h1>
        <p>
            Jelajahi keindahan motif batik Nusantara melalui teknologi
            <b>Content-Based Image Retrieval (CBIR)</b>.
            Temukan gambar batik yang memiliki kemiripan berdasarkan
            karakteristik warna dan tekstur.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Ringkasan Sistem</div>',
        unsafe_allow_html=True,
    )

    total_images = len(database["paths"]) if database else 0
    total_categories = (
        split_df["label"].nunique()
        if not split_df.empty and "label" in split_df.columns
        else 0
    )
    system_status = "Siap digunakan" if database is not None else "Periksa database"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Gambar", f"{total_images:,}" if total_images else "Belum dimuat")
    c2.metric("Kategori Batik", f"{total_categories:,}" if total_categories else "-")
    c3.metric("Ekstraksi Fitur", "HSV + LBP")
    c4.metric("Status Sistem", system_status)

    st.markdown(
        '<div class="section-title">Tentang Sistem</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.2, 1])
    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🔎 Apa itu Batik Finder?</h3>
            <p>
                Batik Finder merupakan aplikasi temu kembali citra berbasis
                konten yang mencari gambar batik berdasarkan kemiripan
                karakteristik visual.
            </p>
            <p>
                Sistem menggunakan fitur warna HSV dan tekstur
                Local Binary Pattern (LBP), serta kombinasi keduanya.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>🎯 Tujuan Sistem</h3>
            <p>
                • Mempermudah pencarian motif batik.<br>
                • Mengidentifikasi kemiripan visual gambar.<br>
                • Memanfaatkan ekstraksi fitur citra.<br>
                • Mendukung pelestarian batik Indonesia melalui teknologi digital.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Teknologi yang Digunakan</div>',
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="feature-card">
            <h3>🎨 HSV Color</h3>
            <p>Ekstraksi karakteristik warna menggunakan Hue, Saturation, dan Value.</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="feature-card">
            <h3>🔬 LBP Texture</h3>
            <p>Menganalisis pola tekstur lokal menggunakan Local Binary Pattern.</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="feature-card">
            <h3>📐 Cosine Similarity</h3>
            <p>Mengukur kemiripan fitur gambar query dengan gambar dalam database.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        '<div class="section-title">Mulai Pencarian</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Unggah gambar batik dan temukan koleksi gambar yang memiliki "
        "karakteristik visual serupa."
    )
    st.button(
        "Mulai Cari Motif Batik →",
        on_click=go_to_search,
    )


# ==========================================
# HALAMAN CARI BATIK
# ==========================================

elif menu == "🔍 Cari Batik":

    st.title("🔍 Pencarian Motif Batik")
    st.write(
        "Unggah gambar batik untuk mencari gambar serupa berdasarkan "
        "karakteristik warna dan tekstur."
    )

    if database is None:
        st.error(
            "Database fitur belum berhasil dimuat. "
            "Pastikan folder features dan metadata tersedia."
        )
        if database_error:
            with st.expander("Detail error"):
                st.code(database_error)
    else:
        with st.container(border=True):
            uploaded_file = st.file_uploader(
                "Pilih gambar batik",
                type=["jpg", "jpeg", "png"],
                help="Gunakan gambar batik yang jelas dan tidak terlalu kecil.",
            )

            col_method, col_topk = st.columns(2)
            with col_method:
                method = st.selectbox(
                    "Metode ekstraksi fitur",
                    ["HSV", "LBP", "HSV-LBP"],
                    index=2,
                    help="HSV untuk warna, LBP untuk tekstur, HSV-LBP untuk gabungan.",
                )
            with col_topk:
                top_k = st.selectbox(
                    "Jumlah hasil pencarian",
                    [5, 10, 20],
                    index=0,
                )

            search_clicked = st.button(
                "🔍 Cari Gambar Serupa",
                type="primary",
                disabled=uploaded_file is None,
            )

        if uploaded_file is not None:
            query_image = Image.open(uploaded_file).convert("RGB")
            st.markdown("### Gambar Query")
            st.image(
                query_image,
                caption=f"Gambar yang diunggah: {uploaded_file.name}",
                width=350,
            )

            if search_clicked:
                try:
                    start_time = time.perf_counter()
                    results = search_similar_images(
                        query_image=query_image,
                        method=method,
                        top_k=top_k,
                    )
                    elapsed = time.perf_counter() - start_time

                    st.session_state["search_results"] = results
                    st.session_state["search_method"] = method
                    st.session_state["search_time"] = elapsed
                    st.session_state["search_filename"] = uploaded_file.name

                except Exception as error:
                    st.error(f"Pencarian gagal: {error}")

        if "search_results" in st.session_state:
            results = st.session_state["search_results"]
            result_method = st.session_state.get("search_method", "-")
            elapsed = st.session_state.get("search_time", 0.0)
            result_filename = st.session_state.get("search_filename", "")

            # Hindari menampilkan hasil lama jika pengguna sudah mengganti file.
            current_filename = uploaded_file.name if uploaded_file is not None else ""
            if current_filename == result_filename:
                st.markdown("---")
                st.markdown("### Hasil Pencarian")
                m1, m2, m3 = st.columns(3)
                m1.metric("Metode", result_method)
                m2.metric("Jumlah hasil", len(results))
                m3.metric("Waktu pencarian", f"{elapsed:.3f} detik")

                if results.empty:
                    st.warning("Tidak ada hasil yang ditemukan.")
                else:
                    st.caption(
                        "Hasil diurutkan dari skor cosine similarity tertinggi. "
                        "Skor similarity bukan probabilitas atau akurasi klasifikasi."
                    )

                    display_cols = st.columns(3)
                    for index, row in results.iterrows():
                        col = display_cols[index % 3]
                        image_path = get_image_path(row["relative_path"])

                        with col:
                            if image_path.exists():
                                st.image(
                                    str(image_path),
                                    use_container_width=True,
                                )
                            else:
                                st.warning(
                                    f"Gambar tidak ditemukan: {row['relative_path']}"
                                )

                            st.markdown(f"**Peringkat {index + 1}**")
                            st.write(f"Kategori: **{row['label']}**")
                            score = float(row["similarity"])
                            st.write(
                                f"Similarity: **{format_similarity(score)}**"
                            )
                            st.progress(max(0.0, min(1.0, score)))
                            st.caption(Path(str(row["relative_path"])).name)



# ==========================================
# HALAMAN DATASET
# ==========================================

elif menu == "🖼️ Dataset Batik":

    st.title("🖼️ Dataset Batik")
    st.write(
        "Jelajahi koleksi gambar batik yang digunakan "
        "dalam database Content-Based Image Retrieval."
    )

    if split_df.empty:
        st.warning(
            "Metadata split.csv belum ditemukan "
            "atau belum dapat dibaca."
        )

    else:
        required_columns = {"relative_path", "label"}

        if not required_columns.issubset(split_df.columns):
            st.error(
                "Kolom relative_path dan/atau label "
                "tidak ditemukan di split.csv."
            )

        else:
            # ----------------------------------
            # RINGKASAN DATASET
            # ----------------------------------

            total = len(split_df)
            categories = split_df["label"].nunique()

            gallery_total = (
                (split_df["partition"] == "gallery").sum()
                if "partition" in split_df.columns
                else 0
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Total entri metadata",
                f"{total:,}"
            )

            c2.metric(
                "Jumlah kategori",
                f"{categories:,}"
            )

            c3.metric(
                "Data gallery",
                f"{gallery_total:,}"
            )

            st.markdown("---")

            # ----------------------------------
            # DISTRIBUSI KATEGORI
            # ----------------------------------

            st.markdown("### 📊 Distribusi Kategori Batik")

            category_counts = (
                split_df.groupby("label")
                .size()
                .sort_values(ascending=False)
            )

            st.caption(
                "Jumlah gambar pada masing-masing "
                "kategori batik."
            )

            st.bar_chart(
                category_counts,
                height=400,
                horizontal=True
            )

            st.markdown("---")

            # ----------------------------------
            # GALERI DATASET
            # ----------------------------------

            st.markdown("### 🖼️ Galeri Dataset")

            # Filter kategori
            category_options = [
                "Semua kategori"
            ] + sorted(
                split_df["label"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            selected_category = st.selectbox(
                "Filter kategori",
                category_options,
                key="dataset_category"
            )

            # Filter partisi
            col_filter1, col_filter2 = st.columns(2)

            with col_filter1:

                if "partition" in split_df.columns:

                    partition_options = [
                        "Semua data",
                        "gallery",
                        "query"
                    ]

                    selected_partition = st.selectbox(
                        "Filter partisi data",
                        partition_options,
                        key="dataset_partition"
                    )

                else:
                    selected_partition = "Semua data"

            with col_filter2:

                search_dataset = st.text_input(
                    "🔎 Cari nama file atau kategori",
                    placeholder="Contoh: Aceh1.jpg"
                )

            # ----------------------------------
            # PROSES FILTER
            # ----------------------------------

            gallery_df = split_df.copy()

            if selected_category != "Semua kategori":

                gallery_df = gallery_df[
                    gallery_df["label"].astype(str)
                    == selected_category
                ]

            if (
                selected_partition != "Semua data"
                and "partition" in gallery_df.columns
            ):

                gallery_df = gallery_df[
                    gallery_df["partition"]
                    == selected_partition
                ]

            if search_dataset.strip():

                keyword = search_dataset.strip().lower()

                gallery_df = gallery_df[
                    gallery_df["relative_path"]
                    .astype(str)
                    .str.lower()
                    .str.contains(keyword, regex=False)
                    |
                    gallery_df["label"]
                    .astype(str)
                    .str.lower()
                    .str.contains(keyword, regex=False)
                ]

            # Reset index agar galeri tersusun rapi
            gallery_df = gallery_df.reset_index(drop=True)

            # ----------------------------------
            # INFORMASI HASIL FILTER
            # ----------------------------------

            st.markdown("#### Hasil Filter")

            st.write(
                f"Menampilkan **{len(gallery_df):,}** "
                "gambar yang sesuai dengan filter."
            )

            if gallery_df.empty:

                st.warning(
                    "Tidak ada gambar yang sesuai "
                    "dengan filter pencarian."
                )

            else:

                # ----------------------------------
                # PAGINATION
                # ----------------------------------

                items_per_page = 20

                total_pages = (
                    len(gallery_df) + items_per_page - 1
                ) // items_per_page

                # Pastikan halaman tetap valid
                if "dataset_page" not in st.session_state:
                    st.session_state["dataset_page"] = 1

                if st.session_state["dataset_page"] > total_pages:
                    st.session_state["dataset_page"] = 1

                if st.session_state["dataset_page"] < 1:
                    st.session_state["dataset_page"] = 1

                selected_page = st.selectbox(
                    "Halaman galeri",
                    options=list(range(1, total_pages + 1)),
                    format_func=lambda x: (
                        f"Halaman {x} dari {total_pages}"
                    ),
                    key="dataset_page"
                )

                start_index = (
                    selected_page - 1
                ) * items_per_page

                end_index = start_index + items_per_page

                sample_df = gallery_df.iloc[
                    start_index:end_index
                ]

                st.caption(
                    f"Menampilkan gambar "
                    f"{start_index + 1}–"
                    f"{min(end_index, len(gallery_df))} "
                    f"dari {len(gallery_df):,} gambar."
                )

                # ----------------------------------
                # TAMPILAN GALERI
                # ----------------------------------

                image_cols = st.columns(4)

                for index, row in sample_df.iterrows():

                    col = image_cols[index % 4]

                    image_path = get_image_path(
                        row["relative_path"]
                    )

                    with col:

                        if image_path.exists():

                            st.image(
                                str(image_path),
                                use_container_width=True
                            )

                        else:

                            st.warning(
                                "File gambar tidak ditemukan."
                            )

                        st.markdown(
                            f"**{row['label']}**"
                        )

                        st.caption(
                            Path(
                                str(row["relative_path"])
                            ).name
                        )

                # ----------------------------------
                # NAVIGASI HALAMAN
                # ----------------------------------

                st.markdown("---")

                nav1, nav2, nav3 = st.columns(
                    [1, 2, 1]
                )

                with nav1:

                    if st.button(
                        "⬅️ Sebelumnya",
                        disabled=(selected_page == 1),
                        use_container_width=True
                    ):

                        st.session_state["dataset_page"] = (
                            selected_page - 1
                        )

                        st.rerun()

                with nav2:

                    st.markdown(
                        f"<div style='text-align:center;"
                        f"padding:8px;'>"
                        f"Halaman <b>{selected_page}</b> "
                        f"dari <b>{total_pages}</b>"
                        f"</div>",
                        unsafe_allow_html=True
                    )

                with nav3:

                    if st.button(
                        "Selanjutnya ➡️",
                        disabled=(selected_page == total_pages),
                        use_container_width=True
                    ):

                        st.session_state["dataset_page"] = (
                            selected_page + 1
                        )

                        st.rerun()

                # ----------------------------------
                # DETAIL GAMBAR
                # ----------------------------------

                st.markdown("---")

                st.markdown("### 🔍 Detail Gambar Dataset")

                image_options = gallery_df[
                    "relative_path"
                ].astype(str).tolist()

                path_to_label = dict(
                    zip(
                        gallery_df["relative_path"].astype(str),
                        gallery_df["label"].astype(str)
                    )
                )

                selected_image = st.selectbox(
                    "Pilih gambar untuk melihat detail",
                    image_options,
                    format_func=lambda path: (
                        f"{Path(path).name} "
                        f"({path_to_label[path]})"
                    ),
                    key="dataset_detail_image"
                )

                if selected_image:

                    detail_path = get_image_path(
                        selected_image
                    )

                    detail_col1, detail_col2 = st.columns(
                        [1, 1]
                    )

                    with detail_col1:

                        if detail_path.exists():

                            st.image(
                                str(detail_path),
                                caption=Path(
                                    selected_image
                                ).name,
                                use_container_width=True
                            )

                        else:

                            st.error(
                                "File gambar tidak ditemukan."
                            )

                    with detail_col2:

                        detail_row = gallery_df[
                            gallery_df["relative_path"]
                            .astype(str) == selected_image
                        ].iloc[0]

                        st.markdown("#### Informasi Gambar")

                        st.write(
                            f"**Nama file:** "
                            f"{Path(selected_image).name}"
                        )

                        st.write(
                            f"**Kategori:** "
                            f"{detail_row['label']}"
                        )

                        st.write(
                            f"**Relative path:** "
                            f"{selected_image}"
                        )

                        if "partition" in detail_row.index:

                            st.write(
                                f"**Partisi:** "
                                f"{detail_row['partition']}"
                            )

# ==========================================
# HALAMAN EVALUASI
# ==========================================


elif menu == "📊 Evaluasi Model":

    st.title("📊 Evaluasi Model CBIR")

    st.write(
        "Evaluasi performa pencarian gambar batik "
        "menggunakan metode HSV, LBP, dan HSV-LBP."
    )

    st.markdown("### Konfigurasi Evaluasi")

    st.info(
        "Evaluasi menggunakan 510 gambar query dan "
        "1.990 gambar gallery dari dataset kelompok."
    )

    if st.button("🚀 Jalankan Evaluasi Ketiga Metode"):

        progress = st.progress(0, text="Memulai evaluasi...")

        def update_progress(current, total, message):
            progress.progress(
                min(current / max(total, 1), 1.0),
                text=message
            )

        try:
            summary, details = evaluate_dataset(
                progress_callback=update_progress
            )

            st.session_state["evaluation_summary"] = summary
            st.session_state["evaluation_details"] = details

            progress.progress(1.0, text="Evaluasi selesai!")
            st.success("Ketiga metode berhasil dievaluasi!")

        except Exception as error:
            progress.empty()
            st.error(f"Evaluasi gagal: {error}")

    if "evaluation_summary" in st.session_state:

        summary = st.session_state["evaluation_summary"]
        details = st.session_state["evaluation_details"]

        st.markdown("---")
        st.markdown("### Hasil Perbandingan Metode")

        # Tabel hasil dalam persentase
        display = summary.copy()

        metric_columns = [
            column for column in display.columns
            if column in [
                "mAP",
                "Precision@5",
                "Precision@10",
                "Precision@20",
                "Recall@5",
                "Recall@10",
                "Recall@20"
            ]
        ]

        for column in metric_columns:
            display[column] = display[column].map(
                lambda x: f"{x * 100:.2f}%"
            )

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Visualisasi Perbandingan")

        selected_metric = st.selectbox(
            "Pilih metrik evaluasi",
            [
                "mAP",
                "Precision@5",
                "Precision@10",
                "Precision@20",
                "Recall@5",
                "Recall@10",
                "Recall@20"
            ]
        )

        chart_data = summary.set_index("Metode")[
            [selected_metric]
        ]

        st.bar_chart(chart_data)

        st.markdown("### Detail Metrik Evaluasi")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Jumlah Query",
            f"{details['query_path'].nunique():,}"
        )

        col2.metric(
            "Jumlah Metode",
            "3"
        )

        col3.metric(
            "Jumlah Pengujian",
            f"{len(details):,}"
        )

        st.markdown("### Unduh Hasil Evaluasi")

        st.download_button(
            "📥 Download Ringkasan Evaluasi",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name="evaluation_summary.csv",
            mime="text/csv"
        )

        st.download_button(
            "📥 Download Detail Evaluasi",
            data=details.to_csv(index=False).encode("utf-8"),
            file_name="evaluation_per_query.csv",
            mime="text/csv"
        )

    else:
        st.warning(
            "Evaluasi belum dijalankan. "
            "Klik tombol Jalankan Evaluasi Ketiga Metode."
        )

# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    BATIK FINDER | Content-Based Image Retrieval<br>
    Eksplorasi Motif Batik Indonesia dengan Teknologi Digital
</div>
""", unsafe_allow_html=True)
