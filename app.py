import json

import joblib
import pandas as pd
import streamlit as st

# =====================================================
# Konfigurasi Halaman
# =====================================================
st.set_page_config(
    page_title="Prediksi Harga Laptop",
    page_icon="💻",
    layout="centered",
)

# =====================================================
# Load Model & Opsi Dropdown
# =====================================================
@st.cache_resource
def load_model():
    return joblib.load("LaptopPricePrediction.pkl")


@st.cache_data
def load_options():
    with open("app_options.json") as f:
        return json.load(f)


model = load_model()
options = load_options()
cat_opts = options["categorical_options"]
num_ranges = options["numeric_ranges"]

# Mapping ordinal — HARUS SAMA PERSIS dengan proses training di notebook
CPU_TIER_MAP = {"entry": 1, "mid": 2, "high": 3, "premium": 4}
GPU_TIER_MAP = {"integrated": 1, "entry_gpu": 2, "high_gpu": 3}


def match_or_other(user_text: str, known_options: list, fallback: str = "Other") -> str:
    """
    Mencocokkan input teks bebas pengguna ke kategori yang dikenali model
    (case-insensitive, exact atau substring match). Jika tidak ditemukan,
    kembalikan nilai fallback ("Other"/"unknown") — aman karena
    OneHotEncoder pada model dilatih dengan handle_unknown="ignore".
    """
    text = user_text.strip()
    if not text:
        return fallback

    text_lower = text.lower()

    # 1. Exact match (case-insensitive)
    for opt in known_options:
        if opt.lower() == text_lower:
            return opt

    # 2. Substring match — input pengguna ada di dalam nama kategori
    candidates = [opt for opt in known_options if text_lower in opt.lower()]
    if candidates:
        # Pilih kandidat dengan nama terpendek (kemungkinan paling relevan)
        return min(candidates, key=len)

    # 3. Tidak ditemukan kecocokan apa pun
    return fallback

# =====================================================
# Header
# =====================================================
st.title("💻 Prediksi Harga Laptop")
st.markdown(
    """
Masukkan spesifikasi laptop di bawah ini untuk memprediksi estimasi harga
(dalam **INR**) menggunakan model Machine Learning terbaik
(XGBoost, hasil perbandingan 4 algoritma: Linear Regression, Decision Tree,
Random Forest, dan XGBoost).
"""
)

st.divider()

# =====================================================
# Form Input
# =====================================================
with st.form("prediction_form"):
    st.subheader("🏷️ Brand & Sistem")
    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Brand", cat_opts["brand"])
        os_input = st.text_input(
            "Sistem Operasi (OS)", value="Windows 11 Home (64-bit)",
            help="Contoh: Windows 11 Home (64-bit), Windows 10, DOS, macOS"
        )
    with col2:
        display_type = st.selectbox("Tipe Layar", cat_opts["display_type"])
        primary_use_case = st.selectbox("Kegunaan Utama", cat_opts["primary_use_case"])

    st.subheader("🧠 CPU & GPU")
    col3, col4 = st.columns(2)
    with col3:
        cpu_name_input = st.text_input(
            "Nama CPU", value="Intel Core i5",
            help="Contoh: Intel Core i5, AMD Ryzen 7 5800H, Intel Celeron N4500"
        )
        cpu_tier = st.selectbox("CPU Tier", cat_opts["cpu_tier"])
    with col4:
        gpu_name_input = st.text_input(
            "Nama GPU", value="Intel UHD Graphics",
            help="Contoh: NVIDIA GeForce RTX 3050, Intel UHD Graphics, AMD Radeon"
        )
        gpu_tier = st.selectbox("GPU Tier", cat_opts["gpu_tier"])

    st.subheader("🔋 Baterai")
    col5, col6 = st.columns(2)
    with col5:
        battery_info_input = st.text_input(
            "Info Baterai", value="",
            placeholder="Contoh: 4 Cell Battery, 56 Wh (opsional)",
            help="Boleh dikosongkan jika tidak diketahui"
        )
    with col6:
        battery_performance = st.selectbox("Performa Baterai", cat_opts["battery_performance"])

    st.subheader("⚙️ Spesifikasi Hardware")
    col7, col8 = st.columns(2)
    with col7:
        ram_gb = st.number_input(
            "RAM (GB)", min_value=1, max_value=128,
            value=int(num_ranges["ram_gb"]["median"]), step=1
        )
        storage_gb = st.number_input(
            "Storage (GB)", min_value=1, max_value=6144,
            value=int(num_ranges["storage_gb"]["median"]), step=1
        )
        refresh_rate_hz = st.number_input(
            "Refresh Rate (Hz)", min_value=1, max_value=240,
            value=int(num_ranges["refresh_rate_hz"]["median"]), step=1
        )
    with col8:
        vram_gb = st.number_input(
            "VRAM GPU Dedicated (GB)", min_value=0, max_value=24,
            value=int(num_ranges["vram_gb"]["median"]), step=1
        )
        weight_kg = st.number_input(
            "Berat (kg)", min_value=0.5, max_value=5.0,
            value=1.8, step=0.1
        )
        screen_size_inches = st.number_input(
            "Ukuran Layar (inci)", min_value=10.0, max_value=21.0,
            value=float(num_ranges["screen_size_inches"]["median"]), step=0.1
        )

    st.subheader("✨ Fitur Tambahan")
    col9, col10 = st.columns(2)
    with col9:
        is_touchscreen = st.checkbox("Touchscreen")
    with col10:
        has_backlit_keyboard = st.checkbox("Backlit Keyboard")

    submitted = st.form_submit_button("🔮 Prediksi Harga", use_container_width=True)

# =====================================================
# Prediksi
# =====================================================
if submitted:
    # Cocokkan input teks bebas ke kategori yang dikenali model
    cpu_name = match_or_other(cpu_name_input, cat_opts["cpu_name"], fallback="Other")
    gpu_name = match_or_other(gpu_name_input, cat_opts["gpu_name"], fallback="Other")
    os_ = match_or_other(os_input, cat_opts["os"], fallback="unknown")
    battery_info = match_or_other(battery_info_input, cat_opts["battery_info"], fallback="unknown")

    # Feature engineering — HARUS SAMA PERSIS dengan notebook training
    cpu_tier_score = CPU_TIER_MAP[cpu_tier]
    gpu_tier_score = GPU_TIER_MAP[gpu_tier]
    performance_score = cpu_tier_score + gpu_tier_score
    spec_score = ram_gb + (vram_gb * 2) + (storage_gb / 256)

    input_df = pd.DataFrame([{
        "brand": brand,
        "cpu_name": cpu_name,
        "gpu_name": gpu_name,
        "battery_info": battery_info,
        "cpu_tier": cpu_tier,
        "gpu_tier": gpu_tier,
        "battery_performance": battery_performance,
        "primary_use_case": primary_use_case,
        "display_type": display_type,
        "os": os_,
        "ram_gb": ram_gb,
        "vram_gb": vram_gb,
        "storage_gb": storage_gb,
        "weight_kg": weight_kg,
        "screen_size_inches": screen_size_inches,
        "refresh_rate_hz": refresh_rate_hz,
        "is_touchscreen": int(is_touchscreen),
        "has_backlit_keyboard": int(has_backlit_keyboard),
        "cpu_tier_score": cpu_tier_score,
        "gpu_tier_score": gpu_tier_score,
        "performance_score": performance_score,
        "spec_score": spec_score,
    }])

    prediction = model.predict(input_df)[0]

    st.divider()
    st.success("✅ Prediksi berhasil!")

    with st.expander("ℹ️ Kategori hasil pencocokan otomatis"):
        st.write(f"**CPU** → dikenali sebagai: `{cpu_name}`")
        st.write(f"**GPU** → dikenali sebagai: `{gpu_name}`")
        st.write(f"**OS** → dikenali sebagai: `{os_}`")
        st.write(f"**Info Baterai** → dikenali sebagai: `{battery_info}`")
        st.caption(
            "Jika hasilnya 'Other'/'unknown', model tetap bisa memprediksi "
            "(mengandalkan fitur lain seperti tier, RAM, VRAM, dll.), "
            "namun sedikit info spesifik CPU/GPU tersebut tidak terpakai."
        )
    st.metric(label="💰 Estimasi Harga Laptop", value=f"Rp {prediction:,.0f}")
    st.caption(
        "Estimasi dalam mata uang INR (Rupee India), mengikuti mata uang dataset "
        "asal (Smartprix). Hasil merupakan estimasi statistik, bukan harga pasti."
    )

    with st.expander("Lihat detail input yang digunakan model"):
        st.dataframe(input_df.T.rename(columns={0: "Nilai"}))

st.divider()
st.caption(
    "Model: XGBoost Regressor — dilatih dari 16.905 data laptop nyata. "
    "R² ≈ 0.83 pada data uji. Dibuat untuk keperluan pembelajaran."
)
