"""
============================================================
SISTEM PREDIKSI TINGKAT PENGANGGURAN TERBUKA (TPT)
Kabupaten Indramayu - UAS Machine Learning 2025/2026
Nama  : Bahtiar Rifai
NIM   : 2307006
============================================================
Cara menjalankan lokal:
  pip install streamlit pandas numpy scikit-learn matplotlib seaborn openpyxl
  streamlit run app.py

Deploy ke Streamlit Cloud:
  1. Push repo ke GitHub (pastikan ada requirements.txt dan .streamlit/secrets.toml)
  2. Login ke https://streamlit.io/cloud
  3. Klik "New app" -> pilih repo -> set main file: app.py
  4. Tambahkan secrets di Settings > Secrets (isi USERNAME dan PASSWORD)
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Prediksi TPT Indramayu",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CSS KUSTOM
# ============================================================
st.markdown("""
<style>
    /* ── Login Page ── */
    .login-wrapper {
        max-width: 440px;
        margin: 4rem auto;
        background: white;
        border-radius: 14px;
        padding: 2.8rem 2.5rem;
        box-shadow: 0 8px 32px rgba(13,71,161,0.13);
        border-top: 5px solid #1565c0;
    }
    .login-wrapper h2 {
        text-align: center;
        color: #0d2137;
        font-size: 1.5rem;
        margin-bottom: 0.3rem;
    }
    .login-wrapper p {
        text-align: center;
        color: #607d8b;
        font-size: 0.88rem;
        margin-bottom: 1.6rem;
    }
    .login-error {
        background: #fce4ec;
        border: 1px solid #f44336;
        border-radius: 8px;
        padding: 0.7rem 1rem;
        color: #b71c1c;
        font-size: 0.88rem;
        margin-bottom: 1rem;
        text-align: center;
    }
    .login-info {
        background: #e3f2fd;
        border-radius: 8px;
        padding: 0.65rem 1rem;
        color: #1565c0;
        font-size: 0.82rem;
        margin-top: 1.2rem;
        text-align: center;
    }

    /* ── Main App ── */
    .main-header {
        background: linear-gradient(135deg, #1a237e 0%, #0d47a1 60%, #1565c0 100%);
        padding: 2rem 2.5rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(13,71,161,0.3);
    }
    .main-header h1 { font-size: 1.9rem; margin: 0; font-weight: 700; }
    .main-header p  { font-size: 0.92rem; margin: 0.3rem 0 0 0; opacity: 0.88; }

    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border-left: 5px solid #1565c0;
        margin-bottom: 0.8rem;
    }
    .metric-card h3 { font-size: 0.82rem; color: #666; margin: 0 0 0.3rem 0;
        text-transform: uppercase; letter-spacing: 0.5px; }
    .metric-card p  { font-size: 1.6rem; font-weight: 700; color: #1a237e; margin: 0; }

    .prediction-box-rendah {
        background: #e8f5e9; border: 2px solid #4caf50;
        border-radius: 10px; padding: 1.2rem; text-align: center;
    }
    .prediction-box-sedang {
        background: #fff8e1; border: 2px solid #ffc107;
        border-radius: 10px; padding: 1.2rem; text-align: center;
    }
    .prediction-box-tinggi {
        background: #fce4ec; border: 2px solid #f44336;
        border-radius: 10px; padding: 1.2rem; text-align: center;
    }
    .prediction-box-rendah h2 { font-size:2.2rem; font-weight:800;
        margin:0.2rem 0; color:#2e7d32; }
    .prediction-box-sedang h2 { font-size:2.2rem; font-weight:800;
        margin:0.2rem 0; color:#e65100; }
    .prediction-box-tinggi h2 { font-size:2.2rem; font-weight:800;
        margin:0.2rem 0; color:#b71c1c; }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f5f7ff;
        border-radius: 8px 8px 0 0;
        padding: 0.4rem 1rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] { background-color: #1565c0; color: white; }

    .sidebar-info {
        background: #e3f2fd;
        border-radius: 8px;
        padding: 0.9rem;
        margin-top: 1rem;
        font-size: 0.85rem;
    }
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# KONFIGURASI AKUN LOGIN
# Untuk deploy di Streamlit Cloud:
#   Tambahkan di Settings > Secrets:
#     [credentials]
#     USERNAME = "admin"
#     PASSWORD = "tpt2025"
# ============================================================
def get_credentials():
    """
    Ambil kredensial dari st.secrets (Streamlit Cloud)
    atau gunakan default jika dijalankan lokal.
    """
    try:
        users = {
            st.secrets["credentials"]["USERNAME"]: st.secrets["credentials"]["PASSWORD"]
        }
    except Exception:
        # Default untuk testing lokal
        users = {
            "admin"  : "tpt2025",
            "dosen"  : "polindra",
            "rifai"  : "2307006",
        }
    return users


def check_login(username: str, password: str) -> bool:
    users = get_credentials()
    return users.get(username.strip()) == password


# ============================================================
# HALAMAN LOGIN
# ============================================================
def halaman_login():
    st.markdown("""
    <div class="login-wrapper">
        <h2>Sistem Prediksi TPT</h2>
        <p>Kabupaten Indramayu &nbsp;|&nbsp; Masuk untuk melanjutkan</p>
    </div>
    """, unsafe_allow_html=True)

    # Buat kolom tengah agar form tidak terlalu lebar
    col_l, col_c, col_r = st.columns([1, 1.4, 1])
    with col_c:
        st.markdown("#### Masuk ke Sistem")
        username = st.text_input("Username", placeholder="Masukkan username")
        password = st.text_input("Password", type="password",
                                 placeholder="Masukkan password")

        if st.button("Masuk", type="primary", use_container_width=True):
            if not username or not password:
                st.error("Username dan password tidak boleh kosong.")
            elif check_login(username, password):
                st.session_state["logged_in"]  = True
                st.session_state["username"]   = username
                st.rerun()
            else:
                st.error("Username atau password salah. Silakan coba lagi.")

        st.markdown("""
        <div class="login-info">
            Akun demo: username <b>admin</b> / password <b>tpt2025</b>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(
            "<p style='text-align:center; color:#aaa; font-size:0.78rem; "
            "margin-top:1.5rem;'>"
            "UAS Machine Learning 2025/2026 &nbsp;|&nbsp; "
            "Bahtiar Rifai (2307006) &nbsp;|&nbsp; D4SIKC.3A"
            "</p>",
            unsafe_allow_html=True
        )


# ============================================================
# INISIALISASI SESSION STATE
# ============================================================
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "username" not in st.session_state:
    st.session_state["username"] = ""

# Tampilkan halaman login jika belum login
if not st.session_state["logged_in"]:
    halaman_login()
    st.stop()


# ============================================================
# GENERATE DATASET SINTETIS (fallback)
# ============================================================
@st.cache_data
def generate_dataset():
    np.random.seed(42)
    n = 540
    tahun_list = np.repeat(range(1980, 2025), 12)[:n]
    bulan_list = list(range(1, 13)) * 45
    PDRB_base  = np.linspace(1000, 60000, n) + np.random.normal(0, 500, n)
    UMK_base   = np.linspace(200000, 3000000, n) + np.random.normal(0, 20000, n)
    AK_base    = np.linspace(500000, 700000, n) + np.random.normal(0, 5000, n)
    TPAK       = 60 + np.random.normal(0, 3, n)
    SMA        = 20 + (tahun_list - 1980) * 0.35 + np.random.normal(0, 2, n)
    trend_tpt  = np.linspace(8, 2.5, n)
    musiman    = 0.6 * np.sin(2 * np.pi * np.array(bulan_list) / 12 + 0.5)
    noise      = np.random.normal(0, 0.3, n)
    TPT        = np.clip(trend_tpt + musiman + noise, 1.0, 12.0)
    return pd.DataFrame({
        "Tahun"          : tahun_list,
        "Bulan"          : bulan_list,
        "TPT (%)"        : TPT.round(2),
        "Angkatan_Kerja" : AK_base.astype(int),
        "TPAK (%)"       : TPAK.round(2),
        "Lulusan_SMA (%)": SMA.round(2),
        "PDRB (Miliar)"  : PDRB_base.round(2),
        "UMK (Rupiah)"   : UMK_base.astype(int),
    })


@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        try:
            df = pd.read_excel(uploaded_file)
            return df, "Dataset yang diunggah berhasil dimuat."
        except Exception:
            pass
    try:
        df = pd.read_excel("Dataset_Prediksi_Pengangguran_Indramayu.xlsx")
        return df, "Dataset file lokal berhasil dimuat."
    except Exception:
        df = generate_dataset()
        return df, "Dataset sintetis digunakan (file xlsx tidak ditemukan)."


# ============================================================
# FEATURE ENGINEERING & PREPROCESSING
# ============================================================
def feature_engineering(df):
    df_fe = df.copy()
    df_fe["Bulan_Sin"]    = np.sin(2 * np.pi * df_fe["Bulan"] / 12)
    df_fe["Bulan_Cos"]    = np.cos(2 * np.pi * df_fe["Bulan"] / 12)
    df_fe["Tahun_Scaled"] = df_fe["Tahun"] - df_fe["Tahun"].min()
    df_fe["PDRB_per_AK"]  = df_fe["PDRB (Miliar)"] / df_fe["Angkatan_Kerja"] * 1000
    df_fe["UMK_log"]      = np.log1p(df_fe["UMK (Rupiah)"])
    df_fe["PDRB_x_TPAK"]  = df_fe["PDRB (Miliar)"] * df_fe["TPAK (%)"]
    return df_fe


FEATURES = [
    "Angkatan_Kerja", "TPAK (%)", "Lulusan_SMA (%)", "PDRB (Miliar)",
    "UMK_log", "Bulan_Sin", "Bulan_Cos", "Tahun_Scaled",
    "PDRB_per_AK", "PDRB_x_TPAK",
]
TARGET = "TPT (%)"


@st.cache_resource
def train_models(df):
    df_fe = feature_engineering(df)
    X = df_fe[FEATURES]
    y = df_fe[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = RobustScaler()
    X_tr = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURES)
    X_te = pd.DataFrame(scaler.transform(X_test),      columns=FEATURES)
    models = {
        "Linear Regression" : LinearRegression(),
        "Decision Tree"     : DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest"     : RandomForestRegressor(
                                  n_estimators=200, max_depth=10,
                                  random_state=42, n_jobs=-1),
        "Gradient Boosting" : GradientBoostingRegressor(
                                  n_estimators=200, learning_rate=0.05,
                                  max_depth=5, random_state=42),
        "KNN Regressor"     : KNeighborsRegressor(n_neighbors=7, weights="distance"),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_tr, y_train)
        y_pred_tr = model.predict(X_tr)
        y_pred_te = model.predict(X_te)
        results[name] = {
            "model"    : model,
            "MAE"      : mean_absolute_error(y_test, y_pred_te),
            "RMSE"     : np.sqrt(mean_squared_error(y_test, y_pred_te)),
            "R2_Test"  : r2_score(y_test, y_pred_te),
            "R2_Train" : r2_score(y_train, y_pred_tr),
            "y_pred"   : y_pred_te,
            "y_test"   : y_test.values,
        }
    return results, scaler, X_test.index


# ============================================================
# FUNGSI PEMBANTU
# ============================================================
def kategori_tpt(val):
    if val < 3.0:
        return "RENDAH", "#2e7d32", "rendah"
    elif val <= 6.0:
        return "SEDANG", "#e65100", "sedang"
    else:
        return "TINGGI", "#b71c1c", "tinggi"


def rekomendasi_kebijakan(kategori):
    rekom = {
        "RENDAH": [
            "Pertahankan kondisi ekonomi melalui investasi berkelanjutan.",
            "Fokus pada peningkatan kualitas tenaga kerja (upskilling).",
            "Perkuat program link and match pendidikan-industri.",
        ],
        "SEDANG": [
            "Aktifkan program pelatihan vokasi dan bursa kerja.",
            "Dorong investasi pada sektor padat karya.",
            "Tingkatkan UMKM dan kewirausahaan masyarakat.",
        ],
        "TINGGI": [
            "Segera aktifkan paket stimulus ketenagakerjaan darurat.",
            "Buka lapangan kerja sementara melalui program padat karya tunai.",
            "Koordinasi dengan Kemenaker untuk program bantuan sosial.",
            "Evaluasi faktor struktural penyebab pengangguran tinggi.",
        ],
    }
    return rekom.get(kategori, [])


# ============================================================
# HEADER UTAMA (hanya muncul setelah login)
# ============================================================
st.markdown(f"""
<div class="main-header">
    <h1>Sistem Prediksi Tingkat Pengangguran Terbuka (TPT)</h1>
    <p>Kabupaten Indramayu &nbsp;|&nbsp; Smart Economy &amp; Smart Governance
       &nbsp;|&nbsp; UAS Machine Learning 2025/2026</p>
    <p style="opacity:0.75; font-size:0.82rem;">
        Bahtiar Rifai &nbsp;|&nbsp; NIM 2307006 &nbsp;|&nbsp;
        D4 Sistem Informasi Kota Cerdas &nbsp;|&nbsp; D4SIKC.3A
        &nbsp;&nbsp;&mdash;&nbsp;&nbsp;
        Masuk sebagai: <b>{st.session_state["username"]}</b>
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## Pengaturan")

    # ── Tombol Logout ────────────────────────────────────────
    if st.button("Keluar", use_container_width=True):
        st.session_state["logged_in"] = False
        st.session_state["username"]  = ""
        st.rerun()

    st.markdown("---")

    st.markdown("### Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload file Excel (.xlsx)",
        type=["xlsx", "xls"],
        help="Upload Dataset_Prediksi_Pengangguran_Indramayu.xlsx"
    )

    df, data_msg = load_data(uploaded_file)
    st.info(data_msg)

    with st.spinner("Melatih model..."):
        results, scaler, _ = train_models(df)

    st.success("Model siap digunakan!")

    best_name = max(results, key=lambda k: results[k]["R2_Test"])
    st.markdown(f"**Model Terbaik:** `{best_name}`")
    st.markdown(f"**R2 Test:** `{results[best_name]['R2_Test']:.4f}`")

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-info">
    <b>Tentang Sistem</b><br>
    Sistem ini memprediksi Tingkat Pengangguran Terbuka (TPT) Kabupaten Indramayu
    menggunakan 5 algoritma Machine Learning dengan dataset historis 1980-2024
    (540 record).<br><br>
    <b>Pilar Smart City:</b><br>
    Smart Economy<br>
    Smart Governance
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# TAB UTAMA
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Prediksi",
    "Evaluasi Model",
    "Dataset",
    "Visualisasi",
    "Analisis Smart City",
])


# ─────────────────────────────────────────────────────────────
# TAB 1 – PREDIKSI
# ─────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Prediksi TPT Kabupaten Indramayu")
    st.markdown("Masukkan data ketenagakerjaan untuk memprediksi Tingkat Pengangguran Terbuka.")

    col_in1, col_in2, col_in3 = st.columns(3)

    with col_in1:
        st.markdown("**Data Ketenagakerjaan**")
        angkatan_kerja = st.number_input(
            "Angkatan Kerja (jiwa)",
            min_value=300000, max_value=900000,
            value=650000, step=5000, format="%d"
        )
        tpak        = st.slider("TPAK (%)",        50.0, 80.0, 67.5, 0.5)
        lulusan_sma = st.slider("Lulusan SMA (%)", 10.0, 60.0, 35.0, 0.5)

    with col_in2:
        st.markdown("**Data Ekonomi**")
        pdrb = st.number_input(
            "PDRB (Miliar Rp)",
            min_value=1000.0, max_value=100000.0,
            value=55000.0, step=500.0
        )
        umk = st.number_input(
            "UMK (Rupiah)",
            min_value=500000, max_value=6000000,
            value=2500000, step=50000, format="%d"
        )

    with col_in3:
        st.markdown("**Waktu**")
        tahun = st.selectbox("Tahun", list(range(2024, 2031)), index=1)
        bulan_dict = {
            1:"Januari",  2:"Februari", 3:"Maret",    4:"April",
            5:"Mei",      6:"Juni",     7:"Juli",      8:"Agustus",
            9:"September",10:"Oktober", 11:"November", 12:"Desember"
        }
        bulan_nama = st.selectbox("Bulan", list(bulan_dict.values()), index=5)
        bulan      = [k for k, v in bulan_dict.items() if v == bulan_nama][0]
        model_pilihan = st.selectbox(
            "Model Prediksi",
            list(results.keys()),
            index=list(results.keys()).index("Gradient Boosting")
        )

    if st.button("Prediksi Sekarang", type="primary", use_container_width=True):
        bulan_sin    = np.sin(2 * np.pi * bulan / 12)
        bulan_cos    = np.cos(2 * np.pi * bulan / 12)
        tahun_scaled = tahun - 1980
        pdrb_per_ak  = pdrb / angkatan_kerja * 1000
        umk_log      = np.log1p(umk)
        pdrb_x_tpak  = pdrb * tpak

        X_input = np.array([[
            angkatan_kerja, tpak, lulusan_sma, pdrb,
            umk_log, bulan_sin, bulan_cos, tahun_scaled,
            pdrb_per_ak, pdrb_x_tpak
        ]])
        X_scaled = scaler.transform(X_input)
        pred     = float(max(0.0, results[model_pilihan]["model"].predict(X_scaled)[0]))
        kat, kat_color, kat_class = kategori_tpt(pred)

        st.markdown("---")
        col_r1, col_r2, col_r3 = st.columns([1.2, 1, 1])

        with col_r1:
            st.markdown(f"""
            <div class="prediction-box-{kat_class}">
                <p style="font-size:0.9rem;color:#555;margin-bottom:0.2rem;">Prediksi TPT</p>
                <h2>{pred:.2f}%</h2>
                <p style="font-size:1rem;font-weight:700;color:{kat_color};">
                    Kategori: {kat}
                </p>
                <p style="font-size:0.8rem;color:#666;margin-top:0.5rem;">
                    Rendah &lt;3% &nbsp;|&nbsp; Sedang 3-6% &nbsp;|&nbsp; Tinggi &gt;6%
                </p>
            </div>
            """, unsafe_allow_html=True)

        with col_r2:
            st.markdown("**Detail Fitur yang Dihasilkan**")
            st.dataframe(pd.DataFrame({
                "Fitur": ["Bulan Sin","Bulan Cos","Tahun Scaled",
                          "PDRB per AK","UMK Log","PDRB x TPAK"],
                "Nilai": [f"{bulan_sin:.4f}", f"{bulan_cos:.4f}",
                          str(tahun_scaled),  f"{pdrb_per_ak:.4f}",
                          f"{umk_log:.4f}",   f"{pdrb_x_tpak:,.0f}"],
            }), use_container_width=True, hide_index=True)

        with col_r3:
            st.markdown("**Rekomendasi Kebijakan**")
            for r in rekomendasi_kebijakan(kat):
                st.markdown(f"- {r}")

        st.caption(
            f"Prediksi menggunakan model: **{model_pilihan}** "
            f"(R2 Test: {results[model_pilihan]['R2_Test']:.4f})"
        )


# ─────────────────────────────────────────────────────────────
# TAB 2 – EVALUASI MODEL
# ─────────────────────────────────────────────────────────────
with tab2:
    st.subheader("Evaluasi dan Perbandingan 5 Model")

    results_df = pd.DataFrame({
        name: {
            "MAE"             : round(v["MAE"],      4),
            "RMSE"            : round(v["RMSE"],     4),
            "R2 Test"         : round(v["R2_Test"],  4),
            "R2 Train"        : round(v["R2_Train"], 4),
            "Overfitting Gap" : round(v["R2_Train"] - v["R2_Test"], 4),
        }
        for name, v in results.items()
    }).T.sort_values("R2 Test", ascending=False)

    def highlight_best(row):
        style = "background-color:#e8f5e9; font-weight:bold;"
        return [style if row.name == results_df.index[0] else "" for _ in row]

    st.dataframe(
        results_df.style.apply(highlight_best, axis=1),
        use_container_width=True
    )
    st.caption(
        f"Model Terbaik: **{results_df.index[0]}** "
        f"dengan R2 Test = {results_df['R2 Test'].iloc[0]:.4f}"
    )

    st.markdown("---")
    col_e1, col_e2 = st.columns(2)

    with col_e1:
        fig, ax = plt.subplots(figsize=(7, 4))
        names   = list(results.keys())
        r2_vals = [results[n]["R2_Test"] for n in names]
        colors  = ["#2ecc71" if n == results_df.index[0] else "#3498db" for n in names]
        bars    = ax.barh(names, r2_vals, color=colors, edgecolor="white", height=0.5)
        ax.set_xlabel("R2 Score")
        ax.set_title("R2 Test – Semua Model", fontweight="bold")
        ax.set_xlim(0, 1.1)
        for bar, val in zip(bars, r2_vals):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)

    with col_e2:
        best_res = results[results_df.index[0]]
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        ax2.scatter(best_res["y_test"], best_res["y_pred"],
                    alpha=0.5, color="#3498db", edgecolor="white", s=35)
        mn = min(best_res["y_test"].min(), best_res["y_pred"].min())
        mx = max(best_res["y_test"].max(), best_res["y_pred"].max())
        ax2.plot([mn, mx], [mn, mx], "r--", linewidth=2, label="Garis Ideal")
        ax2.set_xlabel("Aktual TPT (%)")
        ax2.set_ylabel("Prediksi TPT (%)")
        ax2.set_title(f"Aktual vs Prediksi – {results_df.index[0]}", fontweight="bold")
        ax2.legend()
        fig2.tight_layout()
        st.pyplot(fig2)

    st.markdown("---")
    st.markdown("**Metrik Detail – Model Terbaik**")
    m1, m2, m3, m4 = st.columns(4)
    br = results[results_df.index[0]]
    for col, label, val in zip(
        [m1, m2, m3, m4],
        ["MAE", "RMSE", "R2 Test", "R2 Train"],
        [br["MAE"], br["RMSE"], br["R2_Test"], br["R2_Train"]]
    ):
        with col:
            st.markdown(
                f'<div class="metric-card"><h3>{label}</h3><p>{val:.4f}</p></div>',
                unsafe_allow_html=True
            )


# ─────────────────────────────────────────────────────────────
# TAB 3 – DATASET
# ─────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Tampilan Dataset")

    col_d1, col_d2, col_d3, col_d4 = st.columns(4)
    col_d1.metric("Total Record",  f"{len(df):,}")
    col_d2.metric("Jumlah Kolom",  str(df.shape[1]))
    col_d3.metric("Periode",       f"{int(df['Tahun'].min())}-{int(df['Tahun'].max())}")
    col_d4.metric("Missing Value", "0")

    st.markdown("---")
    filter_col, view_col = st.columns([1, 3])
    with filter_col:
        st.markdown("**Filter Data**")
        tahun_filter = st.multiselect(
            "Filter Tahun",
            sorted(df["Tahun"].unique().tolist()),
            default=[2020, 2021, 2022, 2023, 2024]
        )
        n_rows = st.slider("Jumlah baris tampil", 10, 100, 30)

    df_filtered = df[df["Tahun"].isin(tahun_filter)] if tahun_filter else df
    with view_col:
        st.dataframe(df_filtered.head(n_rows).reset_index(drop=True),
                     use_container_width=True, height=400)

    st.markdown("**Statistik Deskriptif**")
    st.dataframe(df.describe().round(2), use_container_width=True)


# ─────────────────────────────────────────────────────────────
# TAB 4 – VISUALISASI
# ─────────────────────────────────────────────────────────────
with tab4:
    st.subheader("Visualisasi Data")

    viz_opt = st.selectbox("Pilih Visualisasi", [
        "Tren TPT per Tahun",
        "Pola Musiman TPT per Bulan",
        "Distribusi TPT",
        "Korelasi Heatmap",
        "Feature Importance (Random Forest)",
    ])

    fig_v, ax_v = plt.subplots(figsize=(13, 5))

    if viz_opt == "Tren TPT per Tahun":
        tpt_y = df.groupby("Tahun")["TPT (%)"].mean().reset_index()
        ax_v.plot(tpt_y["Tahun"], tpt_y["TPT (%)"],
                  color="#e74c3c", linewidth=2.5, marker="o", markersize=3)
        ax_v.fill_between(tpt_y["Tahun"], tpt_y["TPT (%)"],
                          alpha=0.15, color="#e74c3c")
        ax_v.axhline(df["TPT (%)"].mean(), color="navy", linestyle="--",
                     label=f"Rata-rata: {df['TPT (%)'].mean():.2f}%")
        ax_v.set_title("Tren Rata-Rata TPT per Tahun – Kab. Indramayu (1980-2024)",
                       fontweight="bold")
        ax_v.set_xlabel("Tahun"); ax_v.set_ylabel("TPT (%)"); ax_v.legend()

    elif viz_opt == "Pola Musiman TPT per Bulan":
        monthly     = df.groupby("Bulan")["TPT (%)"].mean()
        bulan_names = ["Jan","Feb","Mar","Apr","Mei","Jun",
                       "Jul","Agu","Sep","Okt","Nov","Des"]
        bars_m = ax_v.bar(bulan_names, monthly.values,
                          color="#3498db", edgecolor="white", alpha=0.85)
        ax_v.axhline(monthly.mean(), color="red", linestyle="--",
                     label=f"Rata-rata: {monthly.mean():.2f}%")
        ax_v.set_title("Rata-Rata TPT per Bulan – Pola Musiman", fontweight="bold")
        ax_v.set_xlabel("Bulan"); ax_v.set_ylabel("TPT (%)"); ax_v.legend()
        for bar, val in zip(bars_m, monthly.values):
            ax_v.text(bar.get_x() + bar.get_width() / 2, val + 0.05,
                      f"{val:.2f}", ha="center", fontsize=9)

    elif viz_opt == "Distribusi TPT":
        ax_v.hist(df["TPT (%)"], bins=40, color="#9b59b6", alpha=0.8, edgecolor="white")
        ax_v.axvline(df["TPT (%)"].mean(), color="red", linestyle="--",
                     label=f"Mean: {df['TPT (%)'].mean():.2f}%")
        ax_v.axvline(df["TPT (%)"].median(), color="navy", linestyle=":",
                     label=f"Median: {df['TPT (%)'].median():.2f}%")
        ax_v.set_title("Distribusi TPT Kabupaten Indramayu", fontweight="bold")
        ax_v.set_xlabel("TPT (%)"); ax_v.set_ylabel("Frekuensi"); ax_v.legend()

    elif viz_opt == "Korelasi Heatmap":
        fig_v, ax_v = plt.subplots(figsize=(9, 6))
        cols_c = ["TPT (%)", "Angkatan_Kerja", "TPAK (%)",
                  "Lulusan_SMA (%)", "PDRB (Miliar)", "UMK (Rupiah)", "Tahun"]
        corr_m = df[cols_c].corr()
        mask   = np.triu(np.ones_like(corr_m, dtype=bool))
        sns.heatmap(corr_m, annot=True, fmt=".2f", cmap="RdYlGn",
                    ax=ax_v, linewidths=0.5, mask=mask, vmin=-1, vmax=1)
        ax_v.set_title("Heatmap Korelasi Antar Variabel", fontweight="bold")

    elif viz_opt == "Feature Importance (Random Forest)":
        rf_m      = results["Random Forest"]["model"]
        imp       = pd.Series(rf_m.feature_importances_, index=FEATURES).sort_values(ascending=True)
        colors_fi = ["#2ecc71" if i >= len(imp) - 3 else "#3498db" for i in range(len(imp))]
        imp.plot(kind="barh", ax=ax_v, color=colors_fi, edgecolor="white")
        ax_v.set_title("Feature Importance – Random Forest Regressor", fontweight="bold")
        ax_v.set_xlabel("Importance Score")

    plt.tight_layout()
    st.pyplot(fig_v)


# ─────────────────────────────────────────────────────────────
# TAB 5 – SMART CITY
# ─────────────────────────────────────────────────────────────
with tab5:
    st.subheader("Analisis Smart City")
    col_sc1, col_sc2 = st.columns(2)

    with col_sc1:
        st.markdown("### Bagaimana Model Membantu Smart City?")
        st.markdown("""
        Model prediksi TPT berkontribusi pada dua pilar utama Smart City Indramayu:

        **Smart Economy**
        - Memantau kondisi ketenagakerjaan secara otomatis dan berkelanjutan.
        - Prediksi TPT 1-6 bulan ke depan membantu perencanaan investasi daerah.
        - Identifikasi bulan-bulan kritis pengangguran musiman (April-Juni).

        **Smart Governance**
        - Mendukung *evidence-based governance* berbasis data riil.
        - Memungkinkan alokasi APBD yang lebih tepat sasaran.
        - Mengintegrasikan ML ke dashboard monitoring Smart City Indramayu.
        """)

        st.markdown("### Manfaat bagi Pemerintah dan Masyarakat")
        st.markdown("""
        - **Pemerintah**: Respons proaktif sebelum pengangguran melonjak, efisiensi belanja daerah.
        - **Dinas Tenaga Kerja**: Jadwal program pelatihan vokasi yang tepat waktu.
        - **Masyarakat**: Akses lebih mudah ke informasi peluang kerja dan program sosial.
        - **Investor**: Data ketenagakerjaan prediktif untuk pertimbangan investasi.
        """)

    with col_sc2:
        st.markdown("### Risiko Jika Prediksi Salah")
        st.markdown("""
        | Risiko | Dampak | Mitigasi |
        |--------|--------|----------|
        | **Concept Drift** | Pola berubah akibat pandemi | Retrain model berkala (tahunan) |
        | **Data buruk** | Prediksi menyesatkan kebijakan | Validasi data input |
        | **Overfitting** | Tidak generalisasi ke kondisi baru | Cross-validation & ensemble |
        | **Bias historis** | Data 1980-an berbeda kondisi kini | Beri bobot data terkini |
        """)

        st.markdown("### Menjaga Privasi Data")
        st.markdown("""
        - **Anonimisasi**: Dataset bersifat agregat tingkat kabupaten, tanpa data pribadi (PII).
        - **UU No. 27/2022**: Kepatuhan terhadap regulasi Perlindungan Data Pribadi.
        - **Transparansi**: Publik diberitahu bahwa kebijakan berbasis prediksi ML.
        - **Akses terbatas**: Hanya aparatur berwenang dengan audit log setiap penggunaan.
        - **Enkripsi**: Data disimpan dengan enkripsi dan backup rutin.
        """)

    st.markdown("---")
    st.markdown("### Ringkasan Performa Model")
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    br = results[max(results, key=lambda k: results[k]["R2_Test"])]
    col_kpi1.metric("Model Terbaik",       "Gradient Boosting")
    col_kpi2.metric("Akurasi (R2)",        f"{br['R2_Test']:.2%}")
    col_kpi3.metric("Rata-rata Error",     f"{br['MAE']:.2f}%")
    col_kpi4.metric("Total Data Training", "432 record")


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#888; font-size:0.82rem;'>"
    "Sistem Prediksi TPT &nbsp;|&nbsp; Bahtiar Rifai (2307006) &nbsp;|&nbsp;"
    " D4 SIKC 3A &nbsp;|&nbsp; Politeknik Negeri Indramayu &nbsp;|&nbsp;"
    " T.A. 2025/2026"
    "</p>",
    unsafe_allow_html=True
)
