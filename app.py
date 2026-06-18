"""
Sistem Rekomendasi Stok Barang Retail - Versi Sederhana
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.data_loader import (
    load_data, save_sample_data, create_empty_dataframes,
    load_raw_file, auto_map_columns, calculate_missing_revenue,
    generate_synthetic_stock, process_cleaned_data
)
from modules.analytics      import get_kpi_summary, analyze_top_products, plot_top_products
from modules.forecasting    import forecast_all_products
from modules.recommendation import generate_recommendations

# ══════════════════════════════════════════════════════
# KONFIGURASI HALAMAN
# ══════════════════════════════════════════════════════
st.set_page_config(
    page_title="Sistem Stok Retail",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════
# CSS SEDERHANA & BERSIH
# ══════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }
.stApp { background: #0F172A; color: #E2E8F0; }
.main .block-container { padding: 1.5rem 2rem; max-width: 1200px; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #1E293B;
    border-right: 1px solid rgba(255,255,255,0.07);
}

/* Kartu Statistik */
.stat-box {
    background: #1E293B;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    border-left: 5px solid #4F46E5;
    margin-bottom: 0.5rem;
}
.stat-box.green  { border-left-color: #059669; }
.stat-box.yellow { border-left-color: #D97706; }
.stat-box.red    { border-left-color: #DC2626; }
.stat-icon  { font-size: 1.8rem; }
.stat-label { font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.4rem; }
.stat-value { font-size: 1.6rem; font-weight: 800; color: #F1F5F9; margin: 0.1rem 0; }
.stat-note  { font-size: 0.72rem; color: #64748B; }

/* Kotak Info/Penjelasan */
.info-box {
    background: rgba(79,70,229,0.1);
    border: 1px solid rgba(79,70,229,0.25);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
    font-size: 0.82rem;
    color: #A5B4FC;
    line-height: 1.6;
}
.info-box b { color: #C7D2FE; }

/* Kartu Rekomendasi */
.rek-box {
    background: #1E293B;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    border-left: 6px solid #4F46E5;
}
.rek-box.merah  { border-left-color: #DC2626; background: #1C1717; }
.rek-box.kuning { border-left-color: #D97706; background: #1C1A14; }
.rek-box.hijau  { border-left-color: #059669; background: #141C19; }
.rek-nama   { font-size: 1rem; font-weight: 700; color: #F1F5F9; margin-bottom: 0.4rem; }
.rek-label  { display:inline-block; padding:0.2rem 0.6rem; border-radius:20px; font-size:0.7rem; font-weight:700; margin-right:0.3rem; }
.lbl-tinggi { background:rgba(220,38,38,0.2); color:#FCA5A5; }
.lbl-sedang { background:rgba(217,119,6,0.2);  color:#FCD34D; }
.lbl-rendah { background:rgba(5,150,105,0.2);   color:#6EE7B7; }
.lbl-aksi   { background:rgba(79,70,229,0.2);   color:#A5B4FC; }
.rek-grid   { display:grid; grid-template-columns:repeat(3,1fr); gap:0.4rem; margin:0.6rem 0; }
.rek-item   { background:rgba(255,255,255,0.04); border-radius:8px; padding:0.4rem 0.6rem; }
.rek-item-label { font-size:0.62rem; color:#64748B; text-transform:uppercase; }
.rek-item-val   { font-size:0.88rem; font-weight:600; color:#E2E8F0; }
.rek-alasan { font-size:0.78rem; color:#94A3B8; line-height:1.55; border-top:1px solid rgba(255,255,255,0.06); padding-top:0.5rem; margin-top:0.4rem; }

/* Judul Halaman */
.page-title { font-size:1.6rem; font-weight:800; color:#F1F5F9; margin-bottom:0.2rem; }
.page-sub   { font-size:0.85rem; color:#64748B; margin-bottom:1rem; }

/* Step box */
.step-box {
    background:#1E293B;
    border-radius:10px;
    padding:0.8rem 1rem;
    margin-bottom:0.5rem;
    display:flex;
    align-items:center;
    gap:0.8rem;
}
.step-num { background:#4F46E5; color:white; border-radius:50%; width:28px; height:28px;
            display:flex; align-items:center; justify-content:center; font-weight:700;
            font-size:0.85rem; flex-shrink:0; }
.step-text { font-size:0.82rem; color:#CBD5E1; }

/* Tab */
.stTabs [data-baseweb="tab-list"] { background:#1E293B; border-radius:10px; padding:0.25rem; gap:0.2rem; }
.stTabs [data-baseweb="tab"]      { border-radius:8px; color:#94A3B8; padding:0.4rem 1rem; font-weight:500; }
.stTabs [aria-selected="true"]    { background:#4F46E5 !important; color:white !important; }

/* Divider */
hr { border-color:rgba(255,255,255,0.07); }

/* Scrollbar */
::-webkit-scrollbar       { width:5px; }
::-webkit-scrollbar-track { background:#0F172A; }
::-webkit-scrollbar-thumb { background:#334155; border-radius:4px; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════
@st.cache_data(show_spinner="⏳ Memuat data...")
def get_default_data():
    # Cek apakah ada file di folder data/
    default_sales = "data/data_penjualan.csv"
    default_stock = "data/data_stok.csv"
    if os.path.exists(default_sales) and os.path.exists(default_stock):
        return load_data(default_sales, default_stock)
    return load_data()

# get_data removed in favor of dynamic loader in sidebar

# ══════════════════════════════════════════════════════
# SIDEBAR NAVIGASI
# ══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:1rem 0 0.5rem;">
        <div style="font-size:2.5rem;">🏪</div>
        <div style="font-size:1rem; font-weight:800; color:#F1F5F9;">Sistem Stok Retail</div>
        <div style="font-size:0.72rem; color:#475569; margin-top:0.2rem;">Berbasis Kecerdasan Buatan</div>
    </div>
    <hr style="border-color:rgba(255,255,255,0.07); margin:0.5rem 0 1rem;">
    """, unsafe_allow_html=True)

    st.markdown("**📌 Pilih Halaman**")
    halaman = st.radio(
        "Menu",
        options=[
            "🏠  Beranda",
            "📊  Laporan Penjualan",
            "🔮  Prediksi Kebutuhan",
            "🤖  Rekomendasi Stok",
            "ℹ️  Panduan Penggunaan",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<hr style='border-color:rgba(255,255,255,0.07);'>", unsafe_allow_html=True)

    # Menggunakan satu metode perhitungan saja
    metode = "Linear Regression"

    st.markdown("<hr style='border-color:rgba(255,255,255,0.07);'>", unsafe_allow_html=True)
    
    # Upload Data
    st.markdown("**📁 Sumber Data**")
    gunakan_sample = st.toggle("Gunakan Data Sample", value=True)
    
    file_jual = None
    file_stok = None
    if not gunakan_sample:
        file_jual = st.file_uploader("Upload Data Penjualan (CSV/Excel)", type=["csv", "xlsx", "xls"])
        file_stok = st.file_uploader("Upload Data Stok (Opsional)", type=["csv", "xlsx", "xls"])
        
    # Load data safely
    if gunakan_sample:
        df_penjualan, df_stok = load_data()
    elif file_jual:
        with st.spinner("Memproses data..."):
            raw_sales = load_raw_file(file_jual)
            res_sales = auto_map_columns(raw_sales, "sales")
            
            # Tampilkan UI jika ada kolom wajib penjualan yang hilang
            if res_sales["missing"]:
                st.warning("⚠️ Beberapa kolom penjualan gagal dideteksi:")
                for m in res_sales["missing"]:
                    options = ["-"] + list(raw_sales.columns)
                    sel = st.selectbox(f"Petakan kolom untuk '{m}'", options=options, key=f"map_sales_{m}")
                    if sel != "-":
                        res_sales["mapped"].rename(columns={sel: m}, inplace=True)
                
                # Check ulang missing setelah mapping manual
                res_sales = auto_map_columns(res_sales["mapped"], "sales")
                
            if res_sales["missing"]:
                df_penjualan, df_stok = create_empty_dataframes()
                st.info("ℹ️ Silakan selesaikan pemetaan kolom di atas untuk melanjutkan.")
            else:
                df_penj_mapped = calculate_missing_revenue(res_sales["mapped"])
                
                if file_stok:
                    raw_stock = load_raw_file(file_stok)
                    res_stock = auto_map_columns(raw_stock, "stock")
                    
                    if res_stock["missing"]:
                        st.warning("⚠️ Beberapa kolom stok gagal dideteksi:")
                        for m in res_stock["missing"]:
                            options = ["-"] + list(raw_stock.columns)
                            sel = st.selectbox(f"Petakan kolom untuk '{m}'", options=options, key=f"map_stock_{m}")
                            if sel != "-":
                                res_stock["mapped"].rename(columns={sel: m}, inplace=True)
                        res_stock = auto_map_columns(res_stock["mapped"], "stock")
                        
                    if res_stock["missing"]:
                        df_stok_mapped = create_empty_dataframes()[1]
                        st.info("ℹ️ Silakan selesaikan pemetaan kolom stok di atas.")
                    else:
                        df_stok_mapped = res_stock["mapped"]
                else:
                    st.info("ℹ️ Stok tidak diupload. Sistem membuat data stok sintetis.")
                    df_stok_mapped = generate_synthetic_stock(df_penj_mapped)
                    
                # Final cleaning
                if not res_sales["missing"] and (not file_stok or not res_stock["missing"]):
                    df_penjualan, df_stok = process_cleaned_data(df_penj_mapped, df_stok_mapped)
                else:
                    df_penjualan, df_stok = create_empty_dataframes()
                
                if df_penjualan.empty:
                    st.warning("⚠️ Data belum lengkap atau format salah. Dashboard ditampilkan kosong.")
    else:
        df_penjualan, df_stok = create_empty_dataframes()
        st.info("📁 Silakan upload data penjualan (dan stok) atau gunakan data sampel.")

    st.markdown("<hr style='border-color:rgba(255,255,255,0.07);'>", unsafe_allow_html=True)

    # Info data - safe for empty DataFrame
    try:
        n_produk = df_penjualan["nama_barang"].nunique() if not df_penjualan.empty else 0
        n_hari   = df_penjualan["tanggal"].nunique() if not df_penjualan.empty else 0
        
        if n_produk > 0 and n_hari > 0:
            tgl_awal  = df_penjualan["tanggal"].min().strftime("%d %b %Y")
            tgl_akhir = df_penjualan["tanggal"].max().strftime("%d %b %Y")
            info_text = f"""
            <div style="background:#0F172A; border-radius:8px; padding:0.7rem 0.9rem; font-size:0.75rem; color:#64748B;">
                📦 <b style="color:#94A3B8;">{n_produk} Produk</b><br>
                📅 <b style="color:#94A3B8;">{n_hari} Hari</b> data penjualan<br>
                🗓️ {tgl_awal} – {tgl_akhir}
            </div>
            """
        else:
            info_text = """
            <div style="background:#0F172A; border-radius:8px; padding:0.7rem 0.9rem; font-size:0.75rem; color:#64748B;">
                📦 <b style="color:#94A3B8;">0 Produk</b><br>
                📅 <b style="color:#94A3B8;">0 Hari</b> data penjualan<br>
                🗓️ Belum ada data
            </div>
            """
    except Exception:
        info_text = """
        <div style="background:#0F172A; border-radius:8px; padding:0.7rem 0.9rem; font-size:0.75rem; color:#64748B;">
            📦 <b style="color:#94A3B8;">0 Produk</b><br>
            📅 <b style="color:#94A3B8;">0 Hari</b> data penjualan<br>
            🗓️ Belum ada data
        </div>
        """
    
    st.markdown(info_text, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("💾 Simpan Data Sample ke CSV", width='stretch'):
        save_sample_data("data")
        st.success("✅ Tersimpan di folder data/")

# ══════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════
def stat_card(icon, label, value, note="", warna=""):
    cls = f"stat-box {warna}"
    return f"""
    <div class="{cls}">
        <div class="stat-icon">{icon}</div>
        <div class="stat-label">{label}</div>
        <div class="stat-value">{value}</div>
        <div class="stat-note">{note}</div>
    </div>"""

def info(teks):
    st.markdown(f'<div class="info-box">💡 {teks}</div>', unsafe_allow_html=True)

def judul(icon, teks, sub=""):
    st.markdown(f'<div class="page-title">{icon} {teks}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="page-sub">{sub}</div>', unsafe_allow_html=True)

def kartu_rekomendasi(baris):
    prio  = baris["prioritas"]
    warna = {"TINGGI": "merah", "SEDANG": "kuning", "RENDAH": "hijau"}.get(prio, "hijau")
    badge = {"TINGGI": "lbl-tinggi", "SEDANG": "lbl-sedang", "RENDAH": "lbl-rendah"}.get(prio, "")
    jml   = baris["jumlah_rekomendasi"]
    jml_s = f"+{jml:,.0f}" if jml > 0 else (f"{jml:,.0f}" if jml < 0 else "Tidak ada perubahan")

    return f"""
    <div class="rek-box {warna}">
        <div class="rek-nama">📦 {baris['nama_barang']}</div>
        <span class="rek-label {badge}">● {prio}</span>
        <span class="rek-label lbl-aksi">{baris['rekomendasi']}</span>
        <div class="rek-grid">
            <div class="rek-item">
                <div class="rek-item-label">Stok Sekarang</div>
                <div class="rek-item-val">{baris['jumlah_stok_terkini']:,.0f} unit</div>
            </div>
            <div class="rek-item">
                <div class="rek-item-label">Perkiraan Butuh</div>
                <div class="rek-item-val">{baris['pred_bulan_depan']:,.0f} unit</div>
            </div>
            <div class="rek-item">
                <div class="rek-item-label">Perubahan Stok</div>
                <div class="rek-item-val">{jml_s}</div>
            </div>
        </div>
        <div class="rek-alasan">📝 <b>Alasan:</b> {baris['alasan']}</div>
    </div>"""

def fmt(v):
    try:
        if pd.isna(v):
            return "0"
        v = float(v)
        if v >= 1_000_000: return f"{v/1_000_000:.1f}Jt"
        if v >= 1_000:     return f"{v/1_000:.1f}Rb"
        return f"{v:,.0f}"
    except Exception:
        return "0"


# ══════════════════════════════════════════════════════════════════════════════
# HALAMAN 1 — BERANDA
# ══════════════════════════════════════════════════════════════════════════════
if halaman == "🏠  Beranda":
    judul("🏪", "Selamat Datang!", "Sistem Rekomendasi Stok Barang Retail Berbasis AI")

    info("""Aplikasi ini membantu Anda <b>menentukan berapa banyak stok yang harus disiapkan</b>
    untuk bulan depan — secara otomatis berdasarkan data penjualan yang ada.
    Gunakan menu di sebelah kiri untuk berpindah halaman.""")

    kpi = get_kpi_summary(df_penjualan, df_stok)

    # Baris 1
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(stat_card("📦", "Total Barang Terjual",
            fmt(kpi["total_penjualan"]) + " unit",
            "Jumlah semua produk terjual"), unsafe_allow_html=True)
    with c2:
        st.markdown(stat_card("💰", "Total Omzet",
            "Rp " + fmt(kpi["total_nilai"]),
            "Nilai penjualan keseluruhan", "green"), unsafe_allow_html=True)
    with c3:
        st.markdown(stat_card("🏷️", "Jumlah Produk",
            str(kpi["total_produk"]) + " jenis",
            "Produk yang aktif dijual", "yellow"), unsafe_allow_html=True)

    # Baris 2
    c4, c5 = st.columns(2)
    with c4:
        st.markdown(stat_card("🥇", "Produk Terlaris",
            kpi["produk_terlaris"],
            "Paling banyak terjual"), unsafe_allow_html=True)
    with c5:
        st.markdown(stat_card("⚠️", "Produk Penjualan Rendah",
            kpi["produk_terendah"],
            "Perlu evaluasi atau promosi", "red"), unsafe_allow_html=True)

    st.markdown("---")

    # Check if data is empty
    if df_penjualan.empty or len(df_penjualan) == 0:
        st.markdown("""
        <div style="background:#1C1717; border:2px solid rgba(79,70,229,0.3); border-radius:12px; 
                    padding:1.5rem; text-align:center; margin:1rem 0;">
            <div style="font-size:2rem; margin-bottom:0.5rem;">📁</div>
            <div style="font-size:1.1rem; font-weight:600; color:#E2E8F0; margin-bottom:0.5rem;">
                Silakan upload file Data Penjualan dan Data Stok terlebih dahulu.
            </div>
            <div style="font-size:0.85rem; color:#94A3B8; line-height:1.6;">
                Atau gunakan <b style="color:#A5B4FC;">Data Sample</b> yang sudah tersedia di Sidebar untuk melihat demo aplikasi.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Grafik top 10
        st.markdown("### 🏆 10 Produk Paling Laku")
        info("Grafik ini menunjukkan produk mana saja yang paling banyak dibeli pelanggan.")

        top10 = analyze_top_products(df_penjualan)["top10"].sort_values("total_qty")
        if not top10.empty:
            fig = go.Figure(go.Bar(
                y=top10["nama_barang"], x=top10["total_qty"],
                orientation="h",
                marker=dict(color=top10["total_qty"],
                            colorscale=[[0,"#312E81"],[0.5,"#4F46E5"],[1,"#A5B4FC"]]),
                text=top10["total_qty"].apply(lambda v: f"{v:,}"),
                textposition="outside", textfont=dict(color="#CBD5E1", size=11),
            ))
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#E2E8F0"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Jumlah Terjual"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                margin=dict(l=10,r=20,t=10,b=10), height=380,
            )
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("📊 Belum ada data untuk ditampilkan")


# ══════════════════════════════════════════════════════════════════════════════
# HALAMAN 2 — LAPORAN PENJUALAN
# ══════════════════════════════════════════════════════════════════════════════
elif halaman == "📊  Laporan Penjualan":
    judul("📊", "Laporan Penjualan", "Lihat tren penjualan harian, mingguan, dan bulanan")

    info("""Di sini Anda bisa melihat <b>kapan penjualan ramai dan kapan sepi</b>.
    Pilih tab di bawah untuk melihat laporan per hari, minggu, atau bulan.""")

    tab1, tab2, tab3 = st.tabs(["📅 Per Hari", "📆 Per Minggu", "🗓️ Per Bulan"])

    # ── Tab Harian ────────────────────────────────────────────────────────────
    with tab1:
        st.markdown("#### Penjualan Harian")
        info("Grafik ini menunjukkan total barang yang terjual setiap harinya. "
             "Garis oranye adalah rata-rata 7 hari (membantu melihat tren lebih jelas).")

        daily = df_penjualan.groupby("tanggal")["kuantitas_terjual"].sum().reset_index()
        daily["ma7"] = daily["kuantitas_terjual"].rolling(7).mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily["tanggal"], y=daily["kuantitas_terjual"],
            name="Terjual per Hari", fill="tozeroy",
            fillcolor="rgba(79,70,229,0.12)",
            line=dict(color="#4F46E5", width=1.5), mode="lines",
        ))
        fig.add_trace(go.Scatter(
            x=daily["tanggal"], y=daily["ma7"],
            name="Rata-rata 7 Hari", line=dict(color="#F59E0B", width=2.5, dash="dash"),
        ))
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#E2E8F0"),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Unit Terjual"),
            margin=dict(l=10,r=10,t=10,b=10), height=350,
        )
        st.plotly_chart(fig, width='stretch')

        # Hari terbaik vs terburuk
        if not daily.empty:
            c1, c2 = st.columns(2)
            with c1:
                best = daily.loc[daily["kuantitas_terjual"].idxmax()]
                st.markdown(stat_card("🏆", "Hari Penjualan Terbaik",
                    best["tanggal"].strftime("%d %b %Y"),
                    f"{best['kuantitas_terjual']:,} unit terjual", "green"), unsafe_allow_html=True)
            with c2:
                worst = daily.loc[daily["kuantitas_terjual"].idxmin()]
                st.markdown(stat_card("📉", "Hari Penjualan Terendah",
                    worst["tanggal"].strftime("%d %b %Y"),
                    f"{worst['kuantitas_terjual']:,} unit terjual", "red"), unsafe_allow_html=True)

    # ── Tab Mingguan ──────────────────────────────────────────────────────────
    with tab2:
        st.markdown("#### Penjualan Per Minggu")
        info("Melihat tren per minggu membantu Anda tahu apakah penjualan <b>sedang naik atau turun</b>. "
             "Batang hijau artinya naik dari minggu sebelumnya, merah artinya turun.")

        weekly = df_penjualan.groupby(["tahun","minggu"])["kuantitas_terjual"].sum().reset_index()
        if not weekly.empty:
            weekly["label"] = weekly.apply(lambda r: f"Mg-{int(r['minggu'])}", axis=1)
            weekly["selisih"] = weekly["kuantitas_terjual"].diff()
        else:
            weekly["label"] = pd.Series(dtype="object")
            weekly["selisih"] = pd.Series(dtype="float64")
            
        colors = ["#059669" if (v > 0 or pd.isna(v)) else "#DC2626"
                  for v in weekly["selisih"]]

        fig2 = go.Figure(go.Bar(
            x=weekly["label"], y=weekly["kuantitas_terjual"],
            marker_color=colors,
            text=weekly["kuantitas_terjual"].apply(lambda v: fmt(v)),
            textposition="outside", textfont=dict(size=9, color="#CBD5E1"),
        ))
        fig2.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#E2E8F0"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)", tickangle=-45),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Unit Terjual"),
            margin=dict(l=10,r=10,t=10,b=10), height=350,
        )
        st.plotly_chart(fig2, width='stretch')

        # Ringkasan
        if not weekly.empty:
            naik = (weekly["selisih"] > 0).sum()
            total_w = max(len(weekly) - 1, 0)
            mean_val = weekly['kuantitas_terjual'].mean()
            st.markdown(stat_card("📊", "Ringkasan Mingguan",
                f"{naik} dari {total_w} minggu mengalami kenaikan",
                f"Rata-rata per minggu: {fmt(mean_val)} unit"), unsafe_allow_html=True)
        else:
            st.info("📊 Belum ada data mingguan untuk ditampilkan.")

    # ── Tab Bulanan ──────────────────────────────────────────────────────────
    with tab3:
        st.markdown("#### Penjualan Per Bulan")
        info("Tampilan per bulan memberi gambaran besar tentang <b>musim ramai dan sepi</b> sepanjang tahun.")

        month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"Mei",6:"Jun",
                       7:"Jul",8:"Agu",9:"Sep",10:"Okt",11:"Nov",12:"Des"}
        monthly = df_penjualan.groupby(["tahun","bulan"])["kuantitas_terjual"].sum().reset_index()
        monthly["label"] = monthly["bulan"].map(month_names)

        fig3 = go.Figure(go.Bar(
            x=monthly["label"], y=monthly["kuantitas_terjual"],
            marker=dict(color=monthly["kuantitas_terjual"],
                        colorscale=[[0,"#1E1B4B"],[0.5,"#4F46E5"],[1,"#A5B4FC"]]),
            text=monthly["kuantitas_terjual"].apply(lambda v: f"{v:,}"),
            textposition="outside", textfont=dict(size=10, color="#CBD5E1"),
        ))
        fig3.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#E2E8F0"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Unit Terjual"),
            margin=dict(l=10,r=10,t=10,b=10), height=350,
        )
        st.plotly_chart(fig3, width='stretch')

        # Bulan terbaik
        if not monthly.empty:
            best_m = monthly.loc[monthly["kuantitas_terjual"].idxmax()]
            st.markdown(stat_card("🥇", "Bulan Terbaik",
                month_names[int(best_m["bulan"])] + f" {int(best_m['tahun'])}",
                f"{best_m['kuantitas_terjual']:,} unit terjual", "green"), unsafe_allow_html=True)
        else:
            st.info("📅 Belum ada data bulanan untuk ditampilkan.")


# ══════════════════════════════════════════════════════════════════════════════
# HALAMAN 3 — PREDIKSI KEBUTUHAN
# ══════════════════════════════════════════════════════════════════════════════
elif halaman == "🔮  Prediksi Kebutuhan":
    judul("🔮", "Prediksi Kebutuhan Stok", f"Menggunakan metode: {metode}")

    info(f"""Berdasarkan data penjualan sebelumnya, sistem akan <b>memperkirakan berapa unit
    yang dibutuhkan</b> untuk minggu depan dan bulan depan menggunakan <b>{metode}</b>.
    Semakin banyak data historis, semakin akurat prediksinya.""")

    with st.spinner("🤖 Menghitung prediksi..."):
        df_pred = forecast_all_products(df_penjualan, method=metode)

    # Ringkasan
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(stat_card("🔮", "Total Prediksi Bulan Depan",
            fmt(df_pred["pred_bulan_depan"].sum()) + " unit",
            "Semua produk dijumlah"), unsafe_allow_html=True)
    with c2:
        naik = (df_pred["tren_pct"] > 5).sum()
        st.markdown(stat_card("📈", "Produk Tren Naik",
            str(naik) + " produk", "Kenaikan >5%", "green"), unsafe_allow_html=True)
    with c3:
        turun = (df_pred["tren_pct"] < -5).sum()
        st.markdown(stat_card("📉", "Produk Tren Turun",
            str(turun) + " produk", "Penurunan >5%", "red"), unsafe_allow_html=True)

    st.markdown("---")

    # Grafik prediksi
    st.markdown("#### 📊 Perbandingan: Rata-rata Aktual vs Prediksi Bulan Depan")
    info("Batang <b>ungu</b> = rata-rata penjualan selama ini. "
         "Batang <b>biru</b> = perkiraan kebutuhan bulan depan. "
         "Jika batang biru lebih tinggi, artinya prediksi naik.")

    top15 = df_pred.head(15).sort_values("pred_bulan_depan")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=top15["nama_barang"], x=top15["avg_penjualan_bulan"],
        name="Rata-rata Sebelumnya", orientation="h",
        marker_color="rgba(124,58,237,0.5)",
    ))
    fig.add_trace(go.Bar(
        y=top15["nama_barang"], x=top15["pred_bulan_depan"],
        name="Prediksi Bulan Depan", orientation="h",
        marker_color="#4F46E5",
        text=top15["pred_bulan_depan"].apply(lambda v: f"{v:,.0f}"),
        textposition="outside", textfont=dict(size=9, color="#CBD5E1"),
    ))
    fig.update_layout(
        barmode="group",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#E2E8F0"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Unit"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        margin=dict(l=10,r=20,t=10,b=10), height=480,
    )
    st.plotly_chart(fig, width='stretch')

    st.markdown("---")

    # Tabel
    st.markdown("#### 📋 Tabel Lengkap Prediksi")
    info("Pilih produk pada filter di bawah, atau lihat semua produk sekaligus.")

    cari = st.text_input("🔍 Cari produk...", placeholder="Ketik nama produk...")
    df_show = df_pred.copy()
    if cari:
        df_show = df_show[df_show["nama_barang"].str.contains(cari, case=False)]

    tabel = df_show[[
        "nama_barang","avg_penjualan_bulan","pred_minggu_depan",
        "pred_bulan_depan","tren_label"
    ]].copy()
    tabel.columns = ["Nama Produk", "Rata-rata/Bulan", "Prediksi Minggu Depan",
                     "Prediksi Bulan Depan", "Tren"]
    st.dataframe(tabel, width='stretch', height=400)


# ══════════════════════════════════════════════════════════════════════════════
# HALAMAN 4 — REKOMENDASI STOK
# ══════════════════════════════════════════════════════════════════════════════
elif halaman == "🤖  Rekomendasi Stok":
    judul("🤖", "Rekomendasi Stok", "Saran pengadaan barang berdasarkan analisis AI")

    info("""Sistem secara otomatis menganalisis setiap produk dan memberikan saran:
    <b>Tambah Stok</b>, <b>Pertahankan</b>, atau <b>Kurangi Stok</b> —
    lengkap dengan alasan yang mudah dipahami.""")

    with st.spinner("🧠 Menganalisis semua produk..."):
        df_rek = generate_recommendations(df_penjualan, df_stok, method=metode)

    # Ringkasan prioritas
    tinggi = len(df_rek[df_rek["prioritas"] == "TINGGI"])
    sedang = len(df_rek[df_rek["prioritas"] == "SEDANG"])
    rendah = len(df_rek[df_rek["prioritas"] == "RENDAH"])
    tambah = len(df_rek[df_rek["rekomendasi"] == "Tambah Stok"])

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(stat_card("🔴", "Perlu Tindakan Segera",
            str(tinggi) + " produk", "Prioritas Tinggi", "red"), unsafe_allow_html=True)
    with c2:
        st.markdown(stat_card("🟡", "Perlu Dipantau",
            str(sedang) + " produk", "Prioritas Sedang", "yellow"), unsafe_allow_html=True)
    with c3:
        st.markdown(stat_card("🟢", "Kondisi Normal",
            str(rendah) + " produk", "Prioritas Rendah", "green"), unsafe_allow_html=True)
    with c4:
        st.markdown(stat_card("📦", "Harus Ditambah Stoknya",
            str(tambah) + " produk", "Order segera!"), unsafe_allow_html=True)

    st.markdown("---")

    # Filter
    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        filter_prio = st.multiselect(
            "Filter berdasarkan prioritas:",
            ["TINGGI", "SEDANG", "RENDAH"],
            default=["TINGGI", "SEDANG", "RENDAH"],
        )
    with col_f2:
        filter_aksi = st.multiselect(
            "Filter berdasarkan rekomendasi:",
            ["Tambah Stok", "Pertahankan Stok", "Kurangi Stok"],
            default=["Tambah Stok", "Pertahankan Stok", "Kurangi Stok"],
        )

    df_tampil = df_rek[
        df_rek["prioritas"].isin(filter_prio) &
        df_rek["rekomendasi"].isin(filter_aksi)
    ]

    st.markdown(f"**Menampilkan {len(df_tampil)} produk:**")

    if df_tampil.empty:
        st.info("Tidak ada produk yang sesuai filter.")
    else:
        # Kelompokkan berdasarkan prioritas
        for level in ["TINGGI", "SEDANG", "RENDAH"]:
            subset = df_tampil[df_tampil["prioritas"] == level]
            if len(subset) == 0:
                continue
            ikon = {"TINGGI":"🔴","SEDANG":"🟡","RENDAH":"🟢"}[level]
            keterangan = {"TINGGI":"— Perlu segera ditangani!",
                          "SEDANG":"— Pantau dan siapkan stok.",
                          "RENDAH":"— Stok masih aman."}[level]
            st.markdown(f"### {ikon} Prioritas {level} {keterangan}")
            for _, baris in subset.iterrows():
                st.markdown(kartu_rekomendasi(baris), unsafe_allow_html=True)

    st.markdown("---")

    # Grafik sederhana
    st.markdown("#### 📊 Perbandingan Stok Sekarang vs Kebutuhan Bulan Depan")
    info("Jika batang <b>biru (kebutuhan)</b> lebih panjang dari batang <b>hijau (stok sekarang)</b>, "
         "berarti stok Anda tidak cukup dan perlu ditambah.")

    data_g = df_rek.head(15).sort_values("pred_bulan_depan")
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=data_g["nama_barang"], x=data_g["jumlah_stok_terkini"],
        name="Stok Sekarang", orientation="h",
        marker_color="rgba(5,150,105,0.7)",
    ))
    fig.add_trace(go.Bar(
        y=data_g["nama_barang"], x=data_g["pred_bulan_depan"],
        name="Perkiraan Kebutuhan", orientation="h",
        marker_color="rgba(79,70,229,0.7)",
    ))
    fig.update_layout(
        barmode="group",
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#E2E8F0"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)", title="Unit"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        margin=dict(l=10,r=10,t=10,b=10), height=480,
    )
    st.plotly_chart(fig, width='stretch')

    # Download
    csv = df_rek[["nama_barang","prioritas","rekomendasi","jumlah_rekomendasi",
                  "jumlah_stok_terkini","pred_bulan_depan","alasan"]].to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Rekomendasi sebagai File Excel (CSV)",
        data=csv, file_name="rekomendasi_stok.csv", mime="text/csv",
        width='stretch',
    )


# ══════════════════════════════════════════════════════════════════════════════
# HALAMAN 5 — PANDUAN
# ══════════════════════════════════════════════════════════════════════════════
elif halaman == "ℹ️  Panduan Penggunaan":
    judul("ℹ️", "Panduan Penggunaan", "Cara menggunakan aplikasi ini langkah demi langkah")

    st.markdown("""
    <div style="background:#1E293B; border-radius:14px; padding:1.5rem; margin-bottom:1rem;">
        <div style="font-size:1rem; font-weight:700; color:#F1F5F9; margin-bottom:0.8rem;">
            🚀 Langkah-Langkah Penggunaan
        </div>
    """, unsafe_allow_html=True)

    steps = [
        ("Buka halaman <b>Beranda</b>",
         "Lihat ringkasan data penjualan: total omzet, produk terlaris, dan grafik top 10 produk."),
        ("Buka halaman <b>Laporan Penjualan</b>",
         "Analisis tren penjualan per hari, minggu, dan bulan. Gunakan tab untuk berpindah tampilan."),
        ("Buka halaman <b>Prediksi Kebutuhan</b>",
         "Sistem akan menghitung perkiraan berapa unit yang dibutuhkan bulan depan untuk tiap produk."),
        ("Buka halaman <b>Rekomendasi Stok</b>",
         "Dapatkan saran langsung: produk mana yang harus ditambah, dipertahankan, atau dikurangi stoknya — beserta alasannya."),
        ("Download hasilnya",
         "Klik tombol <b>Download</b> di halaman Rekomendasi Stok untuk menyimpan hasilnya ke Excel/CSV."),
    ]
    for i, (judul_s, desc) in enumerate(steps, 1):
        st.markdown(f"""
        <div class="step-box">
            <div class="step-num">{i}</div>
            <div class="step-text"><b style="color:#C7D2FE;">{judul_s}</b><br>{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    # Penjelasan metode
    st.markdown("### ⚙️ Apa Itu Metode Perhitungan?")
    info("""Sistem ini menggunakan algoritma kecerdasan buatan berbasis <b>Linear Regression</b> 
    yang menganalisis data penjualan masa lalu untuk <b>memperkirakan kebutuhan masa depan</b>.""")

    st.markdown("""
    <div class="stat-box">
        <div class="stat-icon">📏</div>
        <div class="stat-label">Linear Regression</div>
        <div style="font-size:0.82rem; color:#CBD5E1; margin-top:0.4rem;">
            Metode ini mencari garis tren dari data historis Anda dan
            memperpanjangnya ke depan untuk memprediksi jumlah stok yang akan terjual. <b>Sangat cocok untuk melihat tren pertumbuhan bisnis Anda secara keseluruhan.</b>
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Penjelasan prioritas
    st.markdown("### 🎯 Apa Arti Tingkat Prioritas?")
    pr_data = [
        ("🔴", "Prioritas TINGGI", "#DC2626",
         "Stok saat ini <b>tidak cukup</b> untuk memenuhi perkiraan permintaan bulan depan, "
         "dan/atau tren penjualan sedang <b>naik signifikan</b>. Harus segera ditambah stoknya."),
        ("🟡", "Prioritas SEDANG", "#D97706",
         "Stok mulai <b>menipis</b> atau ada tanda-tanda kenaikan permintaan. "
         "Perlu dipantau dan mulai dipersiapkan order tambahan."),
        ("🟢", "Prioritas RENDAH", "#059669",
         "Stok masih <b>cukup aman</b> untuk memenuhi kebutuhan bulan depan. "
         "Tidak perlu tindakan mendesak, cukup pertahankan pola pembelian saat ini."),
    ]
    for ikon, label, warna, desc in pr_data:
        st.markdown(f"""
        <div style="background:#1E293B; border-left:5px solid {warna}; border-radius:10px;
                    padding:0.9rem 1.1rem; margin-bottom:0.6rem;">
            <div style="font-size:0.95rem; font-weight:700; color:#F1F5F9;">{ikon} {label}</div>
            <div style="font-size:0.8rem; color:#94A3B8; margin-top:0.3rem; line-height:1.5;">{desc}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Format data
    st.markdown("### 📁 Format Data Jika Ingin Upload Data Sendiri")
    info("Saat ini aplikasi menggunakan <b>data sampel otomatis</b>. "
         "Jika Anda ingin menggunakan data toko sendiri, siapkan dua file CSV dengan format berikut:")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**📄 File 1: Data Penjualan**")
        st.dataframe(pd.DataFrame({
            "tanggal":         ["2025-01-01", "2025-01-01"],
            "nama_barang":     ["Beras 5kg",  "Minyak Goreng"],
            "kuantitas_terjual":[25,           30],
            "nilai_penjualan": [1625000,       1050000],
        }), width='stretch')
    with col_b:
        st.markdown("**📄 File 2: Data Stok**")
        st.dataframe(pd.DataFrame({
            "tanggal":     ["2025-12-31", "2025-12-31"],
            "nama_barang": ["Beras 5kg",  "Minyak Goreng"],
            "jumlah_stok": [500,           300],
        }), width='stretch')

