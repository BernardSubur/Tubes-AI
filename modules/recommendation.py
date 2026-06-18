import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from modules.forecasting import forecast_all_products

LAYOUT_DEFAULTS = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#E2E8F0"),
    legend=dict(bgcolor="rgba(255,255,255,0.05)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
    margin=dict(l=20, r=20, t=50, b=20),
)

# Priority thresholds
STOCK_CRITICAL_RATIO   = 0.5   # current_stock < 50% of pred_bulan → TINGGI
STOCK_LOW_RATIO        = 1.0   # current_stock < 100% of pred_bulan → SEDANG
TREND_HIGH_THRESHOLD   = 10.0  # tren_pct > 10% → boost priority
TREND_LOW_THRESHOLD    = -10.0 # tren_pct < -10% → reduce priority


def _score_product(row: dict) -> dict:
    """
    Multi-factor scoring to determine priority and recommendation.
    Factors:
      - Stock coverage ratio  (40%)
      - Trend direction       (30%)
      - Sales frequency       (20%)
      - Predicted demand      (10%)
    """
    pred_bulan    = max(row["pred_bulan_depan"], 1)
    current_stock = max(row["jumlah_stok_terkini"], 0)
    tren_pct      = row["tren_pct"]
    frekuensi     = row["frekuensi_hari"]
    avg_penjualan = row["avg_penjualan_bulan"]

    # 1. Coverage ratio
    coverage = current_stock / pred_bulan

    # 2. Frequency score (normalized 0-1)
    freq_score = min(frekuensi / 300.0, 1.0)  # 300 days ~ daily sales

    # 3. Trend score
    if tren_pct > TREND_HIGH_THRESHOLD:
        trend_score = 1.0
    elif tren_pct > 0:
        trend_score = 0.6
    elif tren_pct > TREND_LOW_THRESHOLD:
        trend_score = 0.3
    else:
        trend_score = 0.0

    # Composite urgency score (higher = more urgent to restock)
    urgency = (
        (1 - min(coverage, 2) / 2) * 0.40 +
        trend_score              * 0.30 +
        freq_score               * 0.20 +
        min(pred_bulan / 5000.0, 1.0) * 0.10
    )

    # ── Priority ──────────────────────────────────────────────────────────────
    if urgency >= 0.65:
        prioritas = "TINGGI"
        prioritas_icon = "🔴"
        prioritas_color = "#DC2626"
    elif urgency >= 0.35:
        prioritas = "SEDANG"
        prioritas_icon = "🟡"
        prioritas_color = "#D97706"
    else:
        prioritas = "RENDAH"
        prioritas_icon = "🟢"
        prioritas_color = "#059669"

    # ── Recommendation ────────────────────────────────────────────────────────
    stok_kurang = current_stock < pred_bulan
    stok_lebih  = current_stock > pred_bulan * 1.5

    if stok_kurang:
        tambah = max(0, round(pred_bulan * 1.2 - current_stock, 0))
        rekomendasi = "Tambah Stok"
        rekomendasi_icon = "📦 +"
        jumlah_rekomendasi = tambah

        if tren_pct > TREND_HIGH_THRESHOLD:
            alasan = (
                f"Permintaan meningkat signifikan ({tren_pct:+.1f}%) dan stok saat ini "
                f"({current_stock:,.0f} unit) tidak mencukupi prediksi bulan depan "
                f"({pred_bulan:,.0f} unit). Tambahkan {tambah:,.0f} unit segera."
            )
        else:
            alasan = (
                f"Stok saat ini ({current_stock:,.0f} unit) di bawah kebutuhan prediksi "
                f"({pred_bulan:,.0f} unit). Disarankan menambah {tambah:,.0f} unit "
                f"untuk memenuhi permintaan bulan depan."
            )

    elif stok_lebih:
        kurangi = round(current_stock - pred_bulan, 0)
        rekomendasi = "Kurangi Stok"
        rekomendasi_icon = "📦 -"
        jumlah_rekomendasi = -kurangi

        if tren_pct < TREND_LOW_THRESHOLD:
            alasan = (
                f"Permintaan menurun ({tren_pct:+.1f}%) dan stok saat ini "
                f"({current_stock:,.0f} unit) melebihi prediksi bulan depan ({pred_bulan:,.0f} unit). "
                f"Pertimbangkan mengurangi order {kurangi:,.0f} unit atau promosi clearance."
            )
        else:
            alasan = (
                f"Stok saat ini ({current_stock:,.0f} unit) melebihi kebutuhan prediksi "
                f"({pred_bulan:,.0f} unit). Tahan pembelian baru hingga stok turun ke level normal."
            )

    else:
        rekomendasi = "Pertahankan Stok"
        rekomendasi_icon = "✅"
        jumlah_rekomendasi = 0

        if tren_pct > TREND_HIGH_THRESHOLD:
            alasan = (
                f"Stok saat ini ({current_stock:,.0f} unit) mencukupi kebutuhan prediksi "
                f"({pred_bulan:,.0f} unit), namun tren meningkat ({tren_pct:+.1f}%). "
                f"Pantau ketat dan siapkan order tambahan jika tren berlanjut."
            )
        else:
            alasan = (
                f"Stok saat ini ({current_stock:,.0f} unit) sesuai dengan prediksi kebutuhan "
                f"({pred_bulan:,.0f} unit). Pertahankan pola pengadaan saat ini."
            )

    return {
        "prioritas":            prioritas,
        "prioritas_icon":       prioritas_icon,
        "prioritas_color":      prioritas_color,
        "rekomendasi":          rekomendasi,
        "rekomendasi_icon":     rekomendasi_icon,
        "jumlah_rekomendasi":   jumlah_rekomendasi,
        "alasan":               alasan,
        "urgency_score":        round(urgency, 3),
        "coverage_ratio":       round(coverage, 2),
    }


def generate_recommendations(
    df_sales: pd.DataFrame,
    df_stock: pd.DataFrame,
    method: str = "Linear Regression"
) -> pd.DataFrame:
    """
    Main function: merge forecast + stock data → generate AI recommendations.
    Handle empty DataFrame safely.
    """
    # Handle empty DataFrames
    if df_sales.empty or df_stock.empty:
        return pd.DataFrame({
            "nama_barang": [],
            "pred_bulan_depan": [],
            "jumlah_stok_terkini": [],
            "prioritas": [],
            "rekomendasi": [],
            "jumlah_rekomendasi": [],
            "alasan": [],
            "urgency_score": [],
            "coverage_ratio": [],
            "rank": [],
        })
    
    df_forecast = forecast_all_products(df_sales, method=method)
    
    # If forecast is empty, return empty recommendations
    if df_forecast.empty:
        return pd.DataFrame({
            "nama_barang": [],
            "pred_bulan_depan": [],
            "jumlah_stok_terkini": [],
            "prioritas": [],
            "rekomendasi": [],
            "jumlah_rekomendasi": [],
            "alasan": [],
            "urgency_score": [],
            "coverage_ratio": [],
            "rank": [],
        })

    # Latest stock per product
    latest_date = df_stock["tanggal"].max()
    df_latest_stock = (
        df_stock[df_stock["tanggal"] == latest_date]
        .groupby("nama_barang")["jumlah_stok"].sum()
        .reset_index()
        .rename(columns={"jumlah_stok": "jumlah_stok_terkini"})
    )

    df_rec = df_forecast.merge(df_latest_stock, on="nama_barang", how="left")
    df_rec["jumlah_stok_terkini"] = df_rec["jumlah_stok_terkini"].fillna(0)

    # Score each product
    scores = df_rec.apply(lambda row: _score_product(row.to_dict()), axis=1)
    df_scores = pd.DataFrame(list(scores))
    df_rec = pd.concat([df_rec, df_scores], axis=1)

    # Sort by urgency (most urgent first)
    df_rec = df_rec.sort_values("urgency_score", ascending=False).reset_index(drop=True)
    df_rec["rank"] = df_rec.index + 1

    return df_rec


def plot_recommendation_matrix(df_rec: pd.DataFrame) -> go.Figure:
    """Scatter plot: coverage ratio vs trend % with priority color coding."""
    color_map = {"TINGGI": "#DC2626", "SEDANG": "#D97706", "RENDAH": "#059669"}
    df_rec["color"] = df_rec["prioritas"].map(color_map)

    fig = go.Figure()

    for prioritas, group in df_rec.groupby("prioritas"):
        fig.add_trace(go.Scatter(
            x=group["coverage_ratio"],
            y=group["tren_pct"],
            mode="markers+text",
            name=f"Prioritas {prioritas}",
            text=group["nama_barang"],
            textposition="top center",
            textfont=dict(size=9, color="#CBD5E1"),
            marker=dict(
                size=group["avg_penjualan_bulan"].apply(lambda v: max(8, min(30, v / 30))),
                color=color_map[prioritas],
                opacity=0.85,
                line=dict(color="white", width=1),
            ),
            hovertemplate=(
                "<b>%{text}</b><br>"
                "Coverage: %{x:.2f}x<br>"
                "Tren: %{y:+.1f}%<br>"
                "<extra></extra>"
            ),
        ))

    # Quadrant lines
    fig.add_vline(x=1.0, line_color="rgba(255,255,255,0.2)", line_dash="dash")
    fig.add_hline(y=0.0, line_color="rgba(255,255,255,0.2)", line_dash="dash")

    # Annotations for quadrants
    ann_style = dict(showarrow=False, font=dict(size=10, color="rgba(255,255,255,0.35)"))
    fig.add_annotation(x=0.25, y=20, text="⚠️ Stok Rendah,\nTren Naik", **ann_style)
    fig.add_annotation(x=2.0,  y=20, text="✅ Stok Aman,\nTren Naik",  **ann_style)
    fig.add_annotation(x=0.25, y=-20, text="🔴 Stok Rendah,\nTren Turun", **ann_style)
    fig.add_annotation(x=2.0,  y=-20, text="📦 Stok Berlebih,\nTren Turun", **ann_style)

    fig.update_layout(
        title="🎯 Matriks Rekomendasi: Coverage vs Tren",
        xaxis=dict(title="Rasio Coverage (Stok / Prediksi)", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Tren Penjualan (%)", gridcolor="rgba(255,255,255,0.05)"),
        **LAYOUT_DEFAULTS,
    )
    return fig


def plot_urgency_gauge(df_rec: pd.DataFrame) -> go.Figure:
    """Bar chart of urgency scores per product."""
    data = df_rec.sort_values("urgency_score", ascending=True).tail(15)
    colors = [
        "#DC2626" if p == "TINGGI" else "#D97706" if p == "SEDANG" else "#059669"
        for p in data["prioritas"]
    ]

    fig = go.Figure(go.Bar(
        y=data["nama_barang"],
        x=data["urgency_score"],
        orientation="h",
        marker_color=colors,
        marker_line_color="rgba(255,255,255,0.1)",
        marker_line_width=1,
        text=data["urgency_score"].apply(lambda v: f"{v:.2f}"),
        textposition="outside",
        textfont=dict(color="#CBD5E1", size=10),
        hovertemplate=(
            "<b>%{y}</b><br>Urgency Score: %{x:.3f}<extra></extra>"
        ),
    ))

    fig.add_vline(x=0.65, line_color="#DC2626", line_dash="dash",
                  annotation_text="Batas Tinggi", annotation_position="top",
                  annotation_font=dict(color="#FCA5A5", size=10))
    fig.add_vline(x=0.35, line_color="#D97706", line_dash="dash",
                  annotation_text="Batas Sedang", annotation_position="top",
                  annotation_font=dict(color="#FCD34D", size=10))

    fig.update_layout(
        title="🚨 Urgency Score Produk (Semakin Tinggi = Makin Mendesak)",
        xaxis=dict(title="Urgency Score (0–1)", gridcolor="rgba(255,255,255,0.05)", range=[0, 1.1]),
        yaxis=dict(title=""),
        **LAYOUT_DEFAULTS,
    )
    return fig


def plot_stock_vs_forecast(df_rec: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Compare current stock vs predicted need."""
    data = df_rec.head(top_n).sort_values("pred_bulan_depan")

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=data["nama_barang"],
        x=data["jumlah_stok_terkini"],
        name="Stok Saat Ini",
        orientation="h",
        marker_color="rgba(16,185,129,0.7)",
        marker_line_color="#10B981",
        marker_line_width=1,
    ))

    fig.add_trace(go.Bar(
        y=data["nama_barang"],
        x=data["pred_bulan_depan"],
        name="Prediksi Kebutuhan",
        orientation="h",
        marker_color="rgba(79,70,229,0.7)",
        marker_line_color="#4F46E5",
        marker_line_width=1,
    ))

    fig.update_layout(
        title="📊 Stok Saat Ini vs Prediksi Kebutuhan Bulan Depan",
        barmode="group",
        xaxis=dict(title="Kuantitas", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title=""),
        **LAYOUT_DEFAULTS,
    )
    return fig
