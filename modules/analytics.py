import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Color Palette ────────────────────────────────────────────────────────────
PRIMARY   = "#4F46E5"   # Indigo
SECONDARY = "#7C3AED"   # Violet
SUCCESS   = "#059669"   # Emerald
WARNING   = "#D97706"   # Amber
DANGER    = "#DC2626"   # Red
INFO      = "#0284C7"   # Sky

CHART_COLORS = [
    "#4F46E5", "#7C3AED", "#059669", "#D97706", "#DC2626",
    "#0284C7", "#DB2777", "#2DD4BF", "#F59E0B", "#10B981"
]

LAYOUT_DEFAULTS = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#E2E8F0"),
    legend=dict(bgcolor="rgba(255,255,255,0.05)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
    margin=dict(l=20, r=20, t=50, b=20),
)


# ─── KPI Summary ──────────────────────────────────────────────────────────────
def get_kpi_summary(df_sales: pd.DataFrame, df_stock: pd.DataFrame) -> dict:
    # Handle empty DataFrame
    if df_sales.empty or df_stock.empty:
        return {
            "total_penjualan":  0,
            "total_produk":     0,
            "total_nilai":      0,
            "total_transaksi":  0,
            "produk_terlaris":  "—",
            "produk_terendah":  "—",
            "total_stok":       0,
        }
    
    total_penjualan  = int(df_sales["kuantitas_terjual"].sum())
    total_produk     = df_sales["nama_barang"].nunique()
    total_nilai      = df_sales["nilai_penjualan"].sum()
    total_transaksi  = len(df_sales)

    # Get top and low products safely
    sales_by_product = df_sales.groupby("nama_barang")["kuantitas_terjual"].sum()
    if len(sales_by_product) > 0:
        top_product = sales_by_product.idxmax()
        low_product = sales_by_product.idxmin()
    else:
        top_product = "—"
        low_product = "—"

    # Get latest stock safely
    if not df_stock.empty and len(df_stock) > 0:
        latest_date  = df_stock["tanggal"].max()
        current_stock = df_stock[df_stock["tanggal"] == latest_date]["jumlah_stok"].sum()
    else:
        current_stock = 0

    return {
        "total_penjualan":  total_penjualan,
        "total_produk":     total_produk,
        "total_nilai":      total_nilai,
        "total_transaksi":  total_transaksi,
        "produk_terlaris":  top_product,
        "produk_terendah":  low_product,
        "total_stok":       int(current_stock),
    }


# ─── Daily Analysis ───────────────────────────────────────────────────────────
def analyze_daily(df_sales: pd.DataFrame) -> dict:
    if df_sales.empty or len(df_sales) == 0:
        return {"data": pd.DataFrame({
            "tanggal": [],
            "total_qty": [],
            "total_nilai": [],
            "produk_terlaris": [],
            "qty_terlaris": [],
        })}
    
    daily = (
        df_sales.groupby("tanggal")
        .agg(total_qty=("kuantitas_terjual", "sum"),
             total_nilai=("nilai_penjualan", "sum"))
        .reset_index()
    )

    daily_top = (
        df_sales.groupby(["tanggal", "nama_barang"])["kuantitas_terjual"]
        .sum().reset_index()
    )
    daily_top = (
        daily_top.loc[daily_top.groupby("tanggal")["kuantitas_terjual"].idxmax()]
        .rename(columns={"nama_barang": "produk_terlaris", "kuantitas_terjual": "qty_terlaris"})
    )
    daily = daily.merge(daily_top[["tanggal", "produk_terlaris", "qty_terlaris"]], on="tanggal", how="left")

    return {"data": daily}


def plot_daily(df_sales: pd.DataFrame, selected_product: str = "Semua Produk") -> go.Figure:
    if selected_product != "Semua Produk":
        df = df_sales[df_sales["nama_barang"] == selected_product].copy()
    else:
        df = df_sales.copy()

    if df.empty or len(df) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="📊 Belum ada data untuk ditampilkan",
            showarrow=False,
            font=dict(size=16, color="#94A3B8")
        )
        fig.update_layout(
            title="📈 Analisis Penjualan Harian",
            **LAYOUT_DEFAULTS,
        )
        return fig

    daily = df.groupby("tanggal").agg(
        total_qty=("kuantitas_terjual", "sum"),
        total_nilai=("nilai_penjualan", "sum")
    ).reset_index()

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(go.Scatter(
        x=daily["tanggal"], y=daily["total_qty"],
        name="Kuantitas Terjual", fill="tozeroy",
        line=dict(color=PRIMARY, width=2),
        fillcolor="rgba(79,70,229,0.15)",
        mode="lines",
    ), secondary_y=False)

    fig.add_trace(go.Scatter(
        x=daily["tanggal"], y=daily["total_nilai"],
        name="Nilai Penjualan (Rp)", line=dict(color=SUCCESS, width=2, dash="dot"),
        mode="lines",
    ), secondary_y=True)

    # 7-day MA
    daily["ma7"] = daily["total_qty"].rolling(7).mean()
    fig.add_trace(go.Scatter(
        x=daily["tanggal"], y=daily["ma7"],
        name="MA 7 Hari", line=dict(color=WARNING, width=2, dash="dash"),
        mode="lines",
    ), secondary_y=False)

    fig.update_layout(
        title="📈 Analisis Penjualan Harian",
        xaxis=dict(title="Tanggal", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Kuantitas", gridcolor="rgba(255,255,255,0.05)"),
        yaxis2=dict(title="Nilai (Rp)", gridcolor="rgba(255,255,255,0.05)"),
        **LAYOUT_DEFAULTS,
    )
    return fig


# ─── Weekly Analysis ──────────────────────────────────────────────────────────
def analyze_weekly(df_sales: pd.DataFrame) -> dict:
    if df_sales.empty or len(df_sales) == 0:
        return {"data": pd.DataFrame({
            "tahun": [],
            "minggu": [],
            "total_qty": [],
            "total_nilai": [],
            "jumlah_transaksi": [],
            "label": [],
            "pct_change": [],
        })}
    
    weekly = (
        df_sales.groupby(["tahun", "minggu"])
        .agg(total_qty=("kuantitas_terjual", "sum"),
             total_nilai=("nilai_penjualan", "sum"),
             jumlah_transaksi=("nama_barang", "count"))
        .reset_index()
    )
    if not weekly.empty:
        weekly["label"] = weekly.apply(lambda r: f"W{int(r['minggu'])}-{int(r['tahun'])}", axis=1)
        weekly["pct_change"] = weekly["total_qty"].pct_change() * 100
    else:
        weekly["label"] = pd.Series(dtype="object")
        weekly["pct_change"] = pd.Series(dtype="float64")
    return {"data": weekly}


def plot_weekly(df_sales: pd.DataFrame) -> go.Figure:
    if df_sales.empty or len(df_sales) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="📊 Belum ada data untuk ditampilkan",
            showarrow=False,
            font=dict(size=16, color="#94A3B8")
        )
        fig.update_layout(
            title="📊 Analisis Penjualan Mingguan",
            **LAYOUT_DEFAULTS,
        )
        return fig
    
    weekly_data = analyze_weekly(df_sales)["data"]
    
    if weekly_data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="📊 Belum ada data untuk ditampilkan",
            showarrow=False,
            font=dict(size=16, color="#94A3B8")
        )
        fig.update_layout(
            title="📊 Analisis Penjualan Mingguan",
            **LAYOUT_DEFAULTS,
        )
        return fig

    colors = [SUCCESS if v >= 0 else DANGER for v in weekly_data["pct_change"].fillna(0)]

    fig = make_subplots(rows=2, cols=1,
                        subplot_titles=("Total Kuantitas Penjualan per Minggu", "Perubahan (%) Dibanding Minggu Sebelumnya"),
                        vertical_spacing=0.15)

    fig.add_trace(go.Bar(
        x=weekly_data["label"], y=weekly_data["total_qty"],
        name="Total Kuantitas", marker_color=PRIMARY,
        marker_line_color="rgba(255,255,255,0.2)", marker_line_width=0.5,
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=weekly_data["label"], y=weekly_data["total_qty"].rolling(4).mean(),
        name="MA 4 Minggu", line=dict(color=WARNING, width=2, dash="dash"),
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=weekly_data["label"], y=weekly_data["pct_change"],
        name="Perubahan (%)", marker_color=colors,
    ), row=2, col=1)

    fig.add_hline(y=0, line_color="rgba(255,255,255,0.3)", row=2, col=1)

    fig.update_layout(
        title="📊 Analisis Penjualan Mingguan",
        showlegend=True,
        **LAYOUT_DEFAULTS,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", tickangle=-45)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    return fig


# ─── Monthly Analysis ─────────────────────────────────────────────────────────
def analyze_monthly(df_sales: pd.DataFrame) -> dict:
    if df_sales.empty or len(df_sales) == 0:
        return {"data": pd.DataFrame({
            "tahun": [],
            "bulan": [],
            "total_qty": [],
            "total_nilai": [],
            "label": [],
            "produk_terlaris": [],
            "qty_terlaris": [],
        })}
    
    monthly = (
        df_sales.groupby(["tahun", "bulan"])
        .agg(total_qty=("kuantitas_terjual", "sum"),
             total_nilai=("nilai_penjualan", "sum"))
        .reset_index()
    )

    month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"Mei",6:"Jun",
                   7:"Jul",8:"Agu",9:"Sep",10:"Okt",11:"Nov",12:"Des"}
    if not monthly.empty:
        monthly["label"] = monthly.apply(lambda r: f"{month_names[int(r['bulan'])]} {int(r['tahun'])}", axis=1)
    else:
        monthly["label"] = pd.Series(dtype="object")

    # Top product per month
    top_per_month = (
        df_sales.groupby(["bulan", "nama_barang"])["kuantitas_terjual"]
        .sum().reset_index()
    )
    top_per_month = (
        top_per_month.loc[top_per_month.groupby("bulan")["kuantitas_terjual"].idxmax()]
        .rename(columns={"nama_barang": "produk_terlaris", "kuantitas_terjual": "qty_terlaris"})
    )
    monthly = monthly.merge(top_per_month, on="bulan", how="left")
    return {"data": monthly}


def plot_monthly(df_sales: pd.DataFrame) -> go.Figure:
    if df_sales.empty or len(df_sales) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text="📊 Belum ada data untuk ditampilkan",
            showarrow=False,
            font=dict(size=16, color="#94A3B8")
        )
        fig.update_layout(
            title="📅 Analisis Penjualan Bulanan",
            **LAYOUT_DEFAULTS,
        )
        return fig
    
    monthly_data = analyze_monthly(df_sales)["data"]
    
    if monthly_data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="📊 Belum ada data untuk ditampilkan",
            showarrow=False,
            font=dict(size=16, color="#94A3B8")
        )
        fig.update_layout(
            title="📅 Analisis Penjualan Bulanan",
            **LAYOUT_DEFAULTS,
        )
        return fig

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Kuantitas Penjualan Bulanan", "Nilai Penjualan Bulanan (Rp)"),
                        horizontal_spacing=0.12)

    fig.add_trace(go.Bar(
        x=monthly_data["label"], y=monthly_data["total_qty"],
        name="Kuantitas", marker_color=PRIMARY,
        text=monthly_data["total_qty"].apply(lambda v: f"{v:,.0f}"),
        textposition="outside", textfont=dict(size=10, color="#CBD5E1"),
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=monthly_data["label"], y=monthly_data["total_nilai"],
        name="Nilai (Rp)",
        marker=dict(color=monthly_data["total_nilai"],
                    colorscale=[[0, SECONDARY], [1, SUCCESS]]),
        text=monthly_data["total_nilai"].apply(lambda v: f"Rp{v/1e6:.1f}M"),
        textposition="outside", textfont=dict(size=10, color="#CBD5E1"),
    ), row=1, col=2)

    fig.update_layout(
        title="📅 Analisis Penjualan Bulanan",
        showlegend=True,
        **LAYOUT_DEFAULTS,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", tickangle=-45)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    return fig


# ─── Top Products ─────────────────────────────────────────────────────────────
def analyze_top_products(df_sales: pd.DataFrame, top_n: int = 10) -> dict:
    # Handle empty DataFrame
    if df_sales.empty:
        empty_df = pd.DataFrame({
            "nama_barang": [],
            "total_qty": [],
            "total_nilai": [],
            "frekuensi": [],
            "avg_harian": [],
            "rank": [],
        })
        return {"ranking": empty_df, "top10": empty_df}
    
    ranking = (
        df_sales.groupby("nama_barang")
        .agg(
            total_qty=("kuantitas_terjual", "sum"),
            total_nilai=("nilai_penjualan", "sum"),
            frekuensi=("tanggal", "nunique"),
            avg_harian=("kuantitas_terjual", "mean"),
        )
        .reset_index()
        .sort_values("total_qty", ascending=False)
        .reset_index(drop=True)
    )
    ranking["rank"] = ranking.index + 1
    top10 = ranking.head(top_n)
    return {"ranking": ranking, "top10": top10}


def plot_top_products(df_sales: pd.DataFrame, top_n: int = 10) -> go.Figure:
    data = analyze_top_products(df_sales, top_n)["top10"]
    
    fig = go.Figure()
    
    if data.empty:
        # Show empty chart with message
        fig.add_annotation(
            text="📊 Belum ada data untuk ditampilkan",
            showarrow=False,
            font=dict(size=16, color="#94A3B8")
        )
    else:
        data = data.sort_values("total_qty")
        fig.add_trace(go.Bar(
            y=data["nama_barang"],
            x=data["total_qty"],
            orientation="h",
            marker=dict(
                color=data["total_qty"],
                colorscale=[[0, "#312E81"], [0.5, PRIMARY], [1, "#A5B4FC"]],
            ),
            text=data["total_qty"].apply(lambda v: f"{v:,.0f}"),
            textposition="outside",
            textfont=dict(color="#E2E8F0", size=11),
        ))

    fig.update_layout(
        title=f"🏆 Top {top_n} Produk Terlaris (Berdasarkan Kuantitas)",
        xaxis=dict(title="Total Kuantitas Terjual", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="", gridcolor="rgba(255,255,255,0.05)"),
        **LAYOUT_DEFAULTS,
        height=350,
    )
    return fig


def plot_product_revenue(df_sales: pd.DataFrame, top_n: int = 10) -> go.Figure:
    data = analyze_top_products(df_sales, top_n)["top10"]

    fig = go.Figure(go.Treemap(
        labels=data["nama_barang"],
        parents=[""] * len(data),
        values=data["total_nilai"],
        texttemplate="<b>%{label}</b><br>Rp%{value:,.0f}",
        hovertemplate="<b>%{label}</b><br>Nilai: Rp%{value:,.0f}<extra></extra>",
        marker=dict(
            colorscale=[[0, "#1E1B4B"], [0.5, PRIMARY], [1, "#A5B4FC"]],
            line=dict(width=2, color="#1E293B"),
        ),
    ))
    fig.update_layout(
        title=f"💰 Treemap Nilai Penjualan Top {top_n} Produk",
        **LAYOUT_DEFAULTS,
    )
    return fig


def plot_product_trend(df_sales: pd.DataFrame, product_name: str) -> go.Figure:
    df = df_sales[df_sales["nama_barang"] == product_name].copy()
    monthly = df.groupby(["tahun", "bulan"])["kuantitas_terjual"].sum().reset_index()
    month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"Mei",6:"Jun",
                   7:"Jul",8:"Agu",9:"Sep",10:"Okt",11:"Nov",12:"Des"}
    if not monthly.empty:
        monthly["label"] = monthly.apply(lambda r: f"{month_names[int(r['bulan'])]}", axis=1)
    else:
        monthly["label"] = pd.Series(dtype="object")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["label"], y=monthly["kuantitas_terjual"],
        mode="lines+markers+text",
        line=dict(color=PRIMARY, width=3),
        marker=dict(size=8, color=PRIMARY, line=dict(color="white", width=2)),
        text=monthly["kuantitas_terjual"].apply(lambda v: f"{v:,}"),
        textposition="top center",
        textfont=dict(color="#CBD5E1", size=10),
        fill="tozeroy",
        fillcolor="rgba(79,70,229,0.15)",
        name=product_name,
    ))
    fig.update_layout(
        title=f"📦 Tren Penjualan Bulanan – {product_name}",
        xaxis=dict(title="Bulan", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Kuantitas", gridcolor="rgba(255,255,255,0.05)"),
        **LAYOUT_DEFAULTS,
    )
    return fig
