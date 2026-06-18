from modules.analytics import INFO
import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import plotly.graph_objects as go
# pyrefly: ignore [missing-import]
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_percentage_error
import warnings
warnings.filterwarnings("ignore")

PRIMARY   = "#4F46E5"
SUCCESS   = "#059669"
WARNING   = "#D97706"
DANGER    = "#DC2626"
SECONDARY = "#7C3AED"

LAYOUT_DEFAULTS = dict(
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#E2E8F0"),
    legend=dict(bgcolor="rgba(255,255,255,0.05)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
    margin=dict(l=20, r=20, t=50, b=20),
)


def moving_average_forecast(series: pd.Series, window: int = 4) -> float:
    """
    1. MOVING AVERAGE (Rata-rata Bergerak)
    Rumus Dasar: (X_1 + X_2 + ... + X_N) / N
    Keterangan: Mengambil nilai rata-rata kuantitas terjual dari N periode terakhir (window).
    Model ini sangat cocok untuk meredam lonjakan data sesaat (noise) dan mencari titik yang paling stabil.
    """
    if len(series) < window:
        return float(series.mean()) if len(series) > 0 else 0.0
    return float(series.tail(window).mean())


def linear_regression_forecast(series: pd.Series, periods_ahead: int = 1) -> float:
    """
    2. LINEAR REGRESSION (Regresi Linear)
    Rumus Dasar: Y = aX + b
    Keterangan: Menarik garis tren prediksi menggunakan algoritma dari module sklearn.LinearRegression.
    Y = Prediksi Kuantitas Penjualan, X = Indeks Waktu (Periode).
    Model ini sangat cocok untuk barang yang pertumbuhannya konsisten (naik terus atau turun terus).
    """
    if len(series) < 3:
        return float(series.mean()) if len(series) > 0 else 0.0
    X = np.arange(len(series)).reshape(-1, 1)
    y = series.values
    model = LinearRegression()
    model.fit(X, y)
    future_X = np.array([[len(series) + periods_ahead - 1]])
    pred = model.predict(future_X)[0]
    return max(0.0, float(pred))


def polynomial_regression_forecast(series: pd.Series, degree: int = 2, periods_ahead: int = 1) -> float:
    """
    3. POLYNOMIAL REGRESSION (Regresi Polinomial Orde-2)
    Rumus Dasar: Y = aX^2 + bX + c
    Keterangan: Membuat garis prediksi melengkung (kurva parabola) menggunakan PolynomialFeatures dari sklearn.
    Model ini cocok untuk barang musiman/viral yang penjualannya sempat melonjak tapi kurvanya mulai melengkung turun.
    """
    if len(series) < degree + 2:
        return linear_regression_forecast(series, periods_ahead)
    X = np.arange(len(series)).reshape(-1, 1)
    y = series.values
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X, y)
    future_X = np.array([[len(series) + periods_ahead - 1]])
    pred = model.predict(future_X)[0]
    return max(0.0, float(pred))


def forecast_all_products(df_sales: pd.DataFrame, method: str = "Linear Regression") -> pd.DataFrame:
    """
    Forecast stock requirements for all products.
    Returns a DataFrame with prediction columns.
    """
    products = df_sales["nama_barang"].unique()
    results = []

    for product in products:
        df_p = df_sales[df_sales["nama_barang"] == product].copy()

        # Monthly aggregation
        monthly = (
            df_p.groupby(["tahun", "bulan"])["kuantitas_terjual"]
            .sum().reset_index().sort_values(["tahun", "bulan"])
        )
        monthly_series = monthly["kuantitas_terjual"]

        # Weekly aggregation
        weekly = (
            df_p.groupby(["tahun", "minggu"])["kuantitas_terjual"]
            .sum().reset_index().sort_values(["tahun", "minggu"])
        )
        weekly_series = weekly["kuantitas_terjual"]

        avg_penjualan = float(monthly_series.mean()) if len(monthly_series) > 0 else 0
        avg_mingguan  = float(weekly_series.mean()) if len(weekly_series) > 0 else 0

        # ===== IMPLEMENTASI PENGGUNAAN MODEL =====
        if method == "Moving Average":
            # Prediksi menggunakan rata-rata 4 minggu terakhir, dan 3 bulan terakhir
            pred_minggu = moving_average_forecast(weekly_series, window=4)
            pred_bulan  = moving_average_forecast(monthly_series, window=3)
        elif method == "Polynomial Regression":
            # Prediksi menggunakan tarikan kurva kuadratik (derajat 2)
            pred_minggu = polynomial_regression_forecast(weekly_series, degree=2, periods_ahead=1)
            pred_bulan  = polynomial_regression_forecast(monthly_series, degree=2, periods_ahead=1)
        else:  # Linear Regression (default)
            # Prediksi menggunakan tarikan garis lurus
            pred_minggu = linear_regression_forecast(weekly_series, periods_ahead=1)
            pred_bulan  = linear_regression_forecast(monthly_series, periods_ahead=1)

        # Trend calculation
        if len(monthly_series) >= 3:
            recent  = float(monthly_series.tail(3).mean())
            earlier = float(monthly_series.head(3).mean())
            if earlier > 0:
                tren_pct = (recent - earlier) / earlier * 100
            else:
                tren_pct = 0.0
        else:
            tren_pct = 0.0

        if tren_pct > 5:
            tren_label = "📈 Naik"
        elif tren_pct < -5:
            tren_label = "📉 Turun"
        else:
            tren_label = "➡️ Stabil"

        # Frequency (days with sales)
        frekuensi = df_p["tanggal"].nunique()

        results.append({
            "nama_barang":          product,
            "avg_penjualan_bulan":  round(avg_penjualan, 0),
            "avg_penjualan_minggu": round(avg_mingguan, 0),
            "pred_minggu_depan":    round(pred_minggu, 0),
            "pred_bulan_depan":     round(pred_bulan, 0),
            "tren_pct":             round(tren_pct, 2),
            "tren_label":           tren_label,
            "frekuensi_hari":       frekuensi,
        })

    df_result = pd.DataFrame(results).sort_values("pred_bulan_depan", ascending=False).reset_index(drop=True)
    df_result["rank"] = df_result.index + 1
    return df_result


def plot_forecast_bar(df_forecast: pd.DataFrame, top_n: int = 15) -> go.Figure:
    data = df_forecast.head(top_n).sort_values("pred_bulan_depan")

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=data["nama_barang"],
        x=data["avg_penjualan_bulan"],
        name="Rata-rata Aktual",
        orientation="h",
        marker_color="rgba(124,58,237,0.6)",
        marker_line_color=SECONDARY,
        marker_line_width=1,
    ))

    fig.add_trace(go.Bar(
        y=data["nama_barang"],
        x=data["pred_bulan_depan"],
        name="Prediksi Bulan Depan",
        orientation="h",
        marker_color=PRIMARY,
        marker_line_color="#818CF8",
        marker_line_width=1,
        text=data["pred_bulan_depan"].apply(lambda v: f"{v:,.0f}"),
        textposition="outside",
        textfont=dict(color="#CBD5E1", size=10),
    ))

    fig.update_layout(
        title="🔮 Prediksi Kebutuhan Stok Bulan Depan",
        barmode="group",
        xaxis=dict(title="Kuantitas", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title=""),
        **LAYOUT_DEFAULTS,
    )
    return fig


def plot_forecast_trend(df_sales: pd.DataFrame, product: str, method: str = "Linear Regression") -> go.Figure:
    """Plot historical + forecast trend for a single product."""
    df_p = df_sales[df_sales["nama_barang"] == product].copy()
    monthly = (
        df_p.groupby(["tahun", "bulan"])["kuantitas_terjual"]
        .sum().reset_index().sort_values(["tahun", "bulan"])
    )
    monthly_series = monthly["kuantitas_terjual"]

    # Fit model on full history
    X = np.arange(len(monthly_series)).reshape(-1, 1)
    y = monthly_series.values

    if method == "Moving Average":
        window = min(3, len(monthly_series))
        ma = monthly_series.rolling(window).mean()
        trend_line = ma.fillna(monthly_series.expanding().mean())
        future_vals = [moving_average_forecast(monthly_series, window) for _ in range(3)]
    elif method == "Polynomial Regression":
        degree = min(2, len(monthly_series) - 1)
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        model.fit(X, y)
        trend_line = model.predict(X)
        future_X = np.arange(len(monthly_series), len(monthly_series) + 3).reshape(-1, 1)
        future_vals = [max(0, v) for v in model.predict(future_X)]
    else:
        model = LinearRegression()
        model.fit(X, y)
        trend_line = model.predict(X)
        future_X = np.arange(len(monthly_series), len(monthly_series) + 3).reshape(-1, 1)
        future_vals = [max(0, v) for v in model.predict(future_X)]

    month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"Mei",6:"Jun",
                   7:"Jul",8:"Agu",9:"Sep",10:"Okt",11:"Nov",12:"Des"}
    labels = [f"{month_names[int(r['bulan'])]} {int(r['tahun'])}" for _, r in monthly.iterrows()]
    future_labels = [f"Prediksi +{i+1}" for i in range(3)]

    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=labels, y=monthly_series,
        name="Data Aktual", mode="lines+markers",
        line=dict(color=PRIMARY, width=2),
        marker=dict(size=6, color=PRIMARY),
        fill="tozeroy", fillcolor="rgba(79,70,229,0.1)",
    ))

    # Trend
    fig.add_trace(go.Scatter(
        x=labels, y=trend_line,
        name="Tren", mode="lines",
        line=dict(color=WARNING, width=2, dash="dash"),
    ))

    # Forecast
    all_labels = labels + future_labels
    hist_nones  = [None] * (len(labels) - 1)
    bridge_val  = [monthly_series.iloc[-1]] + future_vals
    bridge_x    = [labels[-1]] + future_labels

    fig.add_trace(go.Scatter(
        x=bridge_x, y=bridge_val,
        name="Prediksi", mode="lines+markers",
        line=dict(color=SUCCESS, width=2, dash="dot"),
        marker=dict(size=8, color=SUCCESS, symbol="diamond",
                    line=dict(color="white", width=2)),
    ))

    fig.add_vrect(
        x0=future_labels[0], x1=future_labels[-1],
        fillcolor="rgba(5,150,105,0.08)", line_width=0,
        annotation_text="Periode Prediksi",
        annotation_position="top left",
        annotation_font=dict(color="#6EE7B7", size=11),
    )

    fig.update_layout(
        title=f"🔮 Prediksi Tren – {product} ({method})",
        xaxis=dict(title="Periode", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Kuantitas", gridcolor="rgba(255,255,255,0.05)"),
        **LAYOUT_DEFAULTS,
    )
    return fig


def plot_forecast_comparison(df_forecast: pd.DataFrame, top_n: int = 10) -> go.Figure:
    data = df_forecast.head(top_n)

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Prediksi Minggu Depan", "Prediksi Bulan Depan"),
                        horizontal_spacing=0.15)

    fig.add_trace(go.Bar(
        y=data["nama_barang"], x=data["pred_minggu_depan"],
        orientation="h", name="Minggu Depan",
        marker_color=INFO if "INFO" in dir() else "#0284C7",
        text=data["pred_minggu_depan"].apply(lambda v: f"{v:,.0f}"),
        textposition="outside", textfont=dict(size=9, color="#CBD5E1"),
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        y=data["nama_barang"], x=data["pred_bulan_depan"],
        orientation="h", name="Bulan Depan",
        marker_color=PRIMARY,
        text=data["pred_bulan_depan"].apply(lambda v: f"{v:,.0f}"),
        textposition="outside", textfont=dict(size=9, color="#CBD5E1"),
    ), row=1, col=2)

    fig.update_layout(
        title=f"📊 Perbandingan Prediksi Kebutuhan Stok",
        showlegend=True,
        **LAYOUT_DEFAULTS,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    return fig
