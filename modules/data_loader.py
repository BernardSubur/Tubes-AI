import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
from datetime import datetime, timedelta
import random
import os

def create_empty_dataframes():
    """Create empty DataFrames dengan struktur yang benar."""
    df_sales = pd.DataFrame({
        "tanggal": pd.Series(dtype='datetime64[ns]'),
        "nama_barang": pd.Series(dtype='object'),
        "kuantitas_terjual": pd.Series(dtype='float64'),
        "nilai_penjualan": pd.Series(dtype='float64'),
        "minggu": pd.Series(dtype='int64'),
        "bulan": pd.Series(dtype='int64'),
        "tahun": pd.Series(dtype='int64'),
        "nama_bulan": pd.Series(dtype='object'),
        "hari": pd.Series(dtype='object'),
    })
    
    df_stock = pd.DataFrame({
        "tanggal": pd.Series(dtype='datetime64[ns]'),
        "nama_barang": pd.Series(dtype='object'),
        "jumlah_stok": pd.Series(dtype='float64'),
    })
    
    return df_sales, df_stock

def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Safely add date features (minggu, bulan, tahun, nama_bulan, hari) to DataFrame.
    
    Drops rows with NaT tanggal so that minggu/bulan/tahun are always
    plain int64 — never nullable pd.NA — preventing downstream
    'cannot convert NA to integer' errors.
    """
    if df.empty or len(df) == 0:
        return df
    
    try:
        # Ensure tanggal is datetime
        if not pd.api.types.is_datetime64_any_dtype(df["tanggal"]):
            df["tanggal"] = pd.to_datetime(df["tanggal"], errors='coerce')
        
        # Drop rows with NaT dates — guarantees no NA in derived int columns
        df = df.dropna(subset=["tanggal"]).copy()
        
        if df.empty:
            return df
        
        # Add date features as regular int64 (safe after dropna)
        df["minggu"] = df["tanggal"].dt.isocalendar().week.astype(int)
        df["bulan"]  = df["tanggal"].dt.month.astype(int)
        df["tahun"]  = df["tanggal"].dt.year.astype(int)
        
        # Month names mapping
        bulan_map = {1:"Januari", 2:"Februari", 3:"Maret", 4:"April", 5:"Mei", 6:"Juni",
                     7:"Juli", 8:"Agustus", 9:"September", 10:"Oktober", 11:"November", 12:"Desember"}
        df["nama_bulan"] = df["bulan"].map(bulan_map)
        
        # Day names mapping
        hari_map = {0:"Senin", 1:"Selasa", 2:"Rabu", 3:"Kamis", 4:"Jumat", 5:"Sabtu", 6:"Minggu"}
        df["hari"] = df["tanggal"].dt.dayofweek.map(hari_map)
        
        return df
    except Exception as e:
        print(f"Error adding date features: {e}")
        return df

def generate_sample_data():
    """Generate realistic retail sample data for demonstration."""
    random.seed(42)
    np.random.seed(42)

    products = [
        "Beras 5kg", "Minyak Goreng 2L", "Gula Pasir 1kg", "Tepung Terigu",
        "Mie Instan Goreng", "Mie Instan Kuah", "Susu UHT", "Kopi Sachet",
        "Teh Celup", "Air Mineral 600ml", "Sabun Mandi", "Sampo",
        "Pasta Gigi", "Deterjen Bubuk", "Softener Pakaian", "Odol Anak",
        "Biskuit Cokelat", "Biskuit Keju", "Permen Mint", "Cokelat Bar",
        "Keripik Singkong", "Kerupuk Udang", "Sarden Kaleng", "Kornet Sapi",
        "Kecap Manis", "Saos Tomat", "Sambal Botol", "Bumbu Instan",
        "Minuman Soda", "Minuman Isotonik"
    ]

    base_prices = {
        "Beras 5kg": 65000, "Minyak Goreng 2L": 35000, "Gula Pasir 1kg": 15000,
        "Tepung Terigu": 12000, "Mie Instan Goreng": 3500, "Mie Instan Kuah": 3500,
        "Susu UHT": 18000, "Kopi Sachet": 2500, "Teh Celup": 8000,
        "Air Mineral 600ml": 4000, "Sabun Mandi": 5000, "Sampo": 25000,
        "Pasta Gigi": 12000, "Deterjen Bubuk": 22000, "Softener Pakaian": 18000,
        "Odol Anak": 15000, "Biskuit Cokelat": 12000, "Biskuit Keju": 12000,
        "Permen Mint": 2000, "Cokelat Bar": 8000, "Keripik Singkong": 5000,
        "Kerupuk Udang": 8000, "Sarden Kaleng": 12000, "Kornet Sapi": 28000,
        "Kecap Manis": 10000, "Saos Tomat": 8000, "Sambal Botol": 12000,
        "Bumbu Instan": 4000, "Minuman Soda": 6000, "Minuman Isotonik": 7000
    }

    base_demand = {
        "Beras 5kg": 25, "Minyak Goreng 2L": 30, "Gula Pasir 1kg": 40,
        "Tepung Terigu": 15, "Mie Instan Goreng": 80, "Mie Instan Kuah": 75,
        "Susu UHT": 25, "Kopi Sachet": 60, "Teh Celup": 35,
        "Air Mineral 600ml": 90, "Sabun Mandi": 20, "Sampo": 10,
        "Pasta Gigi": 12, "Deterjen Bubuk": 18, "Softener Pakaian": 12,
        "Odol Anak": 8, "Biskuit Cokelat": 45, "Biskuit Keju": 40,
        "Permen Mint": 50, "Cokelat Bar": 30, "Keripik Singkong": 55,
        "Kerupuk Udang": 35, "Sarden Kaleng": 20, "Kornet Sapi": 15,
        "Kecap Manis": 25, "Saos Tomat": 20, "Sambal Botol": 22,
        "Bumbu Instan": 48, "Minuman Soda": 38, "Minuman Isotonik": 42
    }

    trend_factors = {
        "Beras 5kg": 1.05, "Minyak Goreng 2L": 1.03, "Gula Pasir 1kg": 1.02,
        "Tepung Terigu": 0.98, "Mie Instan Goreng": 1.08, "Mie Instan Kuah": 1.06,
        "Susu UHT": 1.04, "Kopi Sachet": 1.07, "Teh Celup": 1.01,
        "Air Mineral 600ml": 1.10, "Sabun Mandi": 0.99, "Sampo": 1.02,
        "Pasta Gigi": 1.01, "Deterjen Bubuk": 0.97, "Softener Pakaian": 1.03,
        "Odol Anak": 1.05, "Biskuit Cokelat": 1.09, "Biskuit Keju": 1.07,
        "Permen Mint": 0.95, "Cokelat Bar": 1.06, "Keripik Singkong": 1.04,
        "Kerupuk Udang": 1.02, "Sarden Kaleng": 0.96, "Kornet Sapi": 0.98,
        "Kecap Manis": 1.01, "Saos Tomat": 1.00, "Sambal Botol": 1.03,
        "Bumbu Instan": 1.05, "Minuman Soda": 1.08, "Minuman Isotonik": 1.12
    }

    start_date = datetime(2025, 1, 1)
    end_date = datetime(2025, 12, 31)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')

    sales_records = []
    for date in date_range:
        month_num = date.month
        day_of_week = date.dayofweek
        # Weekend boost
        weekend_boost = 1.3 if day_of_week >= 5 else 1.0
        # End-of-month boost
        eom_boost = 1.2 if date.day >= 25 else 1.0
        # Ramadan boost (April in 2025)
        ramadan_boost = 1.4 if month_num in [3, 4] else 1.0

        num_products_per_day = random.randint(15, 25)
        selected_products = random.sample(products, num_products_per_day)

        for product in selected_products:
            month_factor = (trend_factors[product] ** month_num)
            base_qty = base_demand[product] * month_factor * weekend_boost * eom_boost * ramadan_boost
            noise = np.random.normal(1.0, 0.15)
            qty = max(1, int(base_qty * noise))
            price = base_prices[product] * np.random.uniform(0.95, 1.05)
            nilai = round(qty * price, 0)

            sales_records.append({
                "tanggal": date.strftime("%Y-%m-%d"),
                "nama_barang": product,
                "kuantitas_terjual": qty,
                "nilai_penjualan": nilai
            })

    df_sales = pd.DataFrame(sales_records)

    # Generate stock data
    stock_records = []
    for product in products:
        for month in range(1, 13):
            date = datetime(2025, month, 1)
            avg_monthly = base_demand[product] * 30
            current_stock = int(avg_monthly * random.uniform(0.5, 2.0))
            stock_records.append({
                "tanggal": date.strftime("%Y-%m-%d"),
                "nama_barang": product,
                "jumlah_stok": current_stock
            })

    # Latest stock (current)
    latest_date = "2025-12-31"
    for product in products:
        monthly_avg = base_demand[product] * 30
        trend = trend_factors[product]
        # Some products have low stock, some normal, some excess
        stock_ratio = random.choice([0.3, 0.5, 0.8, 1.2, 1.5, 2.0])
        current_stock = int(monthly_avg * trend * stock_ratio)
        stock_records.append({
            "tanggal": latest_date,
            "nama_barang": product,
            "jumlah_stok": current_stock
        })

    df_stock = pd.DataFrame(stock_records)

    return df_sales, df_stock


def load_raw_file(file_obj) -> pd.DataFrame:
    """Read CSV or Excel files robustly."""
    try:
        filename = getattr(file_obj, "name", "").lower()
        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            return pd.read_excel(file_obj)
        elif filename.endswith(".csv"):
            return pd.read_csv(file_obj, sep=None, engine='python')
        else:
            # Fallback
            try:
                return pd.read_csv(file_obj, sep=None, engine='python')
            except Exception:
                return pd.read_excel(file_obj)
    except Exception as e:
        print(f"Error loading raw file: {e}")
        return pd.DataFrame()

def auto_map_columns(df: pd.DataFrame, expected_type="sales") -> dict:
    """Auto map common retail column names to required internal names."""
    if df.empty:
        return {"mapped": df, "missing": []}
    
    # Normalize headers
    df.columns = df.columns.astype(str).str.replace('^\ufeff', '', regex=True).str.lower().str.strip()
    
    col_mapping = {
        'date': 'tanggal', 'waktu': 'tanggal', 'waktu_transaksi': 'tanggal', 
        'transactiondate': 'tanggal', 'tanggal transaksi': 'tanggal', 'invoice date': 'tanggal',
        'invoicedate': 'tanggal',
        'product': 'nama_barang', 'barang': 'nama_barang', 'item': 'nama_barang',
        'nama_produk': 'nama_barang', 'produk': 'nama_barang', 'itemname': 'nama_barang',
        'productname': 'nama_barang', 'description': 'nama_barang',
        'qty': 'kuantitas_terjual', 'quantity': 'kuantitas_terjual', 'jumlah': 'kuantitas_terjual',
        'terjual': 'kuantitas_terjual', 'qty sold': 'kuantitas_terjual', 'units sold': 'kuantitas_terjual',
        'sales': 'nilai_penjualan', 'nilai': 'nilai_penjualan', 'omzet': 'nilai_penjualan',
        'total': 'nilai_penjualan', 'revenue': 'nilai_penjualan', 'total sales': 'nilai_penjualan',
        'stock': 'jumlah_stok', 'stok': 'jumlah_stok', 'inventory': 'jumlah_stok',
        'current stock': 'jumlah_stok', 'available stock': 'jumlah_stok',
        'price': 'harga', 'harga': 'harga', 'unit price': 'harga', 'unitprice': 'harga'
    }
    
    df.rename(columns=col_mapping, inplace=True)
    
    if expected_type == "sales":
        required = ['tanggal', 'nama_barang', 'kuantitas_terjual']
    else:
        required = ['tanggal', 'nama_barang', 'jumlah_stok']
        
    missing = [c for c in required if c not in df.columns]
    
    if expected_type == "sales" and 'nilai_penjualan' not in df.columns and 'harga' not in df.columns:
        missing.append('nilai_penjualan')
        
    return {"mapped": df, "missing": missing}

def calculate_missing_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate nilai_penjualan from harga and kuantitas if missing."""
    if df.empty: return df
    if 'nilai_penjualan' not in df.columns and 'harga' in df.columns and 'kuantitas_terjual' in df.columns:
        df['kuantitas_terjual'] = pd.to_numeric(df['kuantitas_terjual'], errors='coerce').fillna(0)
        df['harga'] = pd.to_numeric(df['harga'], errors='coerce').fillna(0)
        df['nilai_penjualan'] = df['kuantitas_terjual'] * df['harga']
    return df

def process_cleaned_data(df_sales: pd.DataFrame, df_stock: pd.DataFrame):
    """Clean and cast types for internal DataFrames."""
    if df_sales is None or df_stock is None:
        return create_empty_dataframes()
        
    try:
        if not df_sales.empty:
            df_sales['tanggal'] = pd.to_datetime(df_sales['tanggal'], errors='coerce')
            df_sales['kuantitas_terjual'] = pd.to_numeric(df_sales['kuantitas_terjual'], errors='coerce').fillna(0)
            df_sales['nilai_penjualan'] = pd.to_numeric(df_sales['nilai_penjualan'], errors='coerce').fillna(0)
            df_sales = add_date_features(df_sales)
            
        if not df_stock.empty:
            df_stock['tanggal'] = pd.to_datetime(df_stock['tanggal'], errors='coerce')
            df_stock['jumlah_stok'] = pd.to_numeric(df_stock['jumlah_stok'], errors='coerce').fillna(0)
            
        # Guarantee structure if still empty after dropna
        if df_sales.empty or df_stock.empty:
            empty_s, empty_t = create_empty_dataframes()
            if df_sales.empty: df_sales = empty_s
            if df_stock.empty: df_stock = empty_t
            
        return df_sales, df_stock
    except Exception:
        return create_empty_dataframes()

def generate_synthetic_stock(df_sales: pd.DataFrame) -> pd.DataFrame:
    """Generate synthetic stock based on 1.5x average monthly sales + noise."""
    empty_stock = create_empty_dataframes()[1]
    if df_sales.empty:
        return empty_stock
        
    temp_df = df_sales.copy()
    if 'bulan' not in temp_df.columns or 'tahun' not in temp_df.columns:
        temp_df = add_date_features(temp_df)
        
    if temp_df.empty:
        return empty_stock
        
    monthly_sales = temp_df.groupby(['nama_barang', 'tahun', 'bulan'])['kuantitas_terjual'].sum().reset_index()
    avg_monthly = monthly_sales.groupby('nama_barang')['kuantitas_terjual'].mean().reset_index()
    
    latest_date = temp_df['tanggal'].max()
    if pd.isna(latest_date):
        latest_date = pd.Timestamp.now()
        
    stock_records = []
    for _, row in avg_monthly.iterrows():
        product = row['nama_barang']
        avg = row['kuantitas_terjual']
        noise = random.uniform(0.8, 1.2)
        stock_qty = max(0, int(avg * 1.5 * noise))
        
        stock_records.append({
            'tanggal': latest_date,
            'nama_barang': product,
            'jumlah_stok': stock_qty
        })
        
    if not stock_records:
        return empty_stock
        
    return pd.DataFrame(stock_records)

def load_data(sales_path=None, stock_path=None, use_sample_on_error=True):
    """Legacy helper for backward compatibility using the new advanced pipeline."""
    if sales_path and stock_path and os.path.exists(sales_path) and os.path.exists(stock_path):
        df_sales = load_raw_file(sales_path)
        df_stock = load_raw_file(stock_path)
        
        res_sales = auto_map_columns(df_sales, "sales")
        res_stock = auto_map_columns(df_stock, "stock")
        
        if not res_sales["missing"] and not res_stock["missing"]:
            df_s = calculate_missing_revenue(res_sales["mapped"])
            return process_cleaned_data(df_s, res_stock["mapped"])
            
    if use_sample_on_error:
        df_sales, df_stock = generate_sample_data()
        return process_cleaned_data(df_sales, df_stock)
    return create_empty_dataframes()

def save_sample_data(output_dir="data"):
    """Save sample data to CSV files."""
    os.makedirs(output_dir, exist_ok=True)
    df_sales, df_stock = generate_sample_data()
    df_sales.to_csv(f"{output_dir}/data_penjualan.csv", index=False)
    df_stock.to_csv(f"{output_dir}/data_stok.csv", index=False)
    return f"{output_dir}/data_penjualan.csv", f"{output_dir}/data_stok.csv"
