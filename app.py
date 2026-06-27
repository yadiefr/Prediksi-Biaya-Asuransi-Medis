import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Konfigurasi Halaman (Harus dipanggil paling atas)
st.set_page_config(page_title="AI Medical Insurtech", page_icon="💊", layout="wide", initial_sidebar_state="expanded")

# Injeksi CSS Khusus untuk Tampilan Premium & Kompak (Fit 1 Layar)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(120deg, #f0f4f8 0%, #d9e2ec 100%);
    }

    /* Memangkas padding default Streamlit bagian atas agar hemat ruang */
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 0rem !important;
    }

    /* Styling Header Utama - Lebih Kompak */
    .hero-container {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.4);
        padding: 15px 30px;
        border-radius: 15px;
        box-shadow: 0 4px 20px 0 rgba(31, 38, 135, 0.05);
        text-align: center;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #2563EB, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 5px;
    }
    .hero-subtitle {
        color: #4B5563;
        font-size: 1rem;
        font-weight: 400;
    }

    /* Styling Kotak Prediksi */
    .prediction-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 25px 20px;
        border-radius: 20px;
        text-align: center;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.15);
        color: white;
        border: 1px solid #334155;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: center;
        animation: fadeIn 0.8s ease-in-out;
    }
    .prediction-title {
        font-size: 1rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 5px;
    }
    .prediction-price {
        font-size: 3rem;
        font-weight: 800;
        background: -webkit-linear-gradient(45deg, #10B981, #34D399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    
    /* Tombol Utama */
    div[data-testid="stButton"] > button {
        background: linear-gradient(90deg, #2563EB 0%, #3B82F6 100%);
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 10px;
        width: 100%;
        margin-top: 10px;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.2);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    div[data-testid="stButton"] > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 15px rgba(37, 99, 235, 0.3);
        border: none;
        color: white;
    }
    
    .sidebar-info {
        background-color: rgba(243, 244, 246, 0.5);
        padding: 10px;
        border-radius: 8px;
        font-size: 0.85rem;
        color: #374151;
        margin-bottom: 15px;
        border-left: 3px solid #2563EB;
    }
    
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(10px); }
        100% { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# Muat model dan objek pre-processing
@st.cache_resource
def load_models():
    model_path = os.path.join("models", "best_model.pkl")
    scaler_path = os.path.join("models", "scaler.pkl")
    columns_path = os.path.join("models", "columns.pkl")
    
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        with open(columns_path, 'rb') as f:
            model_columns = pickle.load(f)
        return model, scaler, model_columns
    except Exception as e:
        return None, None, None

model, scaler, model_columns = load_models()

# ================= SIDEBAR =================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2966/2966327.png", width=80)
    st.markdown("### Tentang Aplikasi")
    st.markdown("""
    <div class="sidebar-info">
        <b>InsureTech AI</b> menggunakan Random Forest untuk mengkalkulasi risiko & tagihan asuransi berdasarkan demografi personal secara *real-time*.
    </div>
    """, unsafe_allow_html=True)
    
    colA, colB = st.columns(2)
    colA.metric("Akurasi (R²)", "86.5%")
    colB.metric("Data Latih", "1,338")
    
    st.markdown("**Tips:** Perokok dan BMI > 30 akan menaikkan harga tagihan secara eksponensial.")

# ================= MAIN CONTENT =================

if model is None:
    st.error("Gagal memuat model. Pastikan script training sudah dieksekusi.")
    st.stop()

# Hero Section Kompak
st.markdown("""
<div class="hero-container">
    <div class="hero-title">AI Medical Insurtech</div>
    <div class="hero-subtitle">Ketahui estimasi akurat tagihan medis Anda hanya dalam hitungan detik.</div>
</div>
""", unsafe_allow_html=True)

# Layout: Kiri Form (Tersusun Padat), Kanan Area Hasil/Ilustrasi
col_form, col_result = st.columns([1.5, 1], gap="medium")

with col_form:
    st.markdown("#### Profil Pasien")
    # Membungkus form agar lebih rapat (2 kolom x 3 baris)
    c1, c2 = st.columns(2)
    with c1:
        age = st.number_input("Umur (Tahun)", min_value=18, max_value=100, value=25)
        children = st.number_input("Jumlah Anak", min_value=0, max_value=10, value=0)
        sex = st.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"])
        
    with c2:
        bmi = st.number_input("Indeks Massa Tubuh (BMI)", min_value=10.0, max_value=60.0, value=25.0)
        smoker = st.selectbox("Status Perokok", ["Ya, Saya Merokok", "Tidak Merokok"])
        region = st.selectbox("Wilayah (AS)", ["Southwest", "Southeast", "Northwest", "Northeast"])

    st.markdown("<br>", unsafe_allow_html=True)
    # Tombol ditaruh di bawah form agar memanjang penuh di kolom kiri
    predict_clicked = st.button("HITUNG ESTIMASI BIAYA")

    if predict_clicked:
        with st.spinner("Menganalisis..."):
            # Preprocessing Data
            sex_male = 1 if sex == "Laki-laki" else 0
            smoker_yes = 1 if smoker == "Ya, Saya Merokok" else 0
            
            region_northwest = 1 if region == "Northwest" else 0
            region_southeast = 1 if region == "Southeast" else 0
            region_southwest = 1 if region == "Southwest" else 0
            
            input_dict = {
                'age': age,
                'bmi': bmi,
                'children': children,
                'sex_male': sex_male,
                'smoker_yes': smoker_yes,
                'region_northwest': region_northwest,
                'region_southeast': region_southeast,
                'region_southwest': region_southwest
            }
            
            input_df = pd.DataFrame([input_dict])
            
            # Penyesuaian Kolom
            for col in model_columns:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[model_columns]
            
            # Scaler
            input_scaled = scaler.transform(input_df)
            
            # Prediksi
            prediction = model.predict(input_scaled)[0]
            
            # Tampilkan Hasil tepat di bawah tombol
            st.markdown(f"""
            <div class="prediction-card" style="margin-top: 15px;">
                <div class="prediction-title">ESTIMASI TAGIHAN ANDA</div>
                <div class="prediction-price">${prediction:,.2f}</div>
                <p style="margin-top:10px; color:#94a3b8; font-size:0.85rem; font-weight:300;">
                   Berbasis AI Random Forest. Tagihan sesungguhnya bisa berbeda bergantung pada rumah sakit.
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            st.balloons()

# Kolom Kanan: Selalu tampilkan Ilustrasi
with col_result:
    st.markdown("<div style='margin-top:20px;text-align:center;'>", unsafe_allow_html=True)
    st.image("https://img.freepik.com/free-vector/health-insurance-concept-illustration_114360-4494.jpg?w=800", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)
