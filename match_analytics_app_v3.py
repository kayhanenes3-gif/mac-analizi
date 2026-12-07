import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt

# ==============================================================================
# SAYFA YAPILANDIRMASI VE TEMA
# ==============================================================================
st.set_page_config(
    page_title="Match Analytics Studio | GS 2-1 Hatayspor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 1. VERİ YÜKLEME VE ÖZNİTELİK MÜHENDİSLİĞİ (CACHE)
# ==============================================================================
@st.cache_data
def load_match_data():
    raw_data = [
        # GALATASARAY
        ["Muslera", "GS", "Kaleci", 100, 5143, 3855, 1004, 229, 55, 0, 6.93, 4.68, 25, 901, 1727],
        ["Köhn", "GS", "Defans", 90, 8533, 3581, 2711, 1111, 701, 429, 8.96, 9.67, 26, 1736, 3660],
        ["Bardakcı", "GS", "Defans", 100, 9861, 4699, 3135, 1279, 591, 159, 8.90, 9.75, 59, 2044, 3723],
        ["Sánchez", "GS", "Defans", 100, 9712, 4019, 3623, 1255, 578, 236, 8.76, 10.06, 80, 2122, 3700],
        ["Dubois", "GS", "Defans", 73, 7712, 2901, 2802, 1334, 624, 52, 7.88, 10.88, 27, 1542, 3157],
        ["Demirbay", "GS", "Orta Saha", 60, 6824, 2405, 2452, 1146, 667, 153, 8.87, 11.40, 12, 1348, 2942],
        ["Torreira", "GS", "Orta Saha", 100, 10402, 3967, 4046, 1544, 828, 16, 8.02, 10.16, 43, 2180, 4289],
        ["B.A. Yılmaz", "GS", "Hücum", 100, 9161, 4064, 2846, 1203, 650, 397, 8.92, 9.32, 29, 1538, 3962],
        ["Mertens", "GS", "Hücum", 73, 7899, 2656, 2937, 1455, 752, 99, 8.64, 11.56, 28, 1593, 3223],
        ["Ziyech", "GS", "Hücum", 90, 8268, 3756, 2575, 1317, 536, 85, 8.67, 9.20, 25, 1432, 3528],
        ["Icardi", "GS", "Hücum", 100, 8217, 4531, 2148, 958, 518, 63, 8.31, 7.92, -6, 1403, 3452],
        ["Sara", "GS", "Orta Saha", 39, 4573, 1330, 1682, 999, 513, 49, 8.92, 11.86, 14, 920, 1931],
        ["Aktürkoğlu", "GS", "Hücum", 27, 3160, 1050, 1159, 600, 295, 56, 8.55, 11.84, 24, 568, 1246],
        ["Batshuayi", "GS", "Hücum", 27, 2685, 1016, 818, 453, 270, 128, 8.10, 9.95, -3, 534, 1087],
        ["Kutlu", "GS", "Orta Saha", 10, 1201, 410, 355, 195, 154, 87, 8.86, 12.78, 16, 271, 257],
        ["Akgün", "GS", "Hücum", 10, 1061, 421, 351, 140, 119, 29, 7.72, 11.64, 2, 229, 184],

        # HATAYSPOR
        ["Kardeşler", "Hatay", "Kaleci", 100, 4332, 3631, 589, 101, 11, 0, 5.89, 3.91, 109, 1351, 757],
        ["Sertel", "Hatay", "Defans", 100, 9262, 4277, 3198, 1073, 482, 233, 8.87, 9.08, 42, 3989, 1622],
        ["B. Yılmaz (H)", "Hatay", "Defans", 100, 9427, 4175, 3525, 1188, 463, 77, 8.64, 9.45, 35, 4103, 1601],
        ["Kilama", "Hatay", "Defans", 100, 8535, 4426, 2618, 1012, 377, 102, 8.76, 8.40, 29, 3671, 1441],
        ["Çörekçi", "Hatay", "Defans", 100, 9734, 4310, 2989, 1472, 721, 242, 8.73, 9.56, 40, 4183, 1662],
        ["Matondo", "Hatay", "Orta Saha", 100, 10126, 3774, 3936, 1618, 736, 62, 8.41, 9.97, 32, 4544, 1901],
        ["Fernandes", "Hatay", "Hücum", 90, 9015, 3817, 3262, 988, 609, 339, 8.87, 10.18, -6, 3879, 1724],
        ["Rui Pedro", "Hatay", "Orta Saha", 86, 10658, 2949, 4472, 2095, 979, 163, 8.58, 12.98, -16, 5017, 2025],
        ["Diack", "Hatay", "Orta Saha", 100, 11253, 3582, 4078, 2466, 1021, 106, 8.90, 11.19, 6, 5275, 2102],
        ["Bamgboye", "Hatay", "Hücum", 69, 7303, 2512, 2665, 1035, 748, 343, 8.94, 11.22, -9, 3076, 1459],
        ["Strandberg", "Hatay", "Hücum", 100, 9844, 4432, 3466, 1236, 608, 102, 8.73, 10.02, -1, 4024, 1846],
        ["Rivas", "Hatay", "Hücum", 31, 3755, 1328, 1086, 644, 490, 208, 8.93, 13.20, 2, 1487, 768],
        ["Hodzic", "Hatay", "Hücum", 13, 1562, 404, 499, 409, 194, 56, 8.81, 12.21, -1, 408, 293],
        ["Okoronkwo", "Hatay", "Hücum", 10, 1092, 442, 314, 163, 99, 74, 8.84, 11.72, -4, 219, 251]
    ]

    cols = [
        "Oyuncu", "Takim", "Gercek_Mevkii", "Sure", "Toplam_Mesafe", "Yurume", 
        "Hafif_Kosu", "Kosu", "Yuksek_Hiz", "Sprint", "Azami_Hiz", "Metabolik_Guc", 
        "Oyundan_Dusuren_Pas", "Defans_Mesafe", "Hucum_Mesafe"
    ]
    df = pd.DataFrame(raw_data, columns=cols)

    df["Mesafe_90dk"] = (df["Toplam_Mesafe"] / df["Sure"]) * 90
    df["Yuksek_Siddet_90dk"] = ((df["Yuksek_Hiz"] + df["Sprint"]) / df["Sure"]) * 90
    df["Yurume_Orani"] = (df["Yurume"] / df["Toplam_Mesafe"]) * 100
    df["Defans_Hucum_Orani"] = df["Defans_Mesafe"] / (df["Hucum_Mesafe"] + 1)
    df["Pas_90dk"] = (df["Oyundan_Dusuren_Pas"] / df["Sure"]) * 90

    periods = ["0-5", "5-10", "10-15", "15-20", "20-25", "25-30", "30-35", "35-40", "40-45", "45+",
               "45-50", "50-55", "55-60", "60-65", "65-70", "70-75", "75-80", "80-85", "85-90", "90+"]
    gs_ts = [510, 495, 540, 480, 520, 470, 515, 490, 460, 380,
             550, 530, 560, 510, 545, 580, 520, 610, 280, 733]
    hatay_ts = [490, 520, 480, 510, 465, 490, 475, 450, 440, 350,
                530, 510, 495, 540, 520, 490, 510, 480, 430, 495]
    df_ts = pd.DataFrame({"Periyot": periods, "Galatasaray": gs_ts, "Hatayspor": hatay_ts})

    gs_11 = ["Muslera", "Köhn", "Bardakcı", "Sánchez", "Dubois", "Demirbay", "Torreira", "B.A. Yılmaz", "Mertens", "Ziyech", "Icardi"]
    gs_cart = np.array([
        [0,  27, 23, 24, 28, 34, 33, 42, 42, 45, 53],
        [27, 0,  13, 21, 30, 17, 19, 26, 25, 33, 32],
        [23, 13, 0,  10, 21, 14, 14, 25, 24, 29, 33],
        [24, 21, 10, 0,  13, 15, 13, 25, 23, 24, 34],
        [28, 30, 21, 13, 0,  22, 18, 33, 26, 23, 37],
        [34, 17, 14, 15, 22, 0,  12, 20, 15, 20, 23],
        [33, 19, 14, 13, 18, 12, 0,  22, 14, 21, 25],
        [42, 26, 25, 25, 33, 20, 22, 0,  19, 29, 25],
        [42, 25, 24, 23, 26, 15, 14, 19, 0,  18, 19],
        [45, 33, 29, 24, 23, 20, 21, 29, 18, 0,  23],
        [53, 32, 33, 34, 37, 23, 25, 25, 19, 23, 0 ]
    ])

    hatay_11 = ["Kardeşler", "Sertel", "B. Yılmaz", "Kilama", "Çörekçi", "Matondo", "Fernandes", "Rui Pedro", "Diack", "Bamgboye", "Strandberg"]
    hatay_cart = np.array([
        [0,  29, 23, 21, 27, 29, 43, 40, 35, 40, 46],
        [29, 0,  12, 20, 29, 17, 20, 19, 24, 35, 28],
        [23, 12, 0,  9,  19, 10, 23, 18, 17, 27, 26],
        [21, 20, 9,  0,  11, 11, 28, 21, 15, 21, 26],
        [27, 29, 19, 11, 0,  16, 32, 25, 15, 15, 27],
        [29, 17, 10, 11, 16, 0,  22, 14, 12, 21, 20],
        [43, 20, 23, 28, 32, 22, 0,  17, 25, 35, 21],
        [40, 19, 18, 21, 25, 14, 17, 0,  15, 24, 14],
        [35, 24, 17, 15, 15, 12, 25, 15, 0,  15, 16],
        [40, 35, 27, 21, 15, 21, 35, 24, 15, 0,  22],
        [46, 28, 26, 26, 27, 20, 21, 14, 16, 22, 0 ]
    ])

    cross_matrix = np.array([
        [74, 53, 53, 53, 53, 48, 42, 38, 42, 42, 31],
        [45, 42, 34, 28, 20, 28, 36, 29, 20, 10, 26],
        [50, 36, 31, 30, 28, 26, 29, 20, 18, 19, 12],
        [50, 28, 29, 31, 35, 25, 20, 16, 23, 30, 12],
        [46, 19, 25, 32, 38, 24, 10, 18, 29, 38, 23],
        [36, 24, 18, 16, 18, 13, 25, 15, 10, 16, 16],
        [41, 24, 21, 21, 23, 16, 20, 12, 12, 21, 10],
        [35, 27, 23, 22, 20, 23, 32, 26, 22, 20, 29],
        [33, 18, 14, 17, 20, 10, 22, 16, 17, 24, 23],
        [37, 15, 21, 26, 31, 22, 23, 22, 27, 34, 29],
        [24, 20, 10, 7,  13, 12, 27, 21, 16, 21, 25]
    ])

    return df, df_ts, gs_11, gs_cart, hatay_11, hatay_cart, cross_matrix

df, df_ts, gs_11, gs_cart, hatay_11, hatay_cart, cross_matrix = load_match_data()

features = [
    "Mesafe_90dk", "Yuksek_Siddet_90dk", "Yurume_Orani", 
    "Azami_Hiz", "Metabolik_Guc", "Pas_90dk", "Defans_Hucum_Orani"
]
scaler = StandardScaler()

# ==============================================================================
# KENAR ÇUBUĞU (SIDEBAR) KONTROLLERİ
# ==============================================================================
st.sidebar.title("⚽ Maç Analiz Stüdyosu")
st.sidebar.markdown("**Galatasaray 2 - 1 Hatayspor**\n*(09.08.2024 • Trendyol Süper Lig)*")
st.sidebar.divider()

takim_secimi = st.sidebar.radio(
    "Analiz Kapsamı Seçin:",
    ["Ortak (Karşılaştırmalı)", "Galatasaray", "Hatayspor"]
)

k_clusters = st.sidebar.slider("K-Means Küme Sayısı (K):", min_value=2, max_value=6, value=4, step=1)
min_sure = st.sidebar.slider("Minimum Oynama Süresi (dk):", min_value=10, max_value=100, value=10, step=5)
contamination_val = st.sidebar.slider("Isolation Forest Anomali Eşiği:", min_value=0.10, max_value=0.35, value=0.22, step=0.02)

st.sidebar.divider()
st.sidebar.info("💡 **Tam Kapsamlı ML Paketi:** K-Means, PCA, Random Forest, Isolation Forest, MDS, GMM ve Hiyerarşik Kümeleme modelleri seçili kapsama (Ortak / GS / Hatay) göre dinamik çalışır.")

df_filtered = df[df["Sure"] >= min_sure].copy().reset_index(drop=True)
if takim_secimi == "Galatasaray":
    df_filtered = df_filtered[df_filtered["Takim"] == "GS"].reset_index(drop=True)
elif takim_secimi == "Hatayspor":
    df_filtered = df_filtered[df_filtered["Takim"] == "Hatay"].reset_index(drop=True)

X_filt_scaled = scaler.fit_transform(df_filtered[features])

# ==============================================================================
# ANA BAŞLIK VE ÖZET KPI KARTLARI
# ==============================================================================
st.markdown('<div class="main-header">⚽ Taktiksel & Fiziksel Maç Analitiği Stüdyosu</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-header">Aktif Görünüm: <b>{takim_secimi}</b> | Filtrelenen Oyuncu Sayısı: <b>{len(df_filtered)}</b></div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Ort. Mesafe (90 dk)", f"{df_filtered['Mesafe_90dk'].mean():,.0f} m", "Hacim Göstergesi")
with col2:
    st.metric("Yüksek Hız + Sprint (90 dk)", f"{df_filtered['Yuksek_Siddet_90dk'].mean():,.0f} m", "Patlayıcılık")
with col3:
    st.metric("Ort. Metabolik Güç", f"{df_filtered['Metabolik_Guc'].mean():.2f} W/kg", "Enerji Yoğunluğu")
with col4:
    alt_etiket = "Hücum Ağırlıklı (< 1.0)" if df_filtered['Defans_Hucum_Orani'].mean() < 1 else "Savunma Ağırlıklı (> 1.0)"
    st.metric("Savunma / Hücum Koşu Oranı", f"{df_filtered['Defans_Hucum_Orani'].mean():.2f}x", alt_etiket)

st.divider()

# ==============================================================================
# SEKMELER (TABS - TÜM MODELLER)
# ==============================================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🎯 K-Means & PCA Kümeleme",
    "🌲 Random Forest & Rol Sapmaları",
    "🚨 Isolation Forest (Anomali)",
    "🗺️ Kartezyen & MDS Saha",
    "🧬 Hiyerarşik Kümeleme & GMM",
    "⏱️ Zaman Serisi & Kırılma Anları",
    "⚖️ Takımlar Arası Karşılaştırma"
])

# ------------------------------------------------------------------------------
# TAB 1: K-MEANS & PCA KÜMELEME
# ------------------------------------------------------------------------------
with tab1:
    st.subheader(f"K-Means Fiziksel Profil Kümelemesi & PCA Uzayı ({takim_secimi})")
    
    n_samples = len(df_filtered)
    effective_k = min(k_clusters, max(2, n_samples - 1))
    
    if n_samples >= 3:
        km = KMeans(n_clusters=effective_k, n_init=20, random_state=42)
        df_filtered["KMeans_Kume"] = [f"Küme {c+1}" for c in km.fit_predict(X_filt_scaled)]
        sil_score = silhouette_score(X_filt_scaled, df_filtered["KMeans_Kume"])
        
        pca = PCA(n_components=2, random_state=42)
        pca_coords = pca.fit_transform(X_filt_scaled)
        df_filtered["PCA1"] = pca_coords[:, 0]
        df_filtered["PCA2"] = pca_coords[:, 1]
        var_exp = pca.explained_variance_ratio_ * 100
        
        c_km1, c_km2 = st.columns([1.4, 1])
        with c_km1:
            fig_pca = px.scatter(
                df_filtered, x="PCA1", y="PCA2", color="KMeans_Kume", symbol="Takim" if takim_secimi == "Ortak (Karşılaştırmalı)" else "Gercek_Mevkii",
                text="Oyuncu",
                hover_data=["Takim", "Gercek_Mevkii", "Mesafe_90dk", "Yuksek_Siddet_90dk", "Yurume_Orani", "Pas_90dk"],
                title=f"PCA + K-Means (K={effective_k}) | Açıklanan Varyans: %{var_exp.sum():.1f} | Silhouette: {sil_score:.2f}"
            )
            fig_pca.update_traces(textposition="top center", marker=dict(size=13, line=dict(width=1.5, color="white")))
            fig_pca.update_layout(
                xaxis_title=f"PC1 — Fiziksel İş Yükü & Tempo (%{var_exp[0]:.1f})",
                yaxis_title=f"PC2 — Taktiksel Denge & Pas Kırma (%{var_exp[1]:.1f})"
            )
            st.plotly_chart(fig_pca, use_container_width=True)
            
        with c_km2:
            st.markdown("#### 📉 Dirsek (Elbow) & Silhouette Optimizasyonu")
            max_k_test = min(7, n_samples)
            ks = list(range(2, max_k_test))
            inertias, sils = [], []
            for k_i in ks:
                km_i = KMeans(n_clusters=k_i, n_init=15, random_state=42).fit(X_filt_scaled)
                inertias.append(km_i.inertia_)
                sils.append(silhouette_score(X_filt_scaled, km_i.labels_))
            
            fig_elbow = go.Figure()
            fig_elbow.add_trace(go.Scatter(x=ks, y=sils, mode="lines+markers", name="Silhouette Skoru", line=dict(color="#10B981", width=3)))
            fig_elbow.update_layout(title="Küme Sayısına Göre Silhouette Skoru", xaxis_title="K (Küme Sayısı)", yaxis_title="Silhouette Skoru", height=260)
            st.plotly_chart(fig_elbow, use_container_width=True)
            
            st.markdown("#### 📊 Küme Ortalamaları Özeti")
            cluster_summary = df_filtered.groupby("KMeans_Kume")[["Mesafe_90dk", "Yuksek_Siddet_90dk", "Yurume_Orani", "Defans_Hucum_Orani"]].mean().round(1)
            st.dataframe(cluster_summary, use_container_width=True)
            
        st.markdown("#### 📋 Oyuncu Küme Atamaları")
        st.dataframe(
            df_filtered[["Oyuncu", "Takim", "Gercek_Mevkii", "KMeans_Kume", "Mesafe_90dk", "Yuksek_Siddet_90dk", "Yurume_Orani", "Defans_Hucum_Orani"]].sort_values("KMeans_Kume"),
            use_container_width=True, hide_index=True
        )
    else:
        st.warning("K-Means kümeleme için en az 3 oyuncu gereklidir. Lütfen minimum oynama süresini düşürün.")

# ------------------------------------------------------------------------------
# TAB 2: RANDOM FOREST & ROL PARADOKSLARI
# ------------------------------------------------------------------------------
with tab2:
    st.subheader(f"Random Forest Sınıflandırması ve Mevkii Sapmaları ({takim_secimi})")
    col_a, col_b = st.columns([1.2, 1])

    with col_a:
        rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=42)
        target = "Takim" if takim_secimi == "Ortak (Karşılaştırmalı)" else "Gercek_Mevkii"
        
        if len(df_filtered[target].unique()) > 1:
            rf.fit(df_filtered[features], df_filtered[target])
            imp_df = pd.DataFrame({
                "Özellik": features,
                "Önem Skoru": rf.feature_importances_
            }).sort_values(by="Önem Skoru", ascending=True)

            fig_imp = px.bar(
                imp_df, x="Önem Skoru", y="Özellik", orientation="h",
                title=f"Hedef Değişken ({target}) İçin En Kritik Öznitelikler (OOB Doğruluk: %{rf.oob_score_*100:.1f})",
                color="Önem Skoru", color_continuous_scale="Reds"
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.warning("Sınıflandırma için en az 2 farklı sınıf gereklidir. Lütfen minimum süreyi düşürün.")

    with col_b:
        st.markdown("#### 🔍 Tespit Edilen Taktiksel Rol Paradoksları")
        if len(df_filtered[target].unique()) > 1:
            oob_probs = pd.DataFrame(rf.oob_decision_function_, columns=rf.classes_)
            df_filtered["Model_Tahmini"] = oob_probs.idxmax(axis=1)
            sapmalar = df_filtered[df_filtered[target] != df_filtered["Model_Tahmini"]][
                ["Oyuncu", "Takim", "Gercek_Mevkii", "Model_Tahmini", "Defans_Hucum_Orani", "Yuksek_Siddet_90dk"]
            ]
            if not sapmalar.empty:
                st.dataframe(sapmalar, use_container_width=True, hide_index=True)
            else:
                st.success("Seçili filtrede mevkii/takım kimliği dışına sapan oyuncu bulunmadı.")
        
        if takim_secimi == "Hatayspor":
            st.info("""
            **Hatayspor Analitik Çıkarımı:** 
            * **Erce Kardeşler**, 109 oyundan düşüren pas ile modelde 'Oyun Kurucu' profiline yaklaşır.
            * **Bamgboye & Fernandes**, savunma koşularının hücumu ikiye katlaması nedeniyle 'Defans' sınıfına kayar.
            """)
        elif takim_secimi == "Galatasaray":
            st.info("""
            **Galatasaray Analitik Çıkarımı:** 
            * **Mauro Icardi**, %55 yürüme oranıyla standart forvet kümesinden ayrışır.
            * **Berkan Kutlu**, son 10 dakikadaki yüksek savunma temposuyla farklı bir orta saha profili çizer.
            """)
        else:
            st.info("""
            **Ortak Analitik Çıkarım:** 
            * **Erce Kardeşler**, 109 oyundan düşüren pas ile modelde 'Oyun Kurucu' profiline yaklaşır.
            * **Bamgboye & Fernandes**, savunma koşularının hücumu ikiye katlaması nedeniyle 'Defans' sınıfına kayar.
            * **Mauro Icardi**, %55 yürüme oranıyla standart forvet kümesinden ayrışır.
            """)

# ------------------------------------------------------------------------------
# TAB 3: ISOLATION FOREST (ANOMALİ TESPİTİ)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader(f"Isolation Forest: İstatistiksel Absürtlük ve Aykırı Profil Analizi ({takim_secimi})")
    
    iso = IsolationForest(contamination=contamination_val, random_state=42)
    df_filtered["Anomali_Durum"] = np.where(iso.fit_predict(X_filt_scaled) == -1, "Aykırı (Outlier)", "Normal")
    df_filtered["Anomali_Skoru"] = -iso.score_samples(X_filt_scaled)

    anom_sorted = df_filtered.sort_values(by="Anomali_Skoru", ascending=False)
    
    fig_iso = px.bar(
        anom_sorted, x="Oyuncu", y="Anomali_Skoru", color="Anomali_Durum",
        hover_data=["Takim", "Gercek_Mevkii", "Sure", "Mesafe_90dk", "Yuksek_Siddet_90dk", "Pas_90dk"],
        color_discrete_map={"Aykırı (Outlier)": "#DC2626", "Normal": "#3B82F6"},
        title="Oyuncuların Isolation Forest Anomali Skorları (Yüksek Skor = En Standart Dışı Profil)"
    )
    st.plotly_chart(fig_iso, use_container_width=True)

    st.markdown("#### 📋 En Yüksek Anomali Skoruna Sahip Oyuncular")
    st.dataframe(
        anom_sorted[["Oyuncu", "Takim", "Gercek_Mevkii", "Sure", "Anomali_Skoru", "Anomali_Durum", "Yuksek_Siddet_90dk", "Pas_90dk"]].head(8),
        use_container_width=True, hide_index=True
    )

# ------------------------------------------------------------------------------
# TAB 4: KARTEZYEN & MDS SAHA GEOMETRİSİ
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Kartezyen Mesafe Matrisleri ve MDS Saha Rekonstrüksiyonu")
    
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=42)
    
    if takim_secimi == "Galatasaray":
        coords = mds.fit_transform(gs_cart)
        df_mds = pd.DataFrame({"Oyuncu": gs_11, "X": coords[:, 0], "Y": coords[:, 1]})
        c1, c2 = st.columns(2)
        with c1:
            fig_m = px.scatter(df_mds, x="X", y="Y", text="Oyuncu", title="Galatasaray Savunma Geometrisi (MDS)", size_max=18)
            fig_m.update_traces(textposition="top center", marker=dict(size=14, color="#A90432", line=dict(width=2, color="gold")))
            st.plotly_chart(fig_m, use_container_width=True)
        with c2:
            fig_h = px.imshow(gs_cart, x=gs_11, y=gs_11, text_auto=True, color_continuous_scale="YlOrRd_r", title="GS İkili Mesafe Matrisi (m)")
            st.plotly_chart(fig_h, use_container_width=True)

    elif takim_secimi == "Hatayspor":
        coords = mds.fit_transform(hatay_cart)
        df_mds = pd.DataFrame({"Oyuncu": hatay_11, "X": coords[:, 0], "Y": coords[:, 1]})
        c1, c2 = st.columns(2)
        with c1:
            fig_m = px.scatter(df_mds, x="X", y="Y", text="Oyuncu", title="Hatayspor Savunma Geometrisi (MDS)")
            fig_m.update_traces(textposition="top center", marker=dict(size=14, color="#800000"))
            st.plotly_chart(fig_m, use_container_width=True)
        with c2:
            fig_h = px.imshow(hatay_cart, x=hatay_11, y=hatay_11, text_auto=True, color_continuous_scale="PuBu_r", title="Hatayspor İkili Mesafe Matrisi (m)")
            st.plotly_chart(fig_h, use_container_width=True)

    else:
        fig_cross = px.imshow(
            cross_matrix, x=hatay_11, y=gs_11, text_auto=True, color_continuous_scale="RdYlGn",
            labels=dict(x="Hatayspor Oyuncuları", y="Galatasaray Oyuncuları", color="Mesafe (m)"),
            title="GS Hücumdayken Rakiple Kartezyen Eşleşme Matrisi (Yeşil = En Yakın Markaj)"
        )
        st.plotly_chart(fig_cross, use_container_width=True)
        st.success("**Kritik Eşleşme Bulguları:** Icardi – Kilama (**7 m**), Dubois – Fernandes (**10 m**), Köhn – Bamgboye (**10 m**) ve Torreira – Strandberg (**10 m**) maçın en sıkı gölge markajlarıdır.")

# ------------------------------------------------------------------------------
# TAB 5: HİYERARŞİK KÜMELEME & GMM
# ------------------------------------------------------------------------------
with tab5:
    st.subheader(f"Hiyerarşik Benzerlik Ağacı ve Olasılıksal Rol Dağılımı ({takim_secimi})")
    
    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("#### 🌳 Hiyerarşik Kümeleme (Ward Dendrogram)")
        fig_dend, ax = plt.subplots(figsize=(8, 5))
        Z = linkage(X_filt_scaled, method='ward')
        labels_dend = [f"{r['Oyuncu']} ({r['Takim']})" for _, r in df_filtered.iterrows()]
        dendrogram(Z, labels=labels_dend, leaf_rotation=75, leaf_font_size=8, ax=ax)
        ax.set_ylabel("Öklid Uzaklığı")
        st.pyplot(fig_dend)

    with col_g2:
        st.markdown("#### 🎲 Gaussian Mixture Models (GMM Soft Clustering)")
        n_comp = min(k_clusters, len(df_filtered))
        if n_comp >= 2:
            gmm = GaussianMixture(n_components=n_comp, covariance_type='full', random_state=42)
            probs = gmm.fit(X_filt_scaled).predict_proba(X_filt_scaled)
            role_cols = [f"Gizli_Rol_{i+1}" for i in range(n_comp)]
            fig_gmm = px.imshow(
                np.round(probs, 2), x=role_cols, y=labels_dend, text_auto=True,
                color_continuous_scale="YlGnBu", title=f"Oyuncuların {n_comp} Gizli Role Aidiyet Olasılıkları"
            )
            st.plotly_chart(fig_gmm, use_container_width=True)

# ------------------------------------------------------------------------------
# TAB 6: ZAMAN SERİSİ & KIRILMA ANLARI
# ------------------------------------------------------------------------------
with tab6:
    st.subheader(f"5 Dakikalık Periyotlarda Tempo Değişimi ve Kırılma Anları ({takim_secimi})")
    
    fig_ts = go.Figure()
    
    if takim_secimi in ["Ortak (Karşılaştırmalı)", "Galatasaray"]:
        fig_ts.add_trace(go.Scatter(
            x=df_ts["Periyot"], y=df_ts["Galatasaray"], 
            mode='lines+markers', name='Galatasaray', 
            line=dict(color='#A90432', width=3)
        ))
        
    if takim_secimi in ["Ortak (Karşılaştırmalı)", "Hatayspor"]:
        fig_ts.add_trace(go.Scatter(
            x=df_ts["Periyot"], y=df_ts["Hatayspor"], 
            mode='lines+markers', name='Hatayspor', 
            line=dict(color='#475569', width=3, dash='dash' if takim_secimi == "Ortak (Karşılaştırmalı)" else 'solid')
        ))
    
    olaylar = [
        ("50-55", "orange", "52' Lamine Diack Golü (0-1)", 1.04),
        ("75-80", "green",  "80' Icardi Penaltı (1-1)",    1.04),
        ("85-90", "red",    "90' Batshuayi Golü (2-1)",    0.96),
    ]
    for periyot, renk, metin, y_konum in olaylar:
        fig_ts.add_shape(
            type="line", x0=periyot, x1=periyot, y0=0, y1=1,
            xref="x", yref="paper",
            line=dict(color=renk, width=2, dash="dot")
        )
        fig_ts.add_annotation(
            x=periyot, y=y_konum, xref="x", yref="paper",
            text=metin, showarrow=False,
            font=dict(color=renk, size=11)
        )
    
    fig_ts.update_layout(
        title=f"{takim_secimi} — Yüksek Hızlı Koşu + Sprint Mesafesi (5 Dk'lık Periyotlar - m)",
        xaxis_title="Maç Dakika Dilimi",
        yaxis_title="Yüksek Şiddetli Koşu (m)",
        hovermode="x unified"
    )
    st.plotly_chart(fig_ts, use_container_width=True)
    
    if takim_secimi == "Hatayspor":
        st.info("**Hatayspor Tempo Analizi:** İlk yarı sonunda (45+) 350 m seviyesine gerileyen yüksek şiddetli koşu mesafesi, ikinci yarının başında ve 60-65. dakikalarda (540 m) yeniden yükselmiş; 80. dakikadaki beraberlik golünden sonra dahi 430-495 m bandında dengeli kalmıştır.")
    elif takim_secimi == "Galatasaray":
        st.warning("**Galatasaray Tempo Analizi:** 85-90. dakikalar arasında maçın en düşük yüksek şiddetli koşu mesafesine (**280 m**) gerilemişken, 90. dakikadaki Batshuayi golüyle birlikte **90+ uzatma bölümünde 733 m** ile maçın en yüksek ikinci patlayıcı koşu zirvesine ulaşmıştır.")
    else:
        st.warning("**Karşılaştırmalı Kırılma Anomalisi:** Hatayspor maç boyunca daha yatay ve dengeli bir tempo sergilerken, Galatasaray 85-90. dakikalardaki 280 m'lik düşüşün ardından 90+ uzatmalarda 733 m'ye sıçrayarak maçın fiziksel kırılma anını yaratmıştır.")

# ------------------------------------------------------------------------------
# TAB 7: TAKIMLAR ARASI YAN YANA KARŞILAŞTIRMA
# ------------------------------------------------------------------------------
with tab7:
    st.subheader("Galatasaray vs Hatayspor: Takım Düzeyinde Fiziksel & Taktiksel Kıyaslama")
    
    df_all_sure = df[df["Sure"] >= min_sure].copy()
    team_comp = df_all_sure.groupby("Takim")[features].mean().round(2).reset_index()
    team_comp["Takim_Adi"] = team_comp["Takim"].map({"GS": "Galatasaray", "Hatay": "Hatayspor"})
    
    c_t1, c_t2 = st.columns(2)
    with c_t1:
        # Normalize edilmiş Radar Grafiği
        radar_cols = ["Mesafe_90dk", "Yuksek_Siddet_90dk", "Yurume_Orani", "Azami_Hiz", "Metabolik_Guc", "Defans_Hucum_Orani"]
        radar_labels = ["90 Dk Mesafe", "Yüksek Şiddet", "Yürüme %", "Azami Hız", "Metabolik Güç", "Defans/Hücum Oranı"]
        
        fig_radar = go.Figure()
        for _, row in team_comp.iterrows():
            norm_vals = [(row[c] / df_all_sure[c].max()) * 100 for c in radar_cols]
            fig_radar.add_trace(go.Scatterpolar(
                r=norm_vals + [norm_vals[0]],
                theta=radar_labels + [radar_labels[0]],
                fill='toself',
                name=row["Takim_Adi"],
                line=dict(color="#A90432" if row["Takim"] == "GS" else "#475569")
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            title="Takım Profilleri Radar Karşılaştırması (Maksimuma Göre %)"
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        
    with c_t2:
        fig_box = px.box(
            df_all_sure, x="Takim", y="Yuksek_Siddet_90dk", color="Takim", points="all",
            hover_data=["Oyuncu", "Gercek_Mevkii"],
            color_discrete_map={"GS": "#A90432", "Hatay": "#475569"},
            title="Takım Bazlı Yüksek Şiddetli Koşu Dağılımı (90 Dk - m)"
        )
        st.plotly_chart(fig_box, use_container_width=True)
        
    st.markdown("#### 📊 Takım Bazlı Ortalama Metrik Tablosu")
    st.dataframe(
        team_comp[["Takim_Adi"] + features].rename(columns={"Takim_Adi": "Takım"}),
        use_container_width=True, hide_index=True
    )
