"""ADIM 5 - Streamlit arayüzü:  streamlit run app.py"""
from pathlib import Path
import numpy as np, pandas as pd, joblib, plotly.express as px, plotly.graph_objects as go
import streamlit as st
from common import FEATURES, DIGITAL, LABELS, prep

BASE_DIR = Path(__file__).resolve().parent
st.set_page_config(page_title="Dijital Dönüşüm Haritası", layout="wide")


def _show_csv(title, path, hint="Önce 04_model.py çalıştırın.", **read_kw):
    st.subheader(title)
    try:
        st.dataframe(pd.read_csv(BASE_DIR / path, **read_kw), width="stretch")
    except FileNotFoundError:
        st.info(hint)


def _show_html(title, path, height=550):
    st.subheader(title)
    p = BASE_DIR / path
    if p.exists():
        if hasattr(st, "iframe"):
            st.iframe(p, width="stretch", height=height)
        else:
            import streamlit.components.v1 as components
            components.html(p.read_text(encoding="utf-8"), height=height, scrolling=True)
    else:
        st.info("Bu grafik için önce 03_kesif.py çalıştırın.")

@st.cache_data
def load():
    return pd.read_csv(BASE_DIR / "data/panel_clustered.csv")


def _rebuild_model(df):
    """Farklı scikit-learn sürümlerinde model.joblib açılamazsa modeli otomatik yeniden kurar."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupShuffleSplit

    X = prep(df)
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    K = 4
    km = KMeans(K, n_init=20, random_state=42).fit(Z)
    skor = pd.Series(Z.mean(axis=1)).groupby(km.labels_).mean().sort_values()
    names = ["Geride Kalanlar", "Gelişenler", "Yükselenler", "Dijital Liderler"]
    rank_of = {int(c): i for i, c in enumerate(skor.index)}

    Xr = prep(df, DIGITAL)
    y = np.log(df["gdp_pc"].clip(lower=1))
    tr, _ = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(Xr, y, groups=df["iso3"]))
    rscaler = StandardScaler().fit(Xr.iloc[tr])
    A = rscaler.transform(Xr.iloc[tr])
    ridge = Ridge(alpha=1.0).fit(A, y.iloc[tr])
    rf = RandomForestRegressor(300, min_samples_leaf=3, random_state=42, n_jobs=-1).fit(A, y.iloc[tr])
    return {
        "scaler": scaler, "kmeans": km, "rank_of": rank_of, "names": names, "K": K,
        "reg_scaler": rscaler, "ridge": ridge, "rf": rf, "features": FEATURES,
    }


@st.cache_resource
def load_model():
    try:
        return joblib.load(BASE_DIR / "model.joblib")
    except Exception:
        return _rebuild_model(load())

df, M = load(), load_model()
names = M["names"]; YMAX = int(df["year"].max())
last = df[df["year"] == YMAX]
st.title("Ülkelerin Dijital Dönüşüm Haritası")
st.caption("Kaynak: World Bank WDI & WGI · K-Means kümeleme · Ridge/RandomForest")
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "🗺️ Harita",
        "📊 Radar karşılaştırma",
        "🎛️ Simülatör",
        "🇹🇷 Türkiye",
        "📈 Model & Keşif",
        "🤝 İmza: Ülke İkizi Bulucu",
    ]
)

with tab1:
    yil = st.slider("Yıl", int(df["year"].min()), YMAX, YMAX)
    d = df[df["year"] == yil]
    fig = px.choropleth(d, locations="iso3", color="cluster_name", hover_name="country",
                        category_orders={"cluster_name": names}, hover_data=FEATURES)
    fig.update_layout(height=550, margin=dict(l=0, r=0, t=10, b=0)); st.plotly_chart(fig, width="stretch")
    st.dataframe(d.groupby("cluster_name")[FEATURES].mean().round(2).reindex(names), width="stretch")

with tab2:
    ulkeler = sorted(last["country"])
    c1, c2 = st.columns(2)
    a = c1.selectbox("Ülke 1", ulkeler, index=ulkeler.index("Turkiye") if "Turkiye" in ulkeler else 0)
    b = c2.selectbox("Ülke 2", ulkeler, index=ulkeler.index("Germany") if "Germany" in ulkeler else 1)
    pct = last[FEATURES].rank(pct=True) * 100        # yüzdelik sıra (0-100)
    fig = go.Figure()
    for u in (a, b):
        v = pct[last["country"] == u].iloc[0].tolist()
        fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=[LABELS[f] for f in FEATURES] + [LABELS[FEATURES[0]]],
                                      fill="toself", name=u))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=500)
    st.plotly_chart(fig, width="stretch")
    st.caption("Eksenler: ülkenin dünya içindeki yüzdelik sırası.")

with tab3:
    st.subheader("Türkiye'nin göstergeleri değişirse küme ve tahmini GSYİH nasıl değişir?")
    tr = last[last["iso3"] == "TUR"].iloc[0]
    st.write(f"Şu anki küme: **{tr['cluster_name']}**")
    if tr["cluster_name"] == names[-1]:
        st.caption(
            "Türkiye zaten en üst kümede (Dijital Liderler) yer alıyor; değerleri artırmak tahmini GSYİH üzerindeki etkiyi, "
            "düşürmek ise hangi eşikte alt kümeye geçileceğini gösterir."
        )
    vals = {}
    cols = st.columns(2)
    for i, f in enumerate(FEATURES):
        lo, hi = float(last[f].min()), float(last[f].max())
        vals[f] = cols[i % 2].slider(LABELS[f], lo, hi, float(np.clip(tr[f], lo, hi)))
    Z = M["scaler"].transform(prep(pd.DataFrame([vals])))
    yeni = names[M["rank_of"][int(M["kmeans"].predict(Z)[0])]]
    st.metric("Simüle edilen küme", yeni, delta=None if yeni == tr["cluster_name"] else "değişti")
    X_reg = M["reg_scaler"].transform(prep(pd.DataFrame([vals]), FEATURES[:6]))
    gdp_ridge = np.exp(M["ridge"].predict(X_reg))[0]
    gdp_rf = np.exp(M["rf"].predict(X_reg))[0]
    c_r, c_rf = st.columns(2)
    c_r.metric("Ridge tahmini kişi başı GSYİH (PPP)", f"${gdp_ridge:,.0f}")
    c_rf.metric("RandomForest tahmini kişi başı GSYİH (PPP)", f"${gdp_rf:,.0f}")
    st.info(
        "Not: Regresyon modelleri yalnızca 6 dijital göstergeyi kullanır (Hükümet etkinliği yalnızca kümelemeyi etkiler). "
        "Tahminler korelasyona dayalıdır, nedensellik ifade etmez; ülke ortalamaları iç eşitsizlikleri gizleyebilir."
    )

with tab4:
    t = df[df["iso3"] == "TUR"].sort_values("year")
    st.dataframe(t[["year", "cluster_name"] + FEATURES].set_index("year").round(2), width="stretch")
    _show_html("Türkiye 2015–2024 Gösterge Trendleri", "outputs/turkiye_trend.html", height=620)
    _show_csv("Üst kümeye / lider referansa geçiş için açıklar", "outputs/turkiye_aciklar.csv", index_col=0)
    st.caption(
        "Not: Türkiye 2017'den beri Dijital Liderler kümesinde olduğu için referans olarak bu kümedeki kişi başı GSYİH'sı en yüksek ilk 10 ülke alınmıştır. "
        "Yükseköğretim göstergesi brüt okullaşma oranıdır (%100'ü aşabilir)."
    )
    _show_csv("En yakın 5 ülke", "outputs/turkiye_en_yakin_5.csv")
    _show_csv("Ar-Ge -> Yüksek Teknoloji İhracatı Gecikme Analizi", "outputs/ar_ge_gecikme.csv")
    st.caption("Korelasyon gecikme yılı (0-4 yıl) arttıkça Ar-Ge harcamasının ihracatla ilişkisinin nasıl değiştiğini gösterir.")

with tab5:
    c1, c2 = st.columns(2)
    with c1:
        _show_csv("Silhouette Skorları (k = 2..8)", "outputs/silhouette.csv", index_col=0)
        _show_csv("Kümeleme Karşılaştırması (K-Means vs Ward)", "outputs/kume_karsilastirma.csv")
    with c2:
        _show_csv("Regresyon Performans Metrikleri", "outputs/regresyon_metrikleri.csv")
        _show_csv("PCA Bileşen Yükleri", "outputs/pca_yukler.csv", "Önce 03_kesif.py çalıştırın.", index_col=0)
    st.subheader("SHAP Özellik Önem Analizi (RandomForest)")
    shap_path = BASE_DIR / "outputs/shap.png"
    if shap_path.exists():
        st.image(str(shap_path), width="stretch")
    else:
        st.info("SHAP görseli için önce 04_model.py çalıştırın.")
    st.subheader("Hiyerarşik Kümeleme Dendrogramı (Ward)")
    dendro_path = BASE_DIR / "outputs/dendrogram.png"
    if dendro_path.exists():
        st.image(str(dendro_path), width="stretch")
    else:
        st.info("Dendrogram görseli için önce 04_model.py çalıştırın.")
    with st.expander("Keşifsel İnteraktif Grafikler (Korelasyon & PCA)"):
        _show_html("Gösterge Korelasyonları", "outputs/korelasyon.html")
        _show_html("PCA 2B Ülke Haritası", "outputs/pca.html")

with tab6:
    st.subheader("🌍 Ülke İkizi Bulucu")
    st.caption("Dijital dönüşüm göstergeleri bazında seçilen ülkeye en benzer ülkeleri keşfet.")

    yillar = sorted(df["year"].unique().tolist(), reverse=True)
    c1, c2, c3 = st.columns([1.8, 1.2, 1.2])
    secilen_yil = c2.selectbox("Yıl", yillar, index=0, key="ikiz_yil")
    dy = df[df["year"] == secilen_yil].reset_index(drop=True)
    ulkeler_y = sorted(dy["country"].unique())
    secilen_ulke = c1.selectbox(
        "Ülke seç",
        ulkeler_y,
        index=ulkeler_y.index("Turkiye") if "Turkiye" in ulkeler_y else 0,
        key="ikiz_ulke",
    )
    k_ikiz = c3.slider("Kaç ikiz?", 3, 10, 5, key="ikiz_k")

    Z_y = M["scaler"].transform(prep(dy))
    idx = dy.index[dy["country"] == secilen_ulke][0]
    dy["mesafe"] = np.linalg.norm(Z_y - Z_y[idx], axis=1)

    secilen_row = dy.iloc[idx]
    ikizler = dy[dy["country"] != secilen_ulke].nsmallest(k_ikiz, "mesafe")
    en_yakin = ikizler.iloc[0]

    st.markdown(
        f"**{secilen_ulke}** → küme: `{secilen_row['cluster_name']}` | "
        f"En yakın ikiz: **{en_yakin['country']}** "
        f"(küme: `{en_yakin['cluster_name']}`, mesafe: `{en_yakin['mesafe']:.3f}`)"
    )

    goster = ikizler[["country", "cluster_name", "mesafe"] + FEATURES].copy().set_index("country")
    goster[["mesafe"] + FEATURES] = goster[["mesafe"] + FEATURES].round(2)
    st.dataframe(goster, width="stretch")

    pct_y = dy[FEATURES].rank(pct=True) * 100
    radar_fig = go.Figure()
    for u in (secilen_ulke, en_yakin["country"]):
        v = pct_y[dy["country"] == u].iloc[0].tolist()
        radar_fig.add_trace(
            go.Scatterpolar(
                r=v + v[:1],
                theta=[LABELS[f] for f in FEATURES] + [LABELS[FEATURES[0]]],
                fill="toself",
                name=u,
            )
        )
    radar_fig.update_layout(
        title=f"{secilen_ulke} vs {en_yakin['country']} — dijital göstergeler (yüzdelik sıra)",
        polar=dict(radialaxis=dict(range=[0, 100])),
        height=480,
    )
    st.plotly_chart(radar_fig, width="stretch")
    st.caption("Eksenler: ülkenin dünya içindeki yüzdelik sırası (0 = en düşük, 100 = en yüksek).")

    ikiz_set = set(ikizler["iso3"])
    dy_map = dy.copy()
    dy_map["rol"] = np.where(
        dy_map["iso3"] == secilen_row["iso3"],
        "Seçilen ülke",
        np.where(dy_map["iso3"].isin(ikiz_set), "Dijital ikiz", "Diğer"),
    )
    dy_map["mesafe"] = dy_map["mesafe"].round(3)
    map_fig = px.choropleth(
        dy_map,
        locations="iso3",
        color="rol",
        hover_name="country",
        hover_data={"mesafe": ":.3f"},
        category_orders={"rol": ["Diğer", "Dijital ikiz", "Seçilen ülke"]},
        color_discrete_map={
            "Diğer": "#d3d8de",
            "Dijital ikiz": "#1b9e77",
            "Seçilen ülke": "#d62728",
        },
        title=f"{secilen_ulke} ve en yakın {k_ikiz} dijital ikizi ({secilen_yil})",
    )
    map_fig.update_layout(height=500, margin=dict(l=0, r=0, t=40, b=0))
    st.plotly_chart(map_fig, width="stretch")
