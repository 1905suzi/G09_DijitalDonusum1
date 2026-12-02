"""ADIM 3 - Keşifsel analiz: korelasyon, PCA, Türkiye trendi. Çıktılar: outputs/*.html"""
import pandas as pd, plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from common import FEATURES, LABELS, prep

df = pd.read_csv("data/panel_clean.csv")
last = df[df["year"] == df["year"].max()].reset_index(drop=True)
cols = FEATURES + ["gdp_pc"]

# Korelasyon ısı haritası
corr = last[cols].corr().round(2)
fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                title="Gösterge korelasyonları (son yıl)")
fig.write_html("outputs/korelasyon.html")

# PCA (2 boyut)
Z = StandardScaler().fit_transform(prep(last))
pca = PCA(n_components=2).fit(Z)
P = pca.transform(Z)
last["PC1"], last["PC2"] = P[:, 0], P[:, 1]
print("Açıklanan varyans:", pca.explained_variance_ratio_.round(3))
load = pd.DataFrame(pca.components_.T, index=FEATURES, columns=["PC1", "PC2"]).round(2)
print("Yükler:\n", load); load.to_csv("outputs/pca_yukler.csv")
fig = px.scatter(last, x="PC1", y="PC2", color="region", hover_name="country",
                 title=f"PCA haritası (açıklanan varyans: {pca.explained_variance_ratio_.sum():.0%})")
tr = last[last["iso3"] == "TUR"]
fig.add_scatter(x=tr["PC1"], y=tr["PC2"], mode="markers+text", text=["Türkiye"],
                textposition="top center", marker=dict(size=16, color="red", symbol="star"),
                name="Türkiye")
fig.write_html("outputs/pca.html")

# Türkiye trendi
t = df[df["iso3"] == "TUR"].melt(id_vars="year", value_vars=cols)
t["variable"] = t["variable"].map(LABELS)
fig = px.line(t, x="year", y="value", facet_col="variable", facet_col_wrap=4, markers=True,
              title="Türkiye 2015-2024")
fig.update_yaxes(matches=None, showticklabels=True)
fig.write_html("outputs/turkiye_trend.html")
print("Kaydedildi: outputs/")
