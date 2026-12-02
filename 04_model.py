"""ADIM 4 - Kümeleme + regresyon + Türkiye analizi. Çıktı: model.joblib, data/panel_clustered.csv"""
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score, r2_score, mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from scipy.cluster.hierarchy import linkage, dendrogram
from common import FEATURES, DIGITAL, LABELS, prep, unprep

df = pd.read_csv("data/panel_clean.csv")
YMAX = df["year"].max()

# ---------- A) K-Means: k seçimi (Silhouette) ----------
# Tüm ülke-yıllar tek ölçekleyici/model ile kümelenir -> kümeler yıllar arası karşılaştırılabilir.
X = prep(df)
scaler = StandardScaler().fit(X)
Z = scaler.transform(X)
sil = {}
for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=42).fit(Z)
    sil[k] = silhouette_score(Z, km.labels_, sample_size=1500, random_state=42)
print("Silhouette:", {k: round(v, 3) for k, v in sil.items()})
# Yorumlanabilirlik için 3-6 arasında en iyi k
K = max(range(3, 7), key=lambda k: sil[k]); print("Seçilen k =", K)
pd.Series(sil, name="silhouette").to_csv("outputs/silhouette.csv")

km = KMeans(K, n_init=20, random_state=42).fit(Z)
df["cl_raw"] = km.labels_

# Kümeleri gelişmişliğe göre sırala ve adlandır
skor = pd.Series(Z.mean(axis=1)).groupby(df["cl_raw"].values).mean().sort_values()
NAMES = {3: ["Geride Kalanlar", "Yükselenler", "Dijital Liderler"],
         4: ["Geride Kalanlar", "Gelişenler", "Yükselenler", "Dijital Liderler"],
         5: ["Geride Kalanlar", "Gelişenler", "Yükselenler", "İleri Düzey", "Dijital Liderler"],
         6: ["Çok Geride", "Geride Kalanlar", "Gelişenler", "Yükselenler", "İleri Düzey", "Dijital Liderler"]}[K]
rank_of = {c: i for i, c in enumerate(skor.index)}           # ham etiket -> sıra (0=en geri)
name_of = {c: NAMES[rank_of[c]] for c in skor.index}
df["cluster_rank"] = df["cl_raw"].map(rank_of)
df["cluster_name"] = df["cl_raw"].map(name_of)

prof = df.groupby("cluster_name")[FEATURES + ["gdp_pc"]].mean().round(2).loc[NAMES]
print("\nKüme profilleri:\n", prof); prof.to_csv("outputs/kume_profilleri.csv")

# ---------- B) Hiyerarşik (Ward) karşılaştırma (son yıl) ----------
last = df[df["year"] == YMAX].reset_index(drop=True)
Zl = scaler.transform(prep(last))
hc = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(Zl)
km_sil = round(silhouette_score(Zl, last["cl_raw"]), 3)
ward_sil = round(silhouette_score(Zl, hc.labels_), 3)
ari = round(adjusted_rand_score(last["cl_raw"], hc.labels_), 3)
print("\nSon yıl Silhouette  K-Means:", km_sil, "| Ward:", ward_sil, "| ARI (uyum):", ari)
pd.DataFrame([{"yil": int(YMAX), "k": K, "kmeans_silhouette": km_sil,
               "ward_silhouette": ward_sil, "ari": ari}]).to_csv("outputs/kume_karsilastirma.csv", index=False)
plt.figure(figsize=(18, 6))
dendrogram(linkage(Zl, "ward"), labels=last["iso3"].values, leaf_font_size=5)
plt.title("Hiyerarşik kümeleme (Ward)"); plt.tight_layout()
plt.savefig("outputs/dendrogram.png", dpi=150); plt.close()

# ---------- C) Regresyon: log(GSYİH) ~ dijital göstergeler ----------
Xr = prep(df, DIGITAL); y = np.log(df["gdp_pc"].clip(lower=1))
tr, te = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(Xr, y, groups=df["iso3"]))
rscaler = StandardScaler().fit(Xr.iloc[tr])
A, B = rscaler.transform(Xr.iloc[tr]), rscaler.transform(Xr.iloc[te])
ridge = Ridge(alpha=1.0).fit(A, y.iloc[tr])
rf = RandomForestRegressor(300, min_samples_leaf=3, random_state=42, n_jobs=-1).fit(A, y.iloc[tr])
reg_rows = []
for ad, m in [("Ridge (baseline)", ridge), ("RandomForest", rf)]:
    p = m.predict(B)
    r2 = round(r2_score(y.iloc[te], p), 3)
    rmse = round(mean_squared_error(y.iloc[te], p) ** 0.5, 3)
    reg_rows.append({"model": ad, "r2": r2, "rmse_log": rmse})
    print(f"{ad}: R2={r2:.3f}  RMSE(log)={rmse:.3f}")
pd.DataFrame(reg_rows).to_csv("outputs/regresyon_metrikleri.csv", index=False)
coef = pd.Series(ridge.coef_, index=DIGITAL).sort_values(ascending=False)
print("\nRidge standart katsayılar:\n", coef.round(3))
print("NOT: Bu ilişkiler korelasyondur; nedensellik kanıtlamaz (ters nedensellik, ortak etken: kalkınma/kurumlar).")

try:  # Bonus: SHAP
    import shap
    sv = shap.TreeExplainer(rf).shap_values(B)
    shap.summary_plot(sv, B, feature_names=[LABELS[c] for c in DIGITAL], show=False)
    plt.tight_layout(); plt.savefig("outputs/shap.png", dpi=150); plt.close()
except Exception as e:
    print("SHAP atlandı:", e)

# ---------- D) Türkiye analizi ----------
tur = df[df["iso3"] == "TUR"].sort_values("year")
gecis = tur[["year", "cluster_name"]]; gecis.to_csv("outputs/turkiye_kume_gecisleri.csv", index=False)
print("\nTürkiye küme geçişleri:\n", gecis.to_string(index=False))

t_last = last[last["iso3"] == "TUR"].iloc[0]
Zt = Zl[last.index[last["iso3"] == "TUR"][0]]
d = np.linalg.norm(Zl - Zt, axis=1)
komsu = last.assign(mesafe=d).query("iso3 != 'TUR'").nsmallest(5, "mesafe")[["country", "cluster_name", "mesafe"]]
print("\nTürkiye'ye en yakın 5 ülke:\n", komsu.round(2).to_string(index=False))
komsu.to_csv("outputs/turkiye_en_yakin_5.csv", index=False)

# Üst kümeye geçiş açığı (en üst kümedeyse ilk 10 lider ülke referans alınır)
r = int(t_last["cluster_rank"])
if r < K - 1:
    hedef = df[(df["cluster_rank"] == r + 1) & (df["year"] == YMAX)]
    hedef_etiket = NAMES[r + 1]
else:
    hedef = (
        df[(df["cluster_rank"] == K - 1) & (df["year"] == YMAX) & (df["iso3"] != "TUR")]
        .nlargest(10, "gdp_pc")
    )
    hedef_etiket = f"{NAMES[K - 1]} (İlk 10 Referans)"
hedef_raw = hedef[FEATURES].median()
acik = (hedef_raw - t_last[FEATURES].astype(float))
zstd = pd.Series(scaler.scale_, index=FEATURES)
acik_z = (prep(hedef_raw.to_frame().T).iloc[0] - prep(t_last[FEATURES].to_frame().T).iloc[0]) / zstd
# öncelik = standartlaştırılmış açık x regresyon katsayısı (GSYİH ile ilişki)
w = coef.reindex(FEATURES).fillna(coef.mean()).clip(lower=0.01)
oncelik = (acik_z.clip(lower=0) * w).sort_values(ascending=False)
out = pd.DataFrame({"Türkiye": t_last[FEATURES].astype(float), "Hedef medyan": hedef_raw,
                    "Açık": acik, "Öncelik skoru": oncelik.reindex(FEATURES)}).sort_values(
                    "Öncelik skoru", ascending=False).round(2)
out.index = [LABELS[i] for i in out.index]
print(f"\nHedef: {hedef_etiket} -> öncelikli 3 gösterge:\n", out.head(3))
out.to_csv("outputs/turkiye_aciklar.csv")

# Özgün soru: Ar-Ge -> yüksek teknoloji ihracatı gecikmesi
rows = []
for lag in range(0, 5):
    s = df.assign(rd_lag=df.groupby("iso3")["rd"].shift(lag)).dropna(subset=["rd_lag"])
    rows.append({"gecikme_yil": lag, "korelasyon": round(s["rd_lag"].corr(s["tech_export"]), 3)})
lagdf = pd.DataFrame(rows); print("\nAr-Ge(t-k) ile Yük.Tek.İhracat(t) korelasyonu:\n", lagdf.to_string(index=False))
lagdf.to_csv("outputs/ar_ge_gecikme.csv", index=False)

# ---------- Kaydet ----------
df.to_csv("data/panel_clustered.csv", index=False)
joblib.dump({"scaler": scaler, "kmeans": km, "rank_of": rank_of, "names": NAMES, "K": K,
             "reg_scaler": rscaler, "ridge": ridge, "rf": rf, "features": FEATURES}, "model.joblib")
print("\nmodel.joblib kaydedildi.")
