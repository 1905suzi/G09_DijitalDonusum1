"""ADIM 2 - Temizleme ve zenginleştirme. Çıktı: data/panel_clean.csv, bölge toplamları"""
import pandas as pd
from common import FEATURES, LABELS

df = pd.read_csv("data/raw.csv").sort_values(["iso3", "year"])
cols = FEATURES + ["gdp_pc"]

# 1) Eksik oranı raporu
rep = df[cols].isna().mean().mul(100).round(1).rename("eksik_%")
rep.to_csv("outputs/eksik_oran_once.csv"); print("Eksik oranları (%):\n", rep)

# 2) Strateji: ülke içi interpolasyon + en yakın mevcut yıl (ileri/geri)
df[cols] = df.groupby("iso3")[cols].transform(
    lambda s: s.interpolate(limit_direction="both"))

# 3) Hâlâ tamamen boş olan göstergesi çok olan ülkeleri at (>=3 gösterge)
kalan = df.groupby("iso3")[cols].apply(lambda g: g.isna().all().sum())
atilan = kalan[kalan >= 3].index
df = df[~df["iso3"].isin(atilan)]
print("Atılan ülke:", len(atilan), "| Kalan ülke:", df["iso3"].nunique())

# 4) Kalanı bölge-yıl medyanı, sonra yıl medyanı ile doldur
for c in cols:
    df[c] = df[c].fillna(df.groupby(["region", "year"])[c].transform("median"))
    df[c] = df[c].fillna(df.groupby("year")[c].transform("median"))
df.to_csv("data/panel_clean.csv", index=False)
print("Eksik kalan:", int(df[cols].isna().sum().sum()))

# 5) Bölge toplamları (son yıl, ortalama & medyan)
last = df[df["year"] == df["year"].max()]
bolge = last.groupby("region")[cols].agg(["mean", "median"]).round(2)
bolge.to_csv("outputs/bolge_toplamlari.csv"); print(bolge)
