"""ADIM 1 - Veri edinme (wbgapi). Çıktı: data/raw.csv"""
import wbgapi as wb, pandas as pd
from common import WDI, WGI, START, END

years = range(START, END + 1)

def pull(codes, db=None):
    kw = dict(time=years, columns="series", labels=False)
    if db: kw["db"] = db
    d = wb.data.DataFrame(list(codes), **kw).reset_index()
    d = d.rename(columns={"economy": "iso3", "time": "year", **codes})
    d["year"] = d["year"].astype(str).str.replace("YR", "").astype(int)
    return d

wdi = pull(WDI)
wgi = pull(WGI, db=3)           # Worldwide Governance Indicators
df = wdi.merge(wgi, on=["iso3", "year"], how="outer")

meta = wb.economy.DataFrame().reset_index()
meta = meta[meta["aggregate"] == False][["id", "name", "region", "incomeLevel"]]
meta.columns = ["iso3", "country", "region", "income"]

df = df.merge(meta, on="iso3", how="inner")   # bölge/gelir toplulukları elenir
df.to_csv("data/raw.csv", index=False)
print(df.shape, "ülke sayısı:", df["iso3"].nunique())
