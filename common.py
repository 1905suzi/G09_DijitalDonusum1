"""Ortak ayarlar ve önişleme (tüm adımlar + Streamlit aynı fonksiyonu kullanır)."""
import numpy as np

# World Bank gösterge kodları -> kısa ad
WDI = {
    "IT.NET.USER.ZS": "internet",        # İnternet kullanımı (% nüfus)
    "IT.NET.BBND.P2": "broadband",       # Sabit genişbant (100 kişi başı)
    "IT.CEL.SETS.P2": "mobile",          # Mobil abonelik (100 kişi başı)
    "TX.VAL.TECH.MF.ZS": "tech_export",  # Yüksek teknoloji ihracatı (% imalat ihracatı)
    "GB.XPD.RSDV.GD.ZS": "rd",           # Ar-Ge harcaması (% GSYİH)
    "SE.TER.ENRR": "tertiary",           # Yükseköğretim okullaşma
    "NY.GDP.PCAP.PP.KD": "gdp_pc",       # Kişi başı GSYİH (PPP, sabit $)
}
WGI = {"GOV_WGI_GE.EST": "gov_eff"}      # Yönetişim: Hükümet etkinliği (WGI, db=3)

DIGITAL = ["internet", "broadband", "mobile", "tech_export", "rd", "tertiary"]
FEATURES = DIGITAL + ["gov_eff"]         # kümeleme özellikleri
LOG_COLS = ["broadband", "mobile", "rd"] # çarpık dağılım -> log1p
LABELS = {
    "internet": "İnternet kullanımı (%)", "broadband": "Sabit genişbant (/100)",
    "mobile": "Mobil abonelik (/100)", "tech_export": "Yüksek tek. ihracatı (%)",
    "rd": "Ar-Ge (% GSYİH)", "tertiary": "Yükseköğretim (%)",
    "gov_eff": "Hükümet etkinliği", "gdp_pc": "Kişi başı GSYİH (PPP)",
}
START, END = 2015, 2024

def prep(df, cols=None):
    cols = cols or FEATURES
    X = df[cols].astype(float).copy()
    for c in LOG_COLS:
        if c in X:
            X[c] = np.log1p(X[c].clip(lower=0))
    return X

def unprep(X):
    X = X.copy()
    for c in LOG_COLS:
        if c in X:
            X[c] = np.expm1(X[c])
    return X
