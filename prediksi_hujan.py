import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# =========================================
# 1. BACA DATA
# =========================================
# 3 baris pertama adalah info lokasi, jadi dilewati
df = pd.read_csv("data/open-meteo-6.22S106.78E15m.csv", skiprows=3, encoding="utf-8")
df.columns = ["Tanggal", "Tavg", "RH_avg", "RR"]

# =========================================
# 2. PEMBERSIHAN DATA
# =========================================
df["Tanggal"] = pd.to_datetime(df["Tanggal"])
df = df.sort_values("Tanggal").drop_duplicates("Tanggal")
df = df.dropna()
df = df[
    df["RH_avg"].between(0, 100)
    & (df["RR"] >= 0)
    & df["Tavg"].between(-5, 45)
].reset_index(drop=True)

# =========================================
# 3. LABEL: BESOK HUJAN ATAU TIDAK
# =========================================
df["label"] = (df["RR"].shift(-1) >= 0.5).astype(int)
df = df.dropna(subset=["label"]).reset_index(drop=True)
df["label"] = df["label"].astype(int)

print("=" * 50)
print("DATA")
print("=" * 50)
print(f"Jumlah data        : {len(df)} hari")
print(f"Hari hujan         : {(df['label'] == 1).sum()}")
print(f"Hari tidak hujan   : {(df['label'] == 0).sum()}\n")

# =========================================
# 4. BAGI DATA: 80% TRAINING, 20% TESTING
# (tanpa diacak, karena data deret waktu)
# =========================================
X = df[["Tavg", "RH_avg"]]
y = df["label"]

split = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# =========================================
# 5. PREPROCESSING: SCALER DI-FIT HANYA PADA TRAINING
# =========================================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# =========================================
# 6. TRAINING MODEL
# =========================================
model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
model.fit(X_train_s, y_train)
pred = model.predict(X_test_s)

# =========================================
# 7. EVALUASI
# =========================================
acc = accuracy_score(y_test, pred)
cm = confusion_matrix(y_test, pred)

print("=" * 50)
print("HASIL EVALUASI MODEL")
print("=" * 50)
print(f"Akurasi: {acc:.1%}\n")

print("Confusion matrix (baris = kondisi asli, kolom = prediksi):")
print(pd.DataFrame(
    cm,
    index=["Asli: Tidak hujan", "Asli: Hujan"],
    columns=["Prediksi: Tidak", "Prediksi: Hujan"],
))
print()

print("Laporan per kelas:")
print(classification_report(
    y_test, pred,
    target_names=["Tidak hujan", "Hujan"],
    digits=2,
))