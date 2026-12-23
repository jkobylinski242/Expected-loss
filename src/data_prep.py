from pathlib import Path
import pandas as pd
#aaa
data_dir = Path(__file__).resolve().parent.parent / "data"
sciezka_wejsciowa = data_dir / "lending_club_clean.csv"

df = pd.read_csv(sciezka_wejsciowa, low_memory=False)

# Wyznaczenie roku udzielenia pożyczki
df["issue_year"] = pd.to_datetime(
    df["issue_d"], format="%b-%Y", errors="coerce"
).dt.year

# Usunięcie niepotrzebnych kolumn (jeśli istnieją)
df = df.drop(columns=["loan_status", "term"], errors="ignore")
df["emp_length"] = (
    df["emp_length"]
    .astype("string")
    .str.strip()
    .replace({"< 1 year": "0", "10+ years": "10"})
    .str.extract(r"(\d+)", expand=False)
    .astype(float)
)
df["home_ownership"] = (
    df["home_ownership"]
    .astype("string")
    .str.strip()
    .replace({"NONE": "OTHER", "ANY": "OTHER"})
)
df["ead"] = df["loan_amnt"].astype(float)



# Wyciągnięcie miesiąca z issue_d (jeśli jeszcze go nie ma)
issue_month = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce").dt.month

# Podział na zbiory według lat i półroczy
train_raw = df[df["issue_year"].isin([2012, 2013, 2014])].copy()
val_raw = df[(df["issue_year"] == 2015) & (issue_month <= 6)].copy()
test_raw = df[(df["issue_year"] == 2015) & (issue_month >= 7)].copy()

defaults = train_raw[train_raw["target"] == 1].copy()
ead_def = defaults["funded_amnt"] - defaults["total_rec_prncp"]
net_rec = defaults["recoveries"] - defaults["collection_recovery_fee"]

valid = defaults["funded_amnt"] > 0
loss = ead_def[valid] - net_rec[valid]
lgd_values = (loss / defaults.loc[valid, "funded_amnt"]).clip(0.0, 1.0)

overall_lgd = float(lgd_values.mean())
lgd_by_grade = lgd_values.groupby(defaults.loc[valid, "grade"]).mean().sort_index()

print(f"\nEmpiryczne LGD (Train ogółem): {overall_lgd:.4f}")
print("Empiryczne LGD per grade (Train):")
print(lgd_by_grade.round(4).to_string())

# 2. Dopisanie wyliczonego LGD do wszystkich 3 zbiorów
for part in (train_raw, val_raw, test_raw):
    part["lgd_const"] = overall_lgd
    part["lgd_grade"] = part["grade"].map(lgd_by_grade).fillna(overall_lgd)

# 3. Usunięcie kolumn rozliczeniowych (żeby nie było wycieku danych do modeli PD)
lgd_cols = ["funded_amnt", "total_rec_prncp", "recoveries", "collection_recovery_fee"]
train_raw = train_raw.drop(columns=lgd_cols, errors="ignore")
val_raw = val_raw.drop(columns=lgd_cols, errors="ignore")
test_raw = test_raw.drop(columns=lgd_cols, errors="ignore")


# Zapis do folderu data/
train_raw.to_csv(data_dir / "train_2012_2014.csv", index=False)
val_raw.to_csv(data_dir / "val_2015_h1.csv", index=False)
test_raw.to_csv(data_dir / "test_2015_h2.csv", index=False)

print(f"train_2012_2014.csv: {train_raw.shape}")
print(f"val_2015_h1.csv:        {val_raw.shape}")
print(f"test_2015_h2.csv:       {test_raw.shape}")

