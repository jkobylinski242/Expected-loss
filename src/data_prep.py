from pathlib import Path
import pandas as pd

data_dir = Path(__file__).resolve().parent.parent / "data"
sciezka_wejsciowa = data_dir / "lending_club_clean.csv"

df = pd.read_csv(sciezka_wejsciowa, low_memory=False)

# Wyznaczenie roku udzielenia pożyczki
df["issue_year"] = pd.to_datetime(
    df["issue_d"], format="%b-%Y", errors="coerce"
).dt.year

# Usunięcie niepotrzebnych kolumn (jeśli istnieją)
df = df.drop(columns=["loan_status", "term"], errors="ignore")

# Podział na zbiory według lat
train_raw = df[df["issue_year"].isin([2012, 2013])].copy()
val_raw = df[df["issue_year"] == 2014].copy()
test_raw = df[df["issue_year"] == 2015].copy()

# Zapis do folderu data/
train_raw.to_csv(data_dir / "train_2012_2013.csv", index=False)
val_raw.to_csv(data_dir / "val_2014.csv", index=False)
test_raw.to_csv(data_dir / "test_2015.csv", index=False)

print(f"train_2012_2013.csv: {train_raw.shape}")
print(f"val_2014.csv:        {val_raw.shape}")
print(f"test_2015.csv:       {test_raw.shape}")