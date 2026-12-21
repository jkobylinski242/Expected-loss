from pathlib import Path
import pandas as pd

sciezka_wejsciowa = r"C:\Users\konra\.cache\kagglehub\datasets\wordsforthewise\lending-club\versions\3\accepted_2007_to_2018q4.csv\accepted_2007_to_2018Q4.csv"
sciezka_wyjsciowa = Path(__file__).resolve().parent.parent / "data" / "lending_club_clean.csv"
#asdasdaaaa
wybrane_kolumny = [
    # Cechy znane w dniu złożenia wniosku
    "funded_amnt",
    "total_rec_prncp",
    "recoveries",
    "collection_recovery_fee",
    "loan_amnt",
    "int_rate",
    "annual_inc",
    "dti",
    "fico_range_low",
    "emp_length",
    "home_ownership",
    "purpose",
    "revol_util",
    "open_acc",
    "pub_rec",
    "inq_last_6mths",
    "grade",
    "issue_d",
    "term",
    "sub_grade",
    "verification_status",
    "addr_state",
    "total_acc",
    # Status do utworzenia zmiennej docelowej y
    "loan_status",
]

df = pd.read_csv(
    sciezka_wejsciowa, usecols=wybrane_kolumny, low_memory=False
)

# 1. Tylko pożyczki na 36 miesięcy
df = df[df["term"].str.strip() == "36 months"]

# 2. Tylko pożyczki udzielone do końca 2015 r.
df["issue_d_dt"] = pd.to_datetime(
    df["issue_d"], format="%b-%Y", errors="coerce"
)
df = df[df["issue_d_dt"] <= "2015-12-31"]
df = df.drop(columns=["issue_d_dt"])

# 3. Tylko statusy rozstrzygnięte: Fully Paid -> 0, Charged Off / Default -> 1
mapa_statusu = {"Fully Paid": 0, "Charged Off": 1, "Default": 1}
df = df[df["loan_status"].isin(mapa_statusu.keys())].copy()
df["target"] = df["loan_status"].map(mapa_statusu)

# 4. Usunięcie niekompletnych wierszy
df = df.dropna()

# 5. Nadpisanie istniejącego pliku CSV
df.to_csv(sciezka_wyjsciowa, index=False)

print("Nadpisano:", sciezka_wyjsciowa)
print("Rozmiar:", df.shape)
print(df["target"].value_counts())
