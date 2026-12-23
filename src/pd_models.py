from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler




data_dir = Path(__file__).resolve().parent.parent / "data"

train_df = pd.read_csv(data_dir / "train_2012_2014.csv", low_memory=False)
val_df = pd.read_csv(data_dir / "val_2015_h1.csv", low_memory=False)

NUM_FEATURES = [
    "loan_amnt",
    "int_rate",
    "annual_inc",
    "dti",
    "fico_range_low",
    "emp_length",
    "revol_util",
    "open_acc",
    "pub_rec",
    "inq_last_6mths",
    "total_acc",
]

CAT_FEATURES = [
    "grade",
    "home_ownership",
    "verification_status",
    "purpose",
]

X_train = train_df[NUM_FEATURES + CAT_FEATURES].copy()
y_train = train_df["target"].copy()

X_val = val_df[NUM_FEATURES + CAT_FEATURES].copy()
y_val = val_df["target"].copy()

print("X_train:", X_train.shape, "| y_train:", y_train.shape)
print("X_val:  ", X_val.shape, "| y_val:  ", y_val.shape)

# Zapis do folderu data/
#X_train.to_csv(data_dir / "X_train.csv", index=False)
#y_train.to_csv(data_dir / "y_train.csv", index=False)
#X_val.to_csv(data_dir / "X_val.csv", index=False)
#y_val.to_csv(data_dir / "y_val.csv", index=False)

# 1. Logarytm dochodu (zmniejsza skośność rozkładu pod regresję logistyczną)
X_train["annual_inc"] = np.log1p(X_train["annual_inc"].clip(lower=0))
X_val["annual_inc"] = np.log1p(X_val["annual_inc"].clip(lower=0))


# 2. Progi przycinania (99. percentyl) liczone WYŁĄCZNIE na X_train
for col in ["revol_util", "dti"]:
    p99 = float(X_train[col].quantile(0.99))
    X_train[col] = X_train[col].clip(0.0, p99)
    X_val[col] = X_val[col].clip(0.0, p99)
    print(f"Przycięto {col} do [0.0, {p99:.2f}]")

# 3. Preprocessing: skalowanie liczb + One-Hot dla kategorii
# czyli dla kazdej kolumny liczymy średnią i std i zamieniamy liczby na
#ilosc odchylen od sredniej tzn jak srednia wyjdzie 10000 dla zarobkow
#i std 5000 to jak ktos zarabia 20000 to zamieni sie na 2 (2 std od sredniej)

#kategorie słowne typu posiadanie domu: OWN, Rent, mortgage na 0 i 1 (jesli kategoria ma n opcji do wyboru to
#tworzy n-1 kolumn bo model się domysla że jak gość ani nie ownuje ani nie rentuje domu to musi mortgage
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CAT_FEATURES),
    ]
)

# 4. Pipeline = najpierw preprocessor, potem Regresja Logistyczna
logit_model = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ]
)
logit_model.fit(X_train, y_train)
pd_val_logit = logit_model.predict_proba(X_val)[:, 1]

# 5. Podstawowe metryki ryzyka kredytowego
auc = roc_auc_score(y_val, pd_val_logit)
gini = 2 * auc - 1
fpr, tpr, _ = roc_curve(y_val, pd_val_logit)
ks = float((tpr - fpr).max())
brier = brier_score_loss(y_val, pd_val_logit)
#chuj wie o co chodzi tu bo jeszcze nie wczytywalem sie jakos ale chyba po prostu jakies wspolczynniki kredytowe
print("\n=== Regresja Logistyczna (Val 2015_h1) ===")
print(f"ROC AUC:     {auc:.4f}")
print(f"Gini:        {gini:.4f}")
print(f"KS:          {ks:.4f}")
print(f"Brier Score: {brier:.4f}")
print(f"Średnie PD:  {pd_val_logit.mean():.4f} | Rzeczywisty DR: {y_val.mean():.4f}")

# tu wypisalem wszystkie kolumny po tej transformacji i od razu wszystkie bety które wyliczyła regresja logistyczna
feature_names = logit_model.named_steps["prep"].get_feature_names_out()
coefs = logit_model.named_steps["clf"].coef_[0]
print("Liczba kolumn po transformacji:", len(feature_names))
for name, beta in zip(feature_names, coefs):
    print(f"{name:35s} : {beta:+.4f}")