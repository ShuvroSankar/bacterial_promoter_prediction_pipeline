"""Build hybprom_train.csv (sequence,label) from Data_1, exactly as the notebook does.
Run from the repo root:  python analysis/make_training_table.py
"""
import pandas as pd

a = pd.read_excel("Data_1/E.coli.xlsx")
b = pd.read_excel("Data_1/B.subtilis.xlsx")
df = pd.concat([a, b], ignore_index=True)
df["sequence"] = df["seq"].str[:81].str.upper()
df = df[~df["sequence"].str.contains("[^ACGT]", regex=True)].reset_index(drop=True)
df = df.rename(columns={"lable": "label"})[["sequence", "label"]]   # 'lable' is the typo in the source files
df.to_csv("hybprom_train.csv", index=False)
print(df.shape, df["label"].value_counts().to_dict())   # expect (7990, 2) {0: 3995, 1: 3995}
