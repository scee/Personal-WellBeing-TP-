import pandas as pd

df = pd.read_excel("dataset_expanddido_final.xlsx")

missing = df.isna().sum().sum()

print("Missing totais:", missing)

print("\nTop 20 colunas com missing:")
print(
    df.isna().sum()
      .sort_values(ascending=False)
      .head(20)
)