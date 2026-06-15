import pandas as pd

# ==================================================
# CONFIG
# ==================================================

INPUT_FILE = "scan_total_patch/dataset_AA2_scan_total_corrigido.xlsx"

OUTPUT_FILE_XLSX = "dataset_expanddido_final.xlsx"
OUTPUT_FILE_CSV = "dataset_expanddido_final.csv"

# ==================================================
# LOAD
# ==================================================

df = pd.read_excel(INPUT_FILE)

print(f"Dataset original: {df.shape}")

# ==================================================
# REMOVER COLUNAS
# ==================================================

cols_to_remove = [
    "hrv_low_frequency",
    "hrv_high_frequency",
    "hrv_rmssd",
    "hrv_coverage"
]

existing = [c for c in cols_to_remove if c in df.columns]

df = df.drop(columns=existing)

print("\nColunas removidas:")
for col in existing:
    print(f" - {col}")

print(f"\nNovo tamanho: {df.shape}")

# ==================================================
# GUARDAR
# ==================================================

df.to_excel(OUTPUT_FILE_XLSX, index=False)
df.to_csv(OUTPUT_FILE_CSV, index=False)

print("\n[OK] Guardado:")
print(OUTPUT_FILE_XLSX)
print(OUTPUT_FILE_CSV)