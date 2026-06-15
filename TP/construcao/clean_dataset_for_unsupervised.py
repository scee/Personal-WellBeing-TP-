
"""
clean_dataset_for_unsupervised.py

Objetivo:
- Converter dataset Excel para CSV.
- Analisar valores em falta.
- Remover colunas inúteis para Machine Learning.
- Imputar valores em falta restantes.
- Gerar versão limpa para Aprendizagem Automática Não-Supervisionada.

Como usar:
1) Colocar este script na mesma pasta dos datasets.
2) Ajustar INPUT_FILE para o nome do ficheiro que queres limpar.
3) Correr:
   python clean_dataset_for_unsupervised.py

Dependências:
   pip install pandas openpyxl scikit-learn
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer


# ============================================================
# CONFIGURAÇÃO
# ============================================================

INPUT_FILE = "ml_final_context/dataset_ml_final_context.xlsx"   # muda aqui se quiseres outro ficheiro
SHEET_NAME = 0                                          # 0 = primeira folha
MISSING_THRESHOLD = 0.95                                # remover colunas com mais de 95% missing

OUTPUT_DIR = Path("limpeza_resultados_patched")
OUTPUT_DIR.mkdir(exist_ok=True)

BASE_NAME = Path(INPUT_FILE).stem

RAW_CSV_OUTPUT = OUTPUT_DIR / f"{BASE_NAME}_convertido.csv"
CLEAN_CSV_OUTPUT = OUTPUT_DIR / f"{BASE_NAME}_limpo.csv"
CLEAN_XLSX_OUTPUT = OUTPUT_DIR / f"{BASE_NAME}_limpo.xlsx"
MISSING_REPORT_OUTPUT = OUTPUT_DIR / f"{BASE_NAME}_relatorio_missing.csv"
CLEANING_REPORT_OUTPUT = OUTPUT_DIR / f"{BASE_NAME}_relatorio_limpeza.txt"


# ============================================================
# LEITURA
# ============================================================

def load_dataset(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Ficheiro não encontrado: {path}")

    if path.suffix.lower() in [".xlsx", ".xls"]:
        print(f"[INFO] A ler Excel: {path}")
        df = pd.read_excel(path, sheet_name=SHEET_NAME)
    elif path.suffix.lower() == ".csv":
        print(f"[INFO] A ler CSV: {path}")
        df = pd.read_csv(path)
    else:
        raise ValueError("Formato não suportado. Usa .xlsx, .xls ou .csv")

    return df


# ============================================================
# RELATÓRIO DE MISSING VALUES
# ============================================================

def build_missing_report(df):
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df)) * 100

    report = pd.DataFrame({
        "coluna": df.columns,
        "missing_count": missing_count.values,
        "missing_pct": missing_pct.values,
        "non_missing_count": (len(df) - missing_count).values,
        "dtype": [str(df[c].dtype) for c in df.columns]
    })

    report = report.sort_values("missing_pct", ascending=False)
    return report


# ============================================================
# LIMPEZA
# ============================================================

def clean_dataset(df):
    original_rows, original_cols = df.shape

    log = []
    log.append("RELATÓRIO DE LIMPEZA DO DATASET")
    log.append("=" * 60)
    log.append(f"Linhas iniciais: {original_rows}")
    log.append(f"Colunas iniciais: {original_cols}")
    log.append("")

    cleaned = df.copy()

    # --------------------------------------------------------
    # 1. Remover colunas 100% vazias
    # --------------------------------------------------------
    cols_before = cleaned.shape[1]
    empty_cols = cleaned.columns[cleaned.isna().all()].tolist()
    cleaned = cleaned.drop(columns=empty_cols)
    cols_after = cleaned.shape[1]

    log.append("1. Remoção de colunas 100% vazias")
    log.append(f"Colunas removidas: {len(empty_cols)}")
    if empty_cols:
        log.append(", ".join(empty_cols[:50]))
        if len(empty_cols) > 50:
            log.append(f"... + {len(empty_cols) - 50} colunas")
    log.append("")

    # --------------------------------------------------------
    # 2. Remover colunas com missing acima do threshold
    # --------------------------------------------------------
    missing_ratio = cleaned.isna().mean()
    high_missing_cols = missing_ratio[missing_ratio > MISSING_THRESHOLD].index.tolist()
    cleaned = cleaned.drop(columns=high_missing_cols)

    log.append(f"2. Remoção de colunas com mais de {MISSING_THRESHOLD*100:.0f}% missing")
    log.append(f"Colunas removidas: {len(high_missing_cols)}")
    if high_missing_cols:
        log.append(", ".join(high_missing_cols[:50]))
        if len(high_missing_cols) > 50:
            log.append(f"... + {len(high_missing_cols) - 50} colunas")
    log.append("")

    # --------------------------------------------------------
    # 3. Remover colunas duplicadas
    # --------------------------------------------------------
    before_dup = cleaned.shape[1]
    duplicated_mask = cleaned.T.duplicated()
    duplicated_cols = cleaned.columns[duplicated_mask].tolist()
    cleaned = cleaned.loc[:, ~duplicated_mask]
    after_dup = cleaned.shape[1]

    log.append("3. Remoção de colunas duplicadas")
    log.append(f"Colunas removidas: {before_dup - after_dup}")
    if duplicated_cols:
        log.append(", ".join(duplicated_cols[:50]))
        if len(duplicated_cols) > 50:
            log.append(f"... + {len(duplicated_cols) - 50} colunas")
    log.append("")

    # --------------------------------------------------------
    # 4. Separar colunas identificadoras, categóricas e numéricas
    # --------------------------------------------------------
    id_like_cols = []
    for c in cleaned.columns:
        name = c.lower()
        if (
            "id" in name
            or name in ["timestamp", "date", "dia_sessao", "sleep_stage"]
            or "time" in name
        ):
            id_like_cols.append(c)

    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = cleaned.select_dtypes(exclude=[np.number]).columns.tolist()

    # Não imputar identificadores como se fossem features numéricas
    numeric_feature_cols = [c for c in numeric_cols if c not in id_like_cols]
    categorical_feature_cols = [c for c in categorical_cols if c not in id_like_cols]

    # --------------------------------------------------------
    # 5. Remover colunas numéricas com variância zero
    # --------------------------------------------------------
    zero_variance_cols = []
    for c in numeric_feature_cols:
        if cleaned[c].nunique(dropna=True) <= 1:
            zero_variance_cols.append(c)

    cleaned = cleaned.drop(columns=zero_variance_cols)
    numeric_feature_cols = [c for c in numeric_feature_cols if c not in zero_variance_cols]

    log.append("4. Remoção de colunas numéricas sem variabilidade")
    log.append(f"Colunas removidas: {len(zero_variance_cols)}")
    if zero_variance_cols:
        log.append(", ".join(zero_variance_cols[:50]))
        if len(zero_variance_cols) > 50:
            log.append(f"... + {len(zero_variance_cols) - 50} colunas")
    log.append("")

    # --------------------------------------------------------
    # 6. Imputação de valores em falta
    # --------------------------------------------------------
    numeric_cols_after = cleaned.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols_after = cleaned.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_cols_to_impute = [c for c in numeric_cols_after if c not in id_like_cols]
    categorical_cols_to_impute = [c for c in categorical_cols_after if c not in id_like_cols]

    if numeric_cols_to_impute:
        num_imputer = SimpleImputer(strategy="median")
        cleaned[numeric_cols_to_impute] = num_imputer.fit_transform(cleaned[numeric_cols_to_impute])

    if categorical_cols_to_impute:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        cleaned[categorical_cols_to_impute] = cat_imputer.fit_transform(cleaned[categorical_cols_to_impute])

    remaining_missing = int(cleaned.isna().sum().sum())

    log.append("5. Imputação de valores em falta")
    log.append("Variáveis numéricas: mediana")
    log.append("Variáveis categóricas: moda")
    log.append(f"Valores em falta restantes: {remaining_missing}")
    log.append("")

    # --------------------------------------------------------
    # 7. Resumo final
    # --------------------------------------------------------
    final_rows, final_cols = cleaned.shape

    log.append("RESUMO FINAL")
    log.append("=" * 60)
    log.append(f"Linhas finais: {final_rows}")
    log.append(f"Colunas finais: {final_cols}")
    log.append(f"Colunas removidas no total: {original_cols - final_cols}")
    log.append(f"Percentagem de redução de colunas: {((original_cols - final_cols) / original_cols) * 100:.2f}%")

    return cleaned, "\n".join(log)


# ============================================================
# MAIN
# ============================================================

def main():
    df = load_dataset(INPUT_FILE)

    print("\n=== DATASET ORIGINAL ===")
    print(f"Linhas: {df.shape[0]}")
    print(f"Colunas: {df.shape[1]}")

    # Converter para CSV bruto
    df.to_csv(RAW_CSV_OUTPUT, index=False)
    print(f"[OK] CSV convertido guardado em: {RAW_CSV_OUTPUT}")

    # Relatório missing antes da limpeza
    missing_report = build_missing_report(df)
    missing_report.to_csv(MISSING_REPORT_OUTPUT, index=False)
    print(f"[OK] Relatório de missing guardado em: {MISSING_REPORT_OUTPUT}")

    # Limpeza
    cleaned, cleaning_log = clean_dataset(df)

    print("\n=== DATASET LIMPO ===")
    print(f"Linhas: {cleaned.shape[0]}")
    print(f"Colunas: {cleaned.shape[1]}")

    # Guardar resultados
    cleaned.to_csv(CLEAN_CSV_OUTPUT, index=False)
    cleaned.to_excel(CLEAN_XLSX_OUTPUT, index=False)

    with open(CLEANING_REPORT_OUTPUT, "w", encoding="utf-8") as f:
        f.write(cleaning_log)

    print(f"[OK] Dataset limpo CSV: {CLEAN_CSV_OUTPUT}")
    print(f"[OK] Dataset limpo Excel: {CLEAN_XLSX_OUTPUT}")
    print(f"[OK] Relatório de limpeza: {CLEANING_REPORT_OUTPUT}")

    print("\n" + cleaning_log)


if __name__ == "__main__":
    main()
