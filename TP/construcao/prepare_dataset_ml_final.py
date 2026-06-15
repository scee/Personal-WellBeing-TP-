
"""
prepare_dataset_ml_final.py

Objetivo:
- Preparar a versão final do dataset para algoritmos de Aprendizagem Não-Supervisionada.
- Aplicar tratamento semântico aos valores em falta:

Grupo A: variáveis de sessão de sono
    -> preencher com 0

Grupo B: variáveis meteorológicas
    -> preencher com mediana

Grupo C: variáveis subjetivas/contextuais com muitos missing
    -> remover

Restantes variáveis numéricas
    -> preencher com mediana

Restantes variáveis categóricas
    -> preencher com moda

Output:
- dataset_ml_final.xlsx
- dataset_ml_final.csv
- relatorio_preprocessamento_ml.txt

Como usar:
1) Ajusta INPUT_FILE para o ficheiro limpo mais recente.
2) Corre:
   python prepare_dataset_ml_final.py

Dependências:
   pip install pandas openpyxl
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURAÇÃO
# ============================================================

INPUT_FILE = "limpeza_resultados_patched/dataset_expanddido_final_limpo.xlsx"

OUTPUT_DIR = Path("ml_final")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_XLSX = OUTPUT_DIR / "dataset_ml_final(expandido).xlsx"
OUTPUT_CSV = OUTPUT_DIR / "dataset_ml_final(expandido).csv"
REPORT_FILE = OUTPUT_DIR / "relatorio_preprocessamento_ml.txt"


# ============================================================
# GRUPOS DE TRATAMENTO
# ============================================================

DROP_COLS = [
    "weather_location",
    "context_mood_start_day",
    "context_mood_end_day",
    "context_stress_episode_day",
]

SLEEP_SESSION_PREFIXES = [
    "sleep_session_",
]

WEATHER_PREFIXES = [
    "Temp_",
    "Humidity_",
    "Pressure_",
    "Cloudiness_",
    "WindSpeed_",
    "WindGust_",
    "Rain_",
    "Solar_",
    "UV_",
]

WEATHER_COMPACT_COLS = [
    "weather_temperature_avg_c",
    "weather_humidity_avg_pct",
    "weather_pressure_avg_hpa",
    "weather_cloudiness_avg_pct",
    "weather_wind_speed_avg_ms",
    "weather_wind_gust_ms",
    "weather_rain_total_mm",
    "weather_solar_radiation_avg_wm2",
    "weather_uv_index_avg",
]


# ============================================================
# FUNÇÕES
# ============================================================

def load_dataset(path):
    path = Path(path)

    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    raise ValueError("Formato não suportado. Usa .xlsx ou .csv")


def get_cols_by_prefix(df, prefixes):
    cols = []
    for c in df.columns:
        for prefix in prefixes:
            if str(c).startswith(prefix):
                cols.append(c)
                break
    return cols


def fill_numeric_with_median(df, cols):
    filled_info = {}

    for col in cols:
        if col not in df.columns:
            continue

        missing_before = int(df[col].isna().sum())

        if missing_before == 0:
            continue

        numeric = pd.to_numeric(df[col], errors="coerce")
        median = numeric.median()

        # Se a coluna for toda NaN, a mediana será NaN.
        # Nesse caso, usar 0 como fallback seguro.
        if pd.isna(median):
            median = 0

        df[col] = numeric.fillna(median)

        missing_after = int(df[col].isna().sum())
        filled_info[col] = {
            "missing_before": missing_before,
            "missing_after": missing_after,
            "strategy": "median",
            "value_used": median,
        }

    return df, filled_info


def fill_categorical_with_mode(df, cols):
    filled_info = {}

    for col in cols:
        if col not in df.columns:
            continue

        missing_before = int(df[col].isna().sum())

        if missing_before == 0:
            continue

        mode = df[col].mode(dropna=True)

        if len(mode) > 0:
            value = mode.iloc[0]
        else:
            value = "unknown"

        df[col] = df[col].fillna(value)

        missing_after = int(df[col].isna().sum())
        filled_info[col] = {
            "missing_before": missing_before,
            "missing_after": missing_after,
            "strategy": "mode",
            "value_used": value,
        }

    return df, filled_info


def preprocess_for_ml(df):
    original_shape = df.shape
    original_missing = int(df.isna().sum().sum())

    log = []
    log.append("RELATÓRIO DE PRÉ-PROCESSAMENTO FINAL PARA ML")
    log.append("=" * 70)
    log.append("")
    log.append(f"Linhas iniciais: {original_shape[0]}")
    log.append(f"Colunas iniciais: {original_shape[1]}")
    log.append(f"Missing values iniciais: {original_missing}")
    log.append("")

    processed = df.copy()

    # --------------------------------------------------------
    # 1. Remover colunas subjetivas/contextuais
    # --------------------------------------------------------
    existing_drop_cols = [c for c in DROP_COLS if c in processed.columns]
    processed = processed.drop(columns=existing_drop_cols, errors="ignore")

    log.append("1. Remoção de colunas subjetivas/contextuais")
    log.append(f"Colunas removidas: {len(existing_drop_cols)}")
    if existing_drop_cols:
        log.append(", ".join(existing_drop_cols))
    log.append("")

    # --------------------------------------------------------
    # 2. Sleep session -> fillna(0)
    # --------------------------------------------------------
    sleep_session_cols = get_cols_by_prefix(processed, SLEEP_SESSION_PREFIXES)

    sleep_filled = {}

    for col in sleep_session_cols:
        missing_before = int(processed[col].isna().sum())

        if missing_before == 0:
            continue

        processed[col] = pd.to_numeric(processed[col], errors="coerce").fillna(0)

        missing_after = int(processed[col].isna().sum())
        sleep_filled[col] = {
            "missing_before": missing_before,
            "missing_after": missing_after,
            "strategy": "zero",
            "value_used": 0,
        }

    log.append("2. Tratamento de variáveis de sessão de sono")
    log.append("Estratégia: preencher valores em falta com 0")
    log.append(f"Colunas tratadas: {len(sleep_filled)}")
    for col, info in sleep_filled.items():
        log.append(f"- {col}: {info['missing_before']} -> {info['missing_after']}")
    log.append("")

    # --------------------------------------------------------
    # 3. Weather -> mediana
    # --------------------------------------------------------
    weather_cols = get_cols_by_prefix(processed, WEATHER_PREFIXES)
    weather_cols += [c for c in WEATHER_COMPACT_COLS if c in processed.columns]
    weather_cols = list(dict.fromkeys(weather_cols))

    processed, weather_filled = fill_numeric_with_median(processed, weather_cols)

    log.append("3. Tratamento de variáveis meteorológicas")
    log.append("Estratégia: preencher valores em falta com mediana")
    log.append(f"Colunas tratadas: {len(weather_filled)}")
    for col, info in weather_filled.items():
        log.append(
            f"- {col}: {info['missing_before']} -> {info['missing_after']} "
            f"(mediana={info['value_used']})"
        )
    log.append("")

    # --------------------------------------------------------
    # 4. Restantes variáveis numéricas -> mediana
    # --------------------------------------------------------
    numeric_cols = processed.select_dtypes(include=[np.number]).columns.tolist()

    # Excluir colunas já tratadas
    already_treated = set(sleep_session_cols + weather_cols)
    numeric_remaining = [c for c in numeric_cols if c not in already_treated]

    processed, numeric_filled = fill_numeric_with_median(processed, numeric_remaining)

    log.append("4. Tratamento das restantes variáveis numéricas")
    log.append("Estratégia: preencher valores em falta com mediana")
    log.append(f"Colunas tratadas: {len(numeric_filled)}")
    for col, info in numeric_filled.items():
        log.append(
            f"- {col}: {info['missing_before']} -> {info['missing_after']} "
            f"(mediana={info['value_used']})"
        )
    log.append("")

    # --------------------------------------------------------
    # 5. Restantes variáveis categóricas -> moda
    # --------------------------------------------------------
    categorical_cols = processed.select_dtypes(exclude=[np.number]).columns.tolist()

    # Não alterar timestamp/date se não tiverem missing, mas se tiverem, moda é fallback
    processed, categorical_filled = fill_categorical_with_mode(processed, categorical_cols)

    log.append("5. Tratamento das variáveis categóricas/restantes")
    log.append("Estratégia: preencher valores em falta com moda")
    log.append(f"Colunas tratadas: {len(categorical_filled)}")
    for col, info in categorical_filled.items():
        log.append(
            f"- {col}: {info['missing_before']} -> {info['missing_after']} "
            f"(moda={info['value_used']})"
        )
    log.append("")

    # --------------------------------------------------------
    # 6. Verificação final
    # --------------------------------------------------------
    final_missing = int(processed.isna().sum().sum())
    final_shape = processed.shape

    log.append("RESUMO FINAL")
    log.append("=" * 70)
    log.append(f"Linhas finais: {final_shape[0]}")
    log.append(f"Colunas finais: {final_shape[1]}")
    log.append(f"Colunas removidas: {original_shape[1] - final_shape[1]}")
    log.append(f"Missing values finais: {final_missing}")

    if final_missing == 0:
        log.append("Estado: OK — dataset sem valores em falta.")
    else:
        log.append("Estado: ATENÇÃO — ainda existem valores em falta.")

    return processed, "\n".join(log)


# ============================================================
# MAIN
# ============================================================

def main():
    print("[INFO] A ler dataset...")
    df = load_dataset(INPUT_FILE)

    print(f"[INFO] Dataset inicial: {df.shape[0]} linhas x {df.shape[1]} colunas")
    print(f"[INFO] Missing iniciais: {int(df.isna().sum().sum())}")

    processed, report = preprocess_for_ml(df)

    print("[INFO] A guardar outputs...")
    processed.to_excel(OUTPUT_XLSX, index=False)
    processed.to_csv(OUTPUT_CSV, index=False)
    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\n=== CONCLUÍDO ===")
    print(f"Dataset ML final Excel: {OUTPUT_XLSX}")
    print(f"Dataset ML final CSV: {OUTPUT_CSV}")
    print(f"Relatório: {REPORT_FILE}")
    print("")
    print(report)


if __name__ == "__main__":
    main()
