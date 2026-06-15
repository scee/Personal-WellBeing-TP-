
"""
prepare_dataset_ml_final_with_context.py

Objetivo:
- Reintroduzir/preencher os dados de contexto/mood/stress no dataset.
- Depois aplicar tratamento final de missing values para Machine Learning.

Tratamento:
1) context_mood_start_day, context_stress_episode_day, context_mood_end_day
   -> preenchidos a partir do ficheiro de contexto original.

2) sleep_session_*
   -> fillna(0), porque fora de uma sessão de sono significa ausência desse evento.

3) weather_*, Temp_*, Humidity_*, Wind*, Rain*, Solar*, UV*, etc.
   -> mediana.

4) restantes variáveis numéricas
   -> mediana.

5) restantes variáveis categóricas
   -> moda.

Output:
- ml_final_context/dataset_ml_final_context.xlsx
- ml_final_context/dataset_ml_final_context.csv
- ml_final_context/contexto_extraido.csv
- ml_final_context/relatorio_preprocessamento_ml_context.txt

Como usar:
1) Ajusta INPUT_DATASET para o dataset mais recente.
2) Ajusta CONTEXT_FILE para o ficheiro de contexto.
3) Corre:
   python prepare_dataset_ml_final_with_context.py

Dependências:
   pip install pandas openpyxl
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURAÇÃO
# ============================================================

INPUT_DATASET = "limpeza_resultados_patched/dataset_expanddido_final_limpo.xlsx"
CONTEXT_FILE = "data/AA2_TP2_Dataset_Contexto1_Dados_30Abr-14Mai2026.xlsx"

OUTPUT_DIR = Path("ml_final_context")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_XLSX = OUTPUT_DIR / "dataset_ml_final_context.xlsx"
OUTPUT_CSV = OUTPUT_DIR / "dataset_ml_final_context.csv"
OUTPUT_CONTEXT_PARSED = OUTPUT_DIR / "contexto_extraido.csv"
REPORT_FILE = OUTPUT_DIR / "relatorio_preprocessamento_ml_context.txt"


# ============================================================
# GRUPOS
# ============================================================

CONTEXT_COLS = [
    "context_mood_start_day",
    "context_stress_episode_day",
    "context_mood_end_day",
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
# HELPERS
# ============================================================

def load_dataset(path):
    path = Path(path)

    if path.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    raise ValueError("Formato não suportado. Usa .xlsx ou .csv")


def normalize_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def to_number(value):
    return pd.to_numeric(value, errors="coerce")


def get_cols_by_prefix(df, prefixes):
    cols = []
    for c in df.columns:
        for prefix in prefixes:
            if str(c).startswith(prefix):
                cols.append(c)
                break
    return cols


def safe_mode(series):
    mode = series.mode(dropna=True)
    if len(mode) > 0:
        return mode.iloc[0]
    return "unknown"


# ============================================================
# PARSER DO CONTEXTO
# ============================================================

def parse_context_file(path):
    """
    O ficheiro de contexto tem estrutura visual:

    Dia X
    Data
    Pergunta 1 -> resposta mood início do dia
    Pergunta 2 -> episódio de stress
    Pergunta 3 -> mood início da noite

    As respostas estão na última coluna.
    """
    raw = pd.read_excel(path, sheet_name=0, header=None)

    records = []

    current_day = None
    current_date = None

    for i in range(len(raw)):
        row = raw.iloc[i]
        values = row.tolist()

        # Dia aparece normalmente na coluna 1 como "Dia 1"
        for value in values:
            txt = normalize_text(value)
            if txt.startswith("dia "):
                try:
                    current_day = int(txt.replace("dia", "").strip())
                except Exception:
                    pass

        # Data aparece normalmente na coluna 1
        possible_dates = []
        for value in values:
            parsed = pd.to_datetime(value, errors="coerce")
            if pd.notna(parsed):
                # Evitar confundir números 1,2,3,4 como datas
                if parsed.year >= 2020:
                    possible_dates.append(parsed.date())

        if possible_dates:
            current_date = possible_dates[0]

        # Pergunta número costuma estar em alguma coluna
        question_num = None
        for value in values:
            num = to_number(value)
            if pd.notna(num) and int(num) in [1, 2, 3] and float(num).is_integer():
                question_num = int(num)
                break

        # Resposta costuma estar na última coluna
        answer = values[-1] if len(values) > 0 else np.nan
        answer_num = to_number(answer)

        if current_day is None or current_date is None:
            continue

        if question_num in [1, 2, 3] and pd.notna(answer_num):
            records.append({
                "Dia_Sessao": current_day,
                "date": current_date,
                "question": question_num,
                "answer": int(answer_num),
            })

    long_df = pd.DataFrame(records)

    if long_df.empty:
        raise RuntimeError("Não consegui extrair dados de contexto.")

    # Pivot: uma linha por dia
    wide = long_df.pivot_table(
        index=["Dia_Sessao", "date"],
        columns="question",
        values="answer",
        aggfunc="first"
    ).reset_index()

    wide = wide.rename(columns={
        1: "context_mood_start_day",
        2: "context_stress_episode_day",
        3: "context_mood_end_day",
    })

    for col in CONTEXT_COLS:
        if col not in wide.columns:
            wide[col] = np.nan

    wide = wide[["Dia_Sessao", "date"] + CONTEXT_COLS]

    return wide


def apply_context_to_dataset(df, context_df):
    dataset = df.copy()

    if "Dia_Sessao" not in dataset.columns:
        raise RuntimeError("Dataset precisa da coluna Dia_Sessao.")

    dataset["Dia_Sessao"] = pd.to_numeric(dataset["Dia_Sessao"], errors="coerce").astype("Int64")
    context_df["Dia_Sessao"] = pd.to_numeric(context_df["Dia_Sessao"], errors="coerce").astype("Int64")

    # Remover versões antigas para evitar conflitos
    for col in CONTEXT_COLS:
        if col in dataset.columns:
            dataset = dataset.drop(columns=[col])

    dataset = dataset.merge(
        context_df[["Dia_Sessao"] + CONTEXT_COLS],
        on="Dia_Sessao",
        how="left"
    )

    return dataset


# ============================================================
# IMPUTAÇÃO
# ============================================================

def fill_numeric_with_median(df, cols):
    info = {}

    for col in cols:
        if col not in df.columns:
            continue

        before = int(df[col].isna().sum())
        if before == 0:
            continue

        numeric = pd.to_numeric(df[col], errors="coerce")
        median = numeric.median()

        if pd.isna(median):
            median = 0

        df[col] = numeric.fillna(median)

        after = int(df[col].isna().sum())
        info[col] = {
            "missing_before": before,
            "missing_after": after,
            "strategy": "median",
            "value_used": median,
        }

    return df, info


def fill_numeric_with_mode(df, cols):
    info = {}

    for col in cols:
        if col not in df.columns:
            continue

        before = int(df[col].isna().sum())
        if before == 0:
            continue

        numeric = pd.to_numeric(df[col], errors="coerce")
        mode = numeric.mode(dropna=True)

        if len(mode) > 0:
            value = mode.iloc[0]
        else:
            value = numeric.median()

        if pd.isna(value):
            value = 0

        df[col] = numeric.fillna(value)

        after = int(df[col].isna().sum())
        info[col] = {
            "missing_before": before,
            "missing_after": after,
            "strategy": "mode",
            "value_used": value,
        }

    return df, info


def fill_categorical_with_mode(df, cols):
    info = {}

    for col in cols:
        if col not in df.columns:
            continue

        before = int(df[col].isna().sum())
        if before == 0:
            continue

        value = safe_mode(df[col])
        df[col] = df[col].fillna(value)

        after = int(df[col].isna().sum())
        info[col] = {
            "missing_before": before,
            "missing_after": after,
            "strategy": "mode",
            "value_used": value,
        }

    return df, info


def preprocess_for_ml(df):
    original_shape = df.shape
    original_missing = int(df.isna().sum().sum())

    log = []
    log.append("RELATÓRIO DE PRÉ-PROCESSAMENTO FINAL PARA ML COM CONTEXTO")
    log.append("=" * 80)
    log.append("")
    log.append(f"Linhas iniciais: {original_shape[0]}")
    log.append(f"Colunas iniciais: {original_shape[1]}")
    log.append(f"Missing iniciais: {original_missing}")
    log.append("")

    processed = df.copy()

    # --------------------------------------------------------
    # 1. Contexto -> moda
    # --------------------------------------------------------
    processed, context_filled = fill_numeric_with_mode(processed, CONTEXT_COLS)

    log.append("1. Tratamento das variáveis de contexto")
    log.append("Estratégia: preencher valores em falta com moda")
    log.append(f"Colunas tratadas: {len(context_filled)}")
    for col, item in context_filled.items():
        log.append(
            f"- {col}: {item['missing_before']} -> {item['missing_after']} "
            f"(moda={item['value_used']})"
        )
    log.append("")

    # --------------------------------------------------------
    # 2. Sleep session -> 0
    # --------------------------------------------------------
    sleep_cols = get_cols_by_prefix(processed, SLEEP_SESSION_PREFIXES)
    sleep_filled = {}

    for col in sleep_cols:
        before = int(processed[col].isna().sum())
        if before == 0:
            continue

        processed[col] = pd.to_numeric(processed[col], errors="coerce").fillna(0)

        after = int(processed[col].isna().sum())
        sleep_filled[col] = {
            "missing_before": before,
            "missing_after": after,
            "strategy": "zero",
            "value_used": 0,
        }

    log.append("2. Tratamento das variáveis de sessão de sono")
    log.append("Estratégia: preencher valores em falta com 0")
    log.append(f"Colunas tratadas: {len(sleep_filled)}")
    for col, item in sleep_filled.items():
        log.append(f"- {col}: {item['missing_before']} -> {item['missing_after']}")
    log.append("")

    # --------------------------------------------------------
    # 3. Weather -> mediana
    # --------------------------------------------------------
    weather_cols = get_cols_by_prefix(processed, WEATHER_PREFIXES)
    weather_cols += [c for c in WEATHER_COMPACT_COLS if c in processed.columns]
    weather_cols = list(dict.fromkeys(weather_cols))

    processed, weather_filled = fill_numeric_with_median(processed, weather_cols)

    log.append("3. Tratamento das variáveis meteorológicas")
    log.append("Estratégia: preencher valores em falta com mediana")
    log.append(f"Colunas tratadas: {len(weather_filled)}")
    for col, item in weather_filled.items():
        log.append(
            f"- {col}: {item['missing_before']} -> {item['missing_after']} "
            f"(mediana={item['value_used']})"
        )
    log.append("")

    # --------------------------------------------------------
    # 4. Restantes numéricas -> mediana
    # --------------------------------------------------------
    already = set(CONTEXT_COLS + sleep_cols + weather_cols)
    numeric_cols = processed.select_dtypes(include=[np.number]).columns.tolist()
    numeric_remaining = [c for c in numeric_cols if c not in already]

    processed, numeric_filled = fill_numeric_with_median(processed, numeric_remaining)

    log.append("4. Tratamento das restantes variáveis numéricas")
    log.append("Estratégia: preencher valores em falta com mediana")
    log.append(f"Colunas tratadas: {len(numeric_filled)}")
    for col, item in numeric_filled.items():
        log.append(
            f"- {col}: {item['missing_before']} -> {item['missing_after']} "
            f"(mediana={item['value_used']})"
        )
    log.append("")

    # --------------------------------------------------------
    # 5. Categóricas -> moda
    # --------------------------------------------------------
    categorical_cols = processed.select_dtypes(exclude=[np.number]).columns.tolist()

    processed, categorical_filled = fill_categorical_with_mode(processed, categorical_cols)

    log.append("5. Tratamento das variáveis categóricas/restantes")
    log.append("Estratégia: preencher valores em falta com moda")
    log.append(f"Colunas tratadas: {len(categorical_filled)}")
    for col, item in categorical_filled.items():
        log.append(
            f"- {col}: {item['missing_before']} -> {item['missing_after']} "
            f"(moda={item['value_used']})"
        )
    log.append("")

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------
    final_missing = int(processed.isna().sum().sum())
    final_shape = processed.shape

    log.append("RESUMO FINAL")
    log.append("=" * 80)
    log.append(f"Linhas finais: {final_shape[0]}")
    log.append(f"Colunas finais: {final_shape[1]}")
    log.append(f"Missing finais: {final_missing}")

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
    df = load_dataset(INPUT_DATASET)

    print("[INFO] A extrair contexto...")
    context = parse_context_file(CONTEXT_FILE)
    context.to_csv(OUTPUT_CONTEXT_PARSED, index=False)

    print("[INFO] A aplicar contexto ao dataset...")
    df = apply_context_to_dataset(df, context)

    print(f"[INFO] Dataset após contexto: {df.shape[0]} linhas x {df.shape[1]} colunas")
    print(f"[INFO] Missing antes do preprocessamento: {int(df.isna().sum().sum())}")

    processed, report = preprocess_for_ml(df)

    print("[INFO] A guardar outputs...")
    processed.to_excel(OUTPUT_XLSX, index=False)
    processed.to_csv(OUTPUT_CSV, index=False)
    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\n=== CONCLUÍDO ===")
    print(f"Contexto extraído: {OUTPUT_CONTEXT_PARSED}")
    print(f"Dataset ML final Excel: {OUTPUT_XLSX}")
    print(f"Dataset ML final CSV: {OUTPUT_CSV}")
    print(f"Relatório: {REPORT_FILE}")
    print("")
    print(report)


if __name__ == "__main__":
    main()
