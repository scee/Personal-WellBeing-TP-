
"""
patch_fitbit_activity_into_dataset.py

Objetivo:
- Corrigir/preencher melhor as colunas Fitbit que ficaram com muitos missing values:
    steps
    distance
    calories
    body_temp

Problema anterior:
- O build_fitbit_dataset_final.py fazia merge destes dados por timestamp exato/epoch de 30s.
- Muitos ficheiros Fitbit de atividade vêm por minuto/hora/dia.
- Resultado: steps e distance ficaram quase totalmente vazios.

Solução:
- Ler o dataset atual.
- Ler os ficheiros originais Fitbit.
- Agregar steps/distance/calories/body_temp por date + hour.
- Fazer merge por date + hour no dataset atual.
- Atualizar as colunas existentes.
- Exportar novo Excel e CSV.

Como usar:
1) Coloca este script na pasta do projeto.
2) Ajusta os caminhos em CONFIGURAÇÃO se necessário.
3) Corre:
   python patch_fitbit_activity_into_dataset.py

Dependências:
   pip install pandas openpyxl
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURAÇÃO
# ============================================================

# Usa aqui o dataset mais recente, já corrigido com ActionDash + Weather
DATASET_FILE = "data/dataset_AA2_expandido_actiondash_weather_corrigido.xlsx"

# Pasta onde estão os ficheiros originais Fitbit
FITBIT_DATA_DIR = Path("data")

# Nomes parciais dos ficheiros
STEPS_NAME = "steps"
DISTANCE_NAME = "distance"
CALORIES_NAME = "calories"
BODY_TEMP_NAME = "body_temp"

OUTPUT_DIR = Path("fitbit_activity_corrigido")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_XLSX = OUTPUT_DIR / "dataset_AA2_expandido_actiondash_weather_fitbit_corrigido.xlsx"
OUTPUT_CSV = OUTPUT_DIR / "dataset_AA2_expandido_actiondash_weather_fitbit_corrigido.csv"
REPORT_FILE = OUTPUT_DIR / "relatorio_patch_fitbit_activity.txt"

PATCHED_FEATURES_CSV = OUTPUT_DIR / "fitbit_activity_hourly_features.csv"


# ============================================================
# HELPERS
# ============================================================

def find_file(folder, name_contains):
    folder = Path(folder)
    candidates = []

    for p in folder.iterdir():
        if p.is_file() and name_contains.lower() in p.name.lower():
            candidates.append(p)

    if not candidates:
        print(f"[AVISO] Não encontrei ficheiro contendo: {name_contains}")
        return None

    # Evitar apanhar caloriesinHRzone quando se quer calories
    if name_contains.lower() == "calories":
        exact = [p for p in candidates if p.name.lower() == "calories" or p.name.lower() == "calories.csv"]
        if exact:
            return exact[0]

    return sorted(candidates, key=lambda x: len(x.name))[0]


def read_any_table(path):
    if path is None:
        return None

    try:
        return pd.read_csv(path, sep=None, engine="python")
    except Exception:
        try:
            return pd.read_csv(path)
        except Exception as e:
            print(f"[ERRO] Não consegui ler {path}: {e}")
            return None


def parse_datetime(series):
    dt = pd.to_datetime(
        series,
        errors="coerce",
        utc=True,
        format="mixed"
    )
    return dt.dt.tz_convert(None)


def first_existing_col(df, possible_cols):
    if df is None:
        return None

    cols_lower = {str(c).lower().strip(): c for c in df.columns}

    for col in possible_cols:
        key = col.lower().strip()
        if key in cols_lower:
            return cols_lower[key]

    return None


def detect_time_col(df):
    preferred = [
        "timestamp",
        "dateTime",
        "datetime",
        "date_time",
        "time",
        "date"
    ]

    col = first_existing_col(df, preferred)
    if col:
        return col

    for c in df.columns:
        name = str(c).lower()
        if "time" in name or "date" in name:
            return c

    return None


def detect_numeric_value_col(df, forbidden=None):
    forbidden = forbidden or []
    forbidden_lower = [str(f).lower() for f in forbidden if f is not None]

    priority = [
        "value",
        "steps",
        "distance",
        "calories",
        "body_temp",
        "temperature",
        "temp",
        "bpm"
    ]

    for p in priority:
        col = first_existing_col(df, [p])
        if col and str(col).lower() not in forbidden_lower:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > 0:
                return col

    for c in df.columns:
        if str(c).lower() in forbidden_lower:
            continue

        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().sum() > 0:
            return c

    return None


def ensure_date_hour(df):
    df = df.copy()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["date"] = df["timestamp"].dt.date
        df["hour"] = df["timestamp"].dt.hour
    else:
        raise RuntimeError("Dataset precisa da coluna timestamp.")

    return df


# ============================================================
# PREPARAÇÃO DOS DADOS FITBIT
# ============================================================

def prepare_hourly_feature(path, output_name, agg="sum"):
    """
    Lê um ficheiro Fitbit e agrega por date + hour.

    Exemplo:
    timestamp,value
    2026-05-01 10:01:00,5
    2026-05-01 10:02:00,3

    Resultado:
    date=2026-05-01, hour=10, steps=8
    """
    df = read_any_table(path)

    if df is None:
        return None

    print(f"\n[INFO] A preparar {output_name}: {path}")
    print(f"[INFO] Colunas: {list(df.columns)}")

    time_col = detect_time_col(df)
    value_col = first_existing_col(df, [
        output_name,
        "value",
        "steps",
        "distance",
        "calories",
        "body_temp",
        "temperature",
        "temp"
    ])

    if value_col is None:
        value_col = detect_numeric_value_col(df, forbidden=[time_col, "source_file", "data source"])

    if time_col is None or value_col is None:
        print(f"[AVISO] Não consegui detetar time/value para {output_name}. time={time_col}, value={value_col}")
        return None

    out = df[[time_col, value_col]].copy()
    out["timestamp_raw"] = parse_datetime(out[time_col])
    out[output_name] = pd.to_numeric(out[value_col], errors="coerce")

    out = out.dropna(subset=["timestamp_raw"])
    out["date"] = out["timestamp_raw"].dt.date
    out["hour"] = out["timestamp_raw"].dt.hour

    if agg == "mean":
        hourly = out.groupby(["date", "hour"], as_index=False)[output_name].mean()
    elif agg == "max":
        hourly = out.groupby(["date", "hour"], as_index=False)[output_name].max()
    elif agg == "min":
        hourly = out.groupby(["date", "hour"], as_index=False)[output_name].min()
    else:
        hourly = out.groupby(["date", "hour"], as_index=False)[output_name].sum()

    print(f"[INFO] {output_name}: linhas horárias criadas = {len(hourly)}")
    print(f"[INFO] {output_name}: valores não nulos = {hourly[output_name].notna().sum()}")

    return hourly


def combine_hourly_features(features):
    combined = None

    for feature in features:
        if feature is None:
            continue

        if combined is None:
            combined = feature
        else:
            combined = combined.merge(feature, on=["date", "hour"], how="outer")

    return combined


# ============================================================
# APLICAR PATCH AO DATASET
# ============================================================

def patch_dataset(dataset, hourly_features):
    df = ensure_date_hour(dataset)

    if hourly_features is None or hourly_features.empty:
        raise RuntimeError("Não há features horárias para aplicar.")

    # Guardar estado antes
    before_missing = {}
    for col in ["steps", "distance", "calories", "body_temp"]:
        if col in df.columns:
            before_missing[col] = int(df[col].isna().sum())
        else:
            before_missing[col] = len(df)

    # Remover colunas antigas que serão atualizadas para evitar _x/_y
    patch_cols = [c for c in ["steps", "distance", "calories", "body_temp"] if c in hourly_features.columns]

    for col in patch_cols:
        if col in df.columns:
            df = df.drop(columns=[col])

    df = df.merge(hourly_features, on=["date", "hour"], how="left")

    # Para activity por hora, é razoável meter 0 onde não houve registo nessa hora?
    # Aqui deixamos NaN por segurança. A limpeza/imputação pode decidir depois.
    # Se quiseres zeros para steps/distance/calories sem registo, ativa estas linhas:
    # for col in ["steps", "distance", "calories"]:
    #     if col in df.columns:
    #         df[col] = df[col].fillna(0)

    after_missing = {}
    for col in ["steps", "distance", "calories", "body_temp"]:
        if col in df.columns:
            after_missing[col] = int(df[col].isna().sum())
        else:
            after_missing[col] = len(df)

    return df, before_missing, after_missing


# ============================================================
# RELATÓRIO
# ============================================================

def build_report(dataset_before, dataset_after, before_missing, after_missing, hourly_features):
    lines = []
    lines.append("RELATÓRIO PATCH FITBIT ACTIVITY")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Linhas dataset antes: {len(dataset_before)}")
    lines.append(f"Colunas dataset antes: {dataset_before.shape[1]}")
    lines.append(f"Linhas dataset depois: {len(dataset_after)}")
    lines.append(f"Colunas dataset depois: {dataset_after.shape[1]}")
    lines.append("")

    if hourly_features is not None:
        lines.append("Features horárias criadas:")
        lines.append(f"Linhas hourly_features: {len(hourly_features)}")
        lines.append(f"Colunas: {list(hourly_features.columns)}")
        lines.append("")

    lines.append("Missing antes/depois:")
    for col in ["steps", "distance", "calories", "body_temp"]:
        before = before_missing.get(col, len(dataset_before))
        after = after_missing.get(col, len(dataset_after))
        diff = before - after
        lines.append(f"{col}: antes={before} | depois={after} | recuperados={diff}")

    lines.append("")
    lines.append("Notas:")
    lines.append("- O patch agrega steps, distance, calories e body_temp por date + hour.")
    lines.append("- Isto evita o erro anterior de tentar casar estes dados por timestamp exato de 30 segundos.")
    lines.append("- Valores ainda em falta podem corresponder a horas sem registo, períodos sem pulseira ou datas sem dados originais.")

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():
    print("[INFO] A ler dataset atual...")
    dataset = pd.read_excel(DATASET_FILE, sheet_name=0)

    print("[INFO] A procurar ficheiros Fitbit...")
    steps_file = find_file(FITBIT_DATA_DIR, STEPS_NAME)
    distance_file = find_file(FITBIT_DATA_DIR, DISTANCE_NAME)
    calories_file = find_file(FITBIT_DATA_DIR, CALORIES_NAME)
    body_temp_file = find_file(FITBIT_DATA_DIR, BODY_TEMP_NAME)

    print("\n=== FICHEIROS DETETADOS ===")
    print(f"steps: {steps_file}")
    print(f"distance: {distance_file}")
    print(f"calories: {calories_file}")
    print(f"body_temp: {body_temp_file}")

    steps = prepare_hourly_feature(steps_file, "steps", agg="sum")
    distance = prepare_hourly_feature(distance_file, "distance", agg="sum")
    calories = prepare_hourly_feature(calories_file, "calories", agg="sum")
    body_temp = prepare_hourly_feature(body_temp_file, "body_temp", agg="mean")

    hourly_features = combine_hourly_features([steps, distance, calories, body_temp])

    if hourly_features is None:
        raise RuntimeError("Não consegui criar features horárias Fitbit.")

    hourly_features.to_csv(PATCHED_FEATURES_CSV, index=False)

    print("\n[INFO] A aplicar patch ao dataset...")
    fixed, before_missing, after_missing = patch_dataset(dataset, hourly_features)

    print("[INFO] A guardar outputs...")
    fixed.to_csv(OUTPUT_CSV, index=False)
    fixed.to_excel(OUTPUT_XLSX, index=False)

    report = build_report(dataset, fixed, before_missing, after_missing, hourly_features)
    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\n=== CONCLUÍDO ===")
    print(f"Dataset corrigido Excel: {OUTPUT_XLSX}")
    print(f"Dataset corrigido CSV: {OUTPUT_CSV}")
    print(f"Features horárias: {PATCHED_FEATURES_CSV}")
    print(f"Relatório: {REPORT_FILE}")

    print("\n" + report)


if __name__ == "__main__":
    main()
