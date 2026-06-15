
"""
fix_weather_in_expanded_dataset.py

Objetivo:
- Ler o dataset expandido, idealmente já corrigido com ActionDash.
- Ler weather_dataset.xlsx.
- Converter ambos para CSV.
- Extrair corretamente os dados horários de meteorologia.
- Preencher/atualizar no dataset expandido:
    Temp_00 ... Temp_23
    Humidity_00 ... Humidity_23
    Pressure_00 ... Pressure_23
    Cloudiness_00 ... Cloudiness_23
    WindSpeed_00 ... WindSpeed_23
    WindGust_00 ... WindGust_23
    Rain_00 ... Rain_23
    Solar_00 ... Solar_23
    UV_00 ... UV_23

Como usar:
1) Coloca este script na mesma pasta de:
   - actiondash_corrigido/dataset_AA2_expandido_actiondash_corrigido.xlsx
   - weather_dataset.xlsx

2) Instala dependências:
   pip install pandas openpyxl

3) Corre:
   python fix_weather_in_expanded_dataset.py
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURAÇÃO
# ============================================================

DATASET_FILE = "actiondash_corrigido/dataset_AA2_expandido_actiondash_corrigido.xlsx"
WEATHER_FILE = "data/weather_dataset.xlsx"

OUTPUT_DIR = Path("weather_corrigido")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_DATASET_XLSX = OUTPUT_DIR / "dataset_AA2_expandido_actiondash_weather_corrigido.xlsx"
OUTPUT_DATASET_CSV = OUTPUT_DIR / "dataset_AA2_expandido_actiondash_weather_corrigido.csv"

OUTPUT_WEATHER_PARSED_CSV = OUTPUT_DIR / "weather_parsed.csv"
OUTPUT_ORIGINAL_DATASET_CSV = OUTPUT_DIR / "dataset_expandido_actiondash_corrigido_convertido.csv"

REPORT_FILE = OUTPUT_DIR / "relatorio_correcao_weather.txt"


# ============================================================
# HELPERS
# ============================================================

def normalize_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip().lower()


def to_number(value):
    return pd.to_numeric(value, errors="coerce")


def extract_hour_number(value):
    """
    Converte valores tipo:
    - 00:00:00
    - datetime.time(0,0)
    - 0
    - "0"
    para inteiro 0..23.
    """
    if pd.isna(value):
        return None

    if hasattr(value, "hour"):
        return int(value.hour)

    s = str(value).strip()

    if ":" in s:
        try:
            h = int(s.split(":")[0])
            if 0 <= h <= 23:
                return h
        except Exception:
            return None

    try:
        h = int(float(s))
        if 0 <= h <= 23:
            return h
    except Exception:
        pass

    return None


def format_hour_col(prefix, hour):
    return f"{prefix}_{hour:02d}"


def metric_to_prefix(metric_name):
    txt = normalize_text(metric_name)

    if "temperatura" in txt:
        return "Temp"
    if "humidade" in txt or "umidade" in txt:
        return "Humidity"
    if "pressão" in txt or "pressao" in txt or "atmosférica" in txt or "atmosferica" in txt:
        return "Pressure"
    if "nebulosidade" in txt or "cloud" in txt:
        return "Cloudiness"
    if "velocidade do vento" in txt or "vento média" in txt or "vento media" in txt:
        return "WindSpeed"
    if "rajada" in txt or "gust" in txt:
        return "WindGust"
    if "chuva" in txt or "rain" in txt:
        return "Rain"
    if "radiação solar" in txt or "radiacao solar" in txt or "solar" in txt:
        return "Solar"
    if "índice uv" in txt or "indice uv" in txt or txt == "uv":
        return "UV"

    return None


# ============================================================
# PARSE DO WEATHER
# ============================================================

def parse_weather_excel(path):
    raw = pd.read_excel(path, sheet_name=0, header=None)

    records = []
    current_day = None
    current_date = None

    for i in range(len(raw)):
        row = raw.iloc[i]
        values = row.tolist()

        possible_day = to_number(values[0]) if len(values) > 0 else np.nan
        possible_date = pd.to_datetime(values[1], errors="coerce") if len(values) > 1 else pd.NaT

        # No teu ficheiro:
        # col0 = Dia
        # col1 = Data
        # col2 = Localidade
        # col3 = Variável
        metric_name = values[3] if len(values) > 3 else None
        prefix = metric_to_prefix(metric_name)

        if pd.notna(possible_day):
            current_day = int(possible_day)

        if pd.notna(possible_date):
            current_date = possible_date.date()

        if prefix is None:
            continue

        if current_day is None or current_date is None:
            continue

        rec = {
            "Dia_Sessao": current_day,
            "date": current_date,
        }

        # Valores horários estão nas colunas 4..27
        for h in range(24):
            col_idx = h + 4
            if col_idx < len(values):
                rec[format_hour_col(prefix, h)] = to_number(values[col_idx])

        records.append(rec)

    parsed_long = pd.DataFrame(records)

    if parsed_long.empty:
        raise RuntimeError("Não consegui extrair dados meteorológicos.")

    parsed_wide = parsed_long.groupby(["Dia_Sessao", "date"], as_index=False).first()

    prefixes = [
        "Temp", "Humidity", "Pressure", "Cloudiness",
        "WindSpeed", "WindGust", "Rain", "Solar", "UV"
    ]

    for prefix in prefixes:
        for h in range(24):
            col = format_hour_col(prefix, h)
            if col not in parsed_wide.columns:
                parsed_wide[col] = np.nan

    ordered = ["Dia_Sessao", "date"]
    for prefix in prefixes:
        ordered.extend([format_hour_col(prefix, h) for h in range(24)])

    remaining = [c for c in parsed_wide.columns if c not in ordered]
    parsed_wide = parsed_wide[ordered + remaining]

    return parsed_wide

# ============================================================
# APLICAR AO DATASET
# ============================================================

def apply_weather_to_dataset(dataset, weather):
    df = dataset.copy()

    if "Dia_Sessao" not in df.columns:
        raise RuntimeError("O dataset precisa da coluna Dia_Sessao.")

    df["Dia_Sessao"] = pd.to_numeric(df["Dia_Sessao"], errors="coerce").astype("Int64")

    weather = weather.copy()
    weather["Dia_Sessao"] = pd.to_numeric(weather["Dia_Sessao"], errors="coerce").astype("Int64")

    # Garantir uma linha por Dia_Sessao
    weather = (
        weather
        .sort_values("Dia_Sessao")
        .groupby("Dia_Sessao", as_index=False)
        .first()
    )

    weather_by_day = weather.set_index("Dia_Sessao").to_dict(orient="index")

    prefixes = ["Temp", "Humidity", "Pressure", "Cloudiness", "WindSpeed", "WindGust", "Rain", "Solar", "UV"]

    # Garantir colunas
    for prefix in prefixes:
        for h in range(24):
            col = format_hour_col(prefix, h)
            if col not in df.columns:
                df[col] = np.nan

    # Preencher colunas expandidas por Dia_Sessao
    for dia, values in weather_by_day.items():
        if pd.isna(dia):
            continue

        mask = df["Dia_Sessao"] == dia
        if not mask.any():
            continue

        for prefix in prefixes:
            for h in range(24):
                col = format_hour_col(prefix, h)
                df.loc[mask, col] = values.get(col, np.nan)

    # Também preencher colunas horárias compactas, se existirem ou criar se não existirem
    if "hour" not in df.columns:
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df["hour"] = df["timestamp"].dt.hour
        else:
            raise RuntimeError("O dataset precisa de coluna hour ou timestamp.")

    compact_map = {
        "weather_temperature_avg_c": "Temp",
        "weather_humidity_avg_pct": "Humidity",
        "weather_pressure_avg_hpa": "Pressure",
        "weather_cloudiness_avg_pct": "Cloudiness",
        "weather_wind_speed_avg_ms": "WindSpeed",
        "weather_wind_gust_ms": "WindGust",
        "weather_rain_total_mm": "Rain",
        "weather_solar_radiation_avg_wm2": "Solar",
        "weather_uv_index_avg": "UV",
    }

    for target_col in compact_map:
        if target_col not in df.columns:
            df[target_col] = np.nan

    hours = pd.to_numeric(df["hour"], errors="coerce").astype("Int64")

    for h in range(24):
        mask_h = hours == h
        for target_col, prefix in compact_map.items():
            source_col = format_hour_col(prefix, h)
            df.loc[mask_h, target_col] = df.loc[mask_h, source_col]

    return df


# ============================================================
# RELATÓRIO
# ============================================================

def build_report(before, after, weather):
    lines = []
    lines.append("RELATÓRIO DE CORREÇÃO WEATHER")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Linhas do dataset: {len(after)}")
    lines.append(f"Colunas do dataset: {after.shape[1]}")
    lines.append(f"Dias Weather extraídos: {weather['Dia_Sessao'].nunique(dropna=True)}")
    lines.append("")

    prefixes = ["Temp", "Humidity", "Pressure", "Cloudiness", "WindSpeed", "WindGust", "Rain", "Solar", "UV"]

    lines.append("Missing values antes/depois nas colunas Weather expandidas:")
    lines.append("")

    for prefix in prefixes:
        lines.append(f"[{prefix}]")
        for h in range(24):
            col = format_hour_col(prefix, h)
            before_missing = before[col].isna().sum() if col in before.columns else len(before)
            after_missing = after[col].isna().sum() if col in after.columns else len(after)
            lines.append(f"{col}: antes={before_missing} | depois={after_missing}")
        lines.append("")

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():
    print("[INFO] A ler dataset expandido...")
    dataset = pd.read_excel(DATASET_FILE, sheet_name=0)

    print("[INFO] A converter dataset original para CSV...")
    dataset.to_csv(OUTPUT_ORIGINAL_DATASET_CSV, index=False)

    print("[INFO] A ler e tratar Weather...")
    weather = parse_weather_excel(WEATHER_FILE)

    print("[INFO] A guardar Weather tratado em CSV...")
    weather.to_csv(OUTPUT_WEATHER_PARSED_CSV, index=False)

    print("[INFO] A preencher Weather no dataset expandido...")
    fixed = apply_weather_to_dataset(dataset, weather)

    print("[INFO] A guardar outputs...")
    fixed.to_csv(OUTPUT_DATASET_CSV, index=False)
    fixed.to_excel(OUTPUT_DATASET_XLSX, index=False)

    report = build_report(dataset, fixed, weather)
    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\n=== CONCLUÍDO ===")
    print(f"Weather tratado: {OUTPUT_WEATHER_PARSED_CSV}")
    print(f"Dataset corrigido CSV: {OUTPUT_DATASET_CSV}")
    print(f"Dataset corrigido Excel: {OUTPUT_DATASET_XLSX}")
    print(f"Relatório: {REPORT_FILE}")

    print("\nResumo rápido:")
    print(f"Dataset: {fixed.shape[0]} linhas x {fixed.shape[1]} colunas")
    print(f"Dias Weather: {weather['Dia_Sessao'].nunique(dropna=True)}")


if __name__ == "__main__":
    main()
