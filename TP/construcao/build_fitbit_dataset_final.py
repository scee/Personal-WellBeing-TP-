
"""
build_fitbit_dataset_final.py

Constrói um dataset estilo professor:
- 1 linha = 1 epoch de 30 segundos durante o sono
- base = UserSleepStages
- merges = HR, HRV, sleep score, sleep sessions, steps, distance, calories, body_temp, sedentary periods

Como usar:
1) Mete este script na mesma pasta dos teus ficheiros:
   UserSleepStages_2026-04-29.csv
   UserSleepScores_2026-04-29.csv
   UserSleeps_2026-04-29.csv
   HR
   HRvariabilityDetails
   steps
   distance
   calories
   body_temp
   sedentaryPeriod

2) Instala dependências:
   pip install pandas openpyxl

3) Corre:
   python build_fitbit_dataset_final.py

Output:
   dataset_final_TIA.xlsx
   dataset_final_TIA.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np


BASE_DIR = Path("./data")
OUTPUT_XLSX = "dataset_final_TIA.xlsx"
OUTPUT_CSV = "dataset_final_TIA.csv"
EPOCH_FREQ = "30s"


# ============================================================
# FUNÇÕES BASE
# ============================================================

def find_file(name_contains):
    """Procura ficheiro pelo nome parcial, ignorando extensão."""
    candidates = []
    for p in BASE_DIR.iterdir():
        if p.is_file() and name_contains.lower() in p.name.lower():
            candidates.append(p)
    if not candidates:
        print(f"[AVISO] Não encontrei ficheiro contendo: {name_contains}")
        return None
    return sorted(candidates, key=lambda x: len(x.name))[0]


def read_any_table(path):
    """Lê CSV mesmo quando o ficheiro não tem extensão."""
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
    """Converte datas Fitbit em datetime, lidando com formatos mistos e timezone."""
    dt = pd.to_datetime(
        series,
        errors="coerce",
        dayfirst=False,
        utc=True,
        format="mixed"
    )
    return dt.dt.tz_convert(None)


def first_existing_col(df, possible_cols):
    """Devolve a primeira coluna existente."""
    if df is None:
        return None
    cols_lower = {c.lower(): c for c in df.columns}
    for col in possible_cols:
        if col.lower() in cols_lower:
            return cols_lower[col.lower()]
    return None


def detect_time_col(df):
    """Tenta detetar coluna temporal."""
    if df is None:
        return None

    preferred = [
        "timestamp", "dateTime", "datetime", "date_time",
        "sleep_stage_start", "start_time", "startTime",
        "sleep_start", "time", "date"
    ]

    col = first_existing_col(df, preferred)
    if col:
        return col

    for c in df.columns:
        name = c.lower()
        if "time" in name or "date" in name:
            return c

    return None


def detect_value_col(df, forbidden=None):
    """Tenta detetar coluna de valor numérico."""
    if df is None:
        return None

    forbidden = forbidden or []
    forbidden = [f.lower() for f in forbidden]

    for c in df.columns:
        if c.lower() in forbidden:
            continue
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.notna().sum() > 0:
            return c

    return None


def to_numeric_safe(s):
    return pd.to_numeric(s, errors="coerce")


def add_date_hour(df, ts_col="timestamp"):
    df["date"] = df[ts_col].dt.date
    df["hour"] = df[ts_col].dt.hour
    df["day_of_week"] = df[ts_col].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


# ============================================================
# 1) TIMELINE PELOS ESTÁGIOS DO SONO
# ============================================================

def build_sleep_stage_timeline(path):
    df = read_any_table(path)
    if df is None:
        raise RuntimeError("Não consegui ler UserSleepStages.")

    print("\n[INFO] Colunas UserSleepStages:")
    print(list(df.columns))

    start_col = first_existing_col(df, ["sleep_stage_start", "start_time", "startTime", "start"])
    end_col = first_existing_col(df, ["sleep_stage_end", "end_time", "endTime", "end"])
    stage_col = first_existing_col(df, ["sleep_stage_type", "stage", "level", "sleep_stage"])

    if start_col is None or end_col is None or stage_col is None:
        raise RuntimeError(
            "UserSleepStages precisa de colunas de início, fim e tipo de estágio. "
            f"Detetado: start={start_col}, end={end_col}, stage={stage_col}"
        )

    df[start_col] = parse_datetime(df[start_col])
    df[end_col] = parse_datetime(df[end_col])

    rows = []

    for _, r in df.iterrows():
        start = r[start_col]
        end = r[end_col]
        stage = r[stage_col]

        if pd.isna(start) or pd.isna(end):
            continue

        # Gera instantes de 30 em 30 segundos dentro do intervalo do estágio
        rng = pd.date_range(start=start, end=end, freq=EPOCH_FREQ, inclusive="left")

        for ts in rng:
            rows.append({
                "timestamp": ts,
                "sleep_stage": stage
            })

    timeline = pd.DataFrame(rows)

    if timeline.empty:
        raise RuntimeError("Timeline de sono ficou vazia.")

    timeline = timeline.drop_duplicates(subset=["timestamp"]).sort_values("timestamp")
    timeline = timeline.reset_index(drop=True)
    timeline.insert(0, "epoch_id", range(1, len(timeline) + 1))
    timeline = add_date_hour(timeline, "timestamp")

    return timeline


# ============================================================
# 2) MERGES TEMPORAIS
# ============================================================

def prepare_time_value_file(path, output_name, agg="mean"):
    """
    Prepara ficheiros do tipo:
    dateTime,value
    ou timestamp,value
    """
    df = read_any_table(path)
    if df is None:
        return None

    time_col = detect_time_col(df)
    value_col = first_existing_col(df, ["value", output_name, "bpm", "beats per minute"])

    if value_col is None:
        value_col = detect_value_col(df, forbidden=[time_col, "source_file"])

    if time_col is None or value_col is None:
        print(f"[AVISO] Não consegui preparar {path}. time={time_col}, value={value_col}")
        return None

    out = df[[time_col, value_col]].copy()
    out["timestamp"] = parse_datetime(out[time_col])
    out[output_name] = to_numeric_safe(out[value_col])
    out = out.dropna(subset=["timestamp"])

    # Arredonda para epoch de 30 segundos
    out["timestamp"] = out["timestamp"].dt.round(EPOCH_FREQ)

    if agg == "sum":
        out = out.groupby("timestamp", as_index=False)[output_name].sum()
    elif agg == "max":
        out = out.groupby("timestamp", as_index=False)[output_name].max()
    elif agg == "min":
        out = out.groupby("timestamp", as_index=False)[output_name].min()
    else:
        out = out.groupby("timestamp", as_index=False)[output_name].mean()

    return out


def prepare_hr(path):
    df = read_any_table(path)
    if df is None:
        return None

    print("\n[INFO] Colunas HR:")
    print(list(df.columns))

    time_col = detect_time_col(df)
    hr_col = first_existing_col(df, [
        "beats per minute", "bpm", "heart_rate", "heart rate", "value"
    ])

    if time_col is None or hr_col is None:
        print(f"[AVISO] HR não preparado. time={time_col}, hr={hr_col}")
        return None

    out = df[[time_col, hr_col]].copy()
    out["timestamp"] = parse_datetime(out[time_col])
    out["heart_rate"] = to_numeric_safe(out[hr_col])
    out = out.dropna(subset=["timestamp"])
    out["timestamp"] = out["timestamp"].dt.round(EPOCH_FREQ)
    out = out.groupby("timestamp", as_index=False)["heart_rate"].mean()

    return out


def prepare_hrv_details(path):
    df = read_any_table(path)
    if df is None:
        return None

    print("\n[INFO] Colunas HRvariabilityDetails:")
    print(list(df.columns))

    time_col = detect_time_col(df)
    if time_col is None:
        print("[AVISO] HRV details sem coluna temporal.")
        return None

    df["timestamp"] = parse_datetime(df[time_col])
    df = df.dropna(subset=["timestamp"])
    df["timestamp"] = df["timestamp"].dt.round(EPOCH_FREQ)

    wanted = [
        "rmssd",
        "coverage",
        "low_frequency",
        "high_frequency",
        "lf",
        "hf"
    ]

    cols = ["timestamp"]
    rename = {}

    for w in wanted:
        col = first_existing_col(df, [w])
        if col:
            cols.append(col)
            rename[col] = f"hrv_{w}"

    if len(cols) == 1:
        # fallback: usa colunas numéricas
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        numeric_cols = [c for c in numeric_cols if c != "timestamp"]
        cols += numeric_cols[:5]
        rename.update({c: f"hrv_{c}" for c in numeric_cols[:5]})

    out = df[cols].copy().rename(columns=rename)

    value_cols = [c for c in out.columns if c != "timestamp"]
    for c in value_cols:
        out[c] = to_numeric_safe(out[c])

    out = out.groupby("timestamp", as_index=False)[value_cols].mean()
    return out


# ============================================================
# 3) DADOS DIÁRIOS / SESSÃO
# ============================================================

def prepare_sleep_scores(path):
    df = read_any_table(path)
    if df is None:
        return None

    print("\n[INFO] Colunas UserSleepScores:")
    print(list(df.columns))

    time_col = detect_time_col(df)
    if time_col is None:
        print("[AVISO] SleepScores sem coluna temporal.")
        return None

    df["score_datetime"] = parse_datetime(df[time_col])
    df["date"] = df["score_datetime"].dt.date

    wanted = [
        "overall_score",
        "composition_score",
        "revitalization_score",
        "duration_score",
        "deep_sleep_in_minutes",
        "deep_sleep_minutes",
        "sleep_time_minutes",
        "rem_sleep_percent",
        "resting_heart_rate",
        "restlessness",
        "restlessness_normalized",
        "hr_below_resting_hr"
    ]

    cols = ["date"]
    rename = {}

    for w in wanted:
        col = first_existing_col(df, [w])
        if col and col not in cols:
            cols.append(col)
            rename[col] = f"sleep_score_{w}"

    out = df[cols].copy().rename(columns=rename)

    for c in out.columns:
        if c != "date":
            out[c] = to_numeric_safe(out[c])

    out = out.groupby("date", as_index=False).mean(numeric_only=True)
    return out


def prepare_sleep_sessions(path):
    df = read_any_table(path)
    if df is None:
        return None

    print("\n[INFO] Colunas UserSleeps:")
    print(list(df.columns))

    start_col = first_existing_col(df, ["sleep_start", "startTime", "start_time", "start"])
    if start_col is None:
        start_col = detect_time_col(df)

    if start_col is None:
        print("[AVISO] UserSleeps sem data inicial.")
        return None

    df["sleep_start_dt"] = parse_datetime(df[start_col])
    df["date"] = df["sleep_start_dt"].dt.date

    wanted = [
        "minutes_asleep",
        "minutes_awake",
        "minutes_in_sleep_period",
        "minutes_longest_awakening",
        "time_in_bed",
        "efficiency"
    ]

    cols = ["date"]
    rename = {}

    for w in wanted:
        col = first_existing_col(df, [w])
        if col and col not in cols:
            cols.append(col)
            rename[col] = f"sleep_session_{w}"

    out = df[cols].copy().rename(columns=rename)

    for c in out.columns:
        if c != "date":
            out[c] = to_numeric_safe(out[c])

    out = out.groupby("date", as_index=False).mean(numeric_only=True)
    return out


def prepare_daily_hrv_summary(path):
    df = read_any_table(path)
    if df is None:
        return None

    print("\n[INFO] Colunas dailyHRvariabilitySummary:")
    print(list(df.columns))

    time_col = detect_time_col(df)
    if time_col is None:
        return None

    df["summary_datetime"] = parse_datetime(df[time_col])
    df["date"] = df["summary_datetime"].dt.date

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    numeric_cols = [c for c in numeric_cols if c.lower() not in ["source_file"]]

    out = df[["date"] + numeric_cols].copy()
    out = out.rename(columns={c: f"daily_hrv_{c}" for c in numeric_cols})
    out = out.groupby("date", as_index=False).mean(numeric_only=True)
    return out


# ============================================================
# 4) SEDENTARY PERIOD
# ============================================================

def prepare_sedentary_indicator(path, timeline):
    df = read_any_table(path)
    if df is None:
        timeline["sedentary"] = 0
        return timeline

    print("\n[INFO] Colunas sedentaryPeriod:")
    print(list(df.columns))

    start_col = first_existing_col(df, [
        "start_time", "startTime", "start time", "start", "sedentary_start"
    ])

    end_col = first_existing_col(df, [
        "end_time", "endTime", "end time", "end", "sedentary_end"
    ])

    if start_col is None or end_col is None:
        print("[AVISO] Sedentary sem start/end. Vou ignorar.")
        timeline["sedentary"] = 0
        return timeline

    df[start_col] = parse_datetime(df[start_col])
    df[end_col] = parse_datetime(df[end_col])

    timeline = timeline.copy()
    timeline["sedentary"] = 0

    # Pode ser lento se houver muitos períodos, mas para 2 semanas é ok
    for _, r in df.iterrows():
        s = r[start_col]
        e = r[end_col]
        if pd.isna(s) or pd.isna(e):
            continue
        mask = (timeline["timestamp"] >= s) & (timeline["timestamp"] < e)
        timeline.loc[mask, "sedentary"] = 1

    return timeline


# ============================================================
# 5) MAIN
# ============================================================

def main():
    files = {
        "sleep_stages": find_file("UserSleepStages"),
        "sleep_scores": find_file("UserSleepScores"),
        "sleep_sessions": find_file("UserSleeps"),
        "hr": find_file("HR"),
        "hrv_details": find_file("HRvariabilityDetails"),
        "daily_hrv": find_file("dailyHRvariabilitySummary"),
        "steps": find_file("steps"),
        "distance": find_file("distance"),
        "calories": find_file("calories"),
        "body_temp": find_file("body_temp"),
        "sedentary": find_file("sedentaryPeriod"),
        "calories_hr_zone": find_file("caloriesinHRzone"),
        "oxygen": find_file("todos_os_csvs"),
    }

    print("\n=== FICHEIROS DETETADOS ===")
    for k, v in files.items():
        print(f"{k}: {v}")

    if files["sleep_stages"] is None:
        raise RuntimeError("Sem UserSleepStages não dá para criar dataset estilo professor.")

    dataset = build_sleep_stage_timeline(files["sleep_stages"])

    # HR
    hr = prepare_hr(files["hr"])
    if hr is not None:
        dataset = dataset.merge(hr, on="timestamp", how="left")

    # HRV details
    hrv = prepare_hrv_details(files["hrv_details"])
    if hrv is not None:
        dataset = dataset.merge(hrv, on="timestamp", how="left")

    # steps/distance/calories/body_temp
    steps = prepare_time_value_file(files["steps"], "steps", agg="sum")
    if steps is not None:
        dataset = dataset.merge(steps, on="timestamp", how="left")

    distance = prepare_time_value_file(files["distance"], "distance", agg="sum")
    if distance is not None:
        dataset = dataset.merge(distance, on="timestamp", how="left")

    calories = prepare_time_value_file(files["calories"], "calories", agg="sum")
    if calories is not None:
        dataset = dataset.merge(calories, on="timestamp", how="left")

    body_temp = prepare_time_value_file(files["body_temp"], "body_temp", agg="mean")
    if body_temp is not None:
        dataset = dataset.merge(body_temp, on="timestamp", how="left")

    # oxygen / todos_os_csvs, se existir
    oxygen = prepare_time_value_file(files["oxygen"], "estimated_oxygen_variation", agg="mean")
    if oxygen is not None:
        dataset = dataset.merge(oxygen, on="timestamp", how="left")

    # daily/sleep data
    sleep_scores = prepare_sleep_scores(files["sleep_scores"])
    if sleep_scores is not None:
        dataset = dataset.merge(sleep_scores, on="date", how="left")

    sleep_sessions = prepare_sleep_sessions(files["sleep_sessions"])
    if sleep_sessions is not None:
        dataset = dataset.merge(sleep_sessions, on="date", how="left")

    daily_hrv = prepare_daily_hrv_summary(files["daily_hrv"])
    if daily_hrv is not None:
        dataset = dataset.merge(daily_hrv, on="date", how="left")

    # sedentary
    dataset = prepare_sedentary_indicator(files["sedentary"], dataset)

    # Limpeza final
    dataset = dataset.sort_values("timestamp").reset_index(drop=True)
    dataset["epoch_id"] = range(1, len(dataset) + 1)

    # Reordenar colunas principais
    preferred_order = [
        "epoch_id",
        "timestamp",
        "date",
        "hour",
        "day_of_week",
        "is_weekend",
        "sleep_stage",
        "heart_rate",
        "hrv_rmssd",
        "hrv_coverage",
        "hrv_low_frequency",
        "hrv_high_frequency",
        "steps",
        "distance",
        "calories",
        "body_temp",
        "estimated_oxygen_variation",
        "sedentary",
    ]

    existing_preferred = [c for c in preferred_order if c in dataset.columns]
    remaining = [c for c in dataset.columns if c not in existing_preferred]
    dataset = dataset[existing_preferred + remaining]

    # Export
    dataset.to_csv(OUTPUT_CSV, index=False)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        dataset.to_excel(writer, index=False, sheet_name="dataset_final")

        # Aba de dicionário simples
        dictionary = pd.DataFrame({
            "coluna": dataset.columns,
            "descricao": [
                "ID sequencial da epoch" if c == "epoch_id" else
                "Timestamp da epoch de 30 segundos" if c == "timestamp" else
                "Data da epoch" if c == "date" else
                "Hora do dia" if c == "hour" else
                "Dia da semana: 0=segunda, 6=domingo" if c == "day_of_week" else
                "1 se sábado/domingo, 0 caso contrário" if c == "is_weekend" else
                "Fase do sono segundo Fitbit" if c == "sleep_stage" else
                "Frequência cardíaca média na epoch" if c == "heart_rate" else
                "Métrica HRV RMSSD" if c == "hrv_rmssd" else
                "Número de passos na epoch" if c == "steps" else
                "Distância na epoch" if c == "distance" else
                "Calorias na epoch" if c == "calories" else
                "Temperatura corporal estimada" if c == "body_temp" else
                "Indicador de período sedentário" if c == "sedentary" else
                "Variável importada/derivada do ficheiro original"
                for c in dataset.columns
            ]
        })
        dictionary.to_excel(writer, index=False, sheet_name="dicionario_colunas")

        # Aba resumo
        summary = pd.DataFrame({
            "métrica": [
                "n_linhas",
                "n_colunas",
                "data_inicio",
                "data_fim",
                "n_sleep_stages",
            ],
            "valor": [
                len(dataset),
                len(dataset.columns),
                dataset["timestamp"].min(),
                dataset["timestamp"].max(),
                dataset["sleep_stage"].nunique() if "sleep_stage" in dataset.columns else None,
            ]
        })
        summary.to_excel(writer, index=False, sheet_name="resumo")

    print("\n=== DATASET CRIADO ===")
    print(f"Linhas: {len(dataset)}")
    print(f"Colunas: {len(dataset.columns)}")
    print(f"CSV: {OUTPUT_CSV}")
    print(f"Excel: {OUTPUT_XLSX}")
    print("\nPrimeiras colunas:")
    print(list(dataset.columns[:30]))


if __name__ == "__main__":
    main()
