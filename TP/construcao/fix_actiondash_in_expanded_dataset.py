
"""
fix_actiondash_in_expanded_dataset.py

Objetivo:
- Ler o dataset expandido em Excel.
- Ler o ficheiro actiondash_dataset.xlsx.
- Converter ambos para CSV.
- Extrair corretamente os dados horários do ActionDash.
- Preencher/atualizar no dataset expandido:
    Unlocks_00 ... Unlocks_23
    Notif_00 ... Notif_23
    ScreenTime_00 ... ScreenTime_23
    actiondash_unlocks_hour
    actiondash_notifications_hour
    actiondash_screen_time_min_hour
    actiondash_unlocks_day
    actiondash_notifications_day
    actiondash_screen_time_min_day
- Exportar novo Excel e CSV corrigidos.

Como usar:
1) Coloca este script na mesma pasta dos ficheiros:
   dataset_AA2_expandido(final).xlsx
   actiondash_dataset.xlsx

2) Instala dependências:
   pip install pandas openpyxl

3) Corre:
   python fix_actiondash_in_expanded_dataset.py
"""

from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# CONFIGURAÇÃO
# ============================================================

DATASET_FILE = "data/dataset_AA2_expandido(final).xlsx"
ACTIONDASH_FILE = "data/actiondash_dataset.xlsx"

OUTPUT_DIR = Path("actiondash_corrigido")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_DATASET_XLSX = OUTPUT_DIR / "dataset_AA2_expandido_actiondash_corrigido.xlsx"
OUTPUT_DATASET_CSV = OUTPUT_DIR / "dataset_AA2_expandido_actiondash_corrigido.csv"

OUTPUT_ACTIONDASH_PARSED_CSV = OUTPUT_DIR / "actiondash_parsed.csv"
OUTPUT_ORIGINAL_DATASET_CSV = OUTPUT_DIR / "dataset_expandido_original_convertido.csv"

REPORT_FILE = OUTPUT_DIR / "relatorio_correcao_actiondash.txt"


# ============================================================
# HELPERS
# ============================================================

def normalize_col_text(value):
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
    - Timestamp
    - 0
    para inteiro 0..23.
    """
    if pd.isna(value):
        return None

    # Caso seja hora/datetime
    if hasattr(value, "hour"):
        return int(value.hour)

    s = str(value).strip()

    # Caso "00:00:00"
    if ":" in s:
        try:
            return int(s.split(":")[0])
        except Exception:
            return None

    # Caso número
    try:
        n = int(float(s))
        if 0 <= n <= 23:
            return n
    except Exception:
        pass

    return None


def format_hour_col(prefix, hour):
    return f"{prefix}_{hour:02d}"


# ============================================================
# PARSE DO ACTIONDASH
# ============================================================

def parse_actiondash_excel(path):
    """
    O ficheiro ActionDash vem num formato visual, não tabular.
    A estrutura observada é:
    - linha com "Desbloqueios do dispositivo"
    - linha seguinte com "Notificações"
    - linha seguinte pode ser "Abertura de Apps"
    - linha seguinte com "Tempo de Tela (minutos)"

    As colunas 4..27 correspondem às horas 00..23.
    """
    raw = pd.read_excel(path, sheet_name=0, header=None)

    # Linha onde estão as horas
    hour_row_idx = None
    for i in range(len(raw)):
        row_hours = [extract_hour_number(v) for v in raw.iloc[i].tolist()]
        valid_hours = [h for h in row_hours if h is not None]
        if len(valid_hours) >= 20 and 0 in valid_hours and 23 in valid_hours:
            hour_row_idx = i
            break

    if hour_row_idx is None:
        raise RuntimeError("Não consegui encontrar a linha das horas no ActionDash.")

    # Mapa: coluna_excel -> hora
    hour_cols = {}
    for col_idx, value in enumerate(raw.iloc[hour_row_idx].tolist()):
        h = extract_hour_number(value)
        if h is not None:
            hour_cols[col_idx] = h

    records = []

    current_day_number = None
    current_date = None

    for i in range(hour_row_idx + 1, len(raw)):
        row = raw.iloc[i]

        # Tentar detetar automaticamente onde estão dia, métrica e total
        row_values = row.tolist()
        row_text = [normalize_col_text(v) for v in row_values]

        metric_name = ""
        metric_idx = None

        for idx, txt in enumerate(row_text):
            if (
                    "desbloque" in txt
                    or "notifica" in txt
                    or "tempo de tela" in txt
                    or "tempo de ecr" in txt
                    or "screen" in txt
            ):
                metric_name = txt
                metric_idx = idx
                break

        if metric_idx is None:
            continue

        # Dia costuma estar antes da métrica
        possible_day = None
        for idx in range(max(0, metric_idx - 3), metric_idx):
            value = row_values[idx]
            num = to_number(value)
            if pd.notna(num) and 1 <= num <= 31:
                possible_day = int(num)
                break

        if possible_day is not None:
            current_day_number = possible_day

        # Total costuma estar logo depois da métrica
        daily_total = np.nan
        for idx in range(metric_idx + 1, min(metric_idx + 4, len(row_values))):
            num = to_number(row_values[idx])
            if pd.notna(num):
                daily_total = num
                break

        # Detetar dia numérico na linha de desbloqueios
        if pd.notna(possible_day):
            # Se for data
            parsed_date = pd.to_datetime(possible_day, errors="coerce")
            if pd.notna(parsed_date):
                current_date = parsed_date.date()
            else:
                # Se for número de sessão/dia
                possible_num = to_number(possible_day)
                if pd.notna(possible_num):
                    current_day_number = int(possible_num)

        if "desbloque" in metric_name:
            metric_key = "Unlocks"
        elif "notifica" in metric_name:
            metric_key = "Notif"
        elif "tempo de tela" in metric_name or "tempo de ecr" in metric_name or "screen" in metric_name:
            metric_key = "ScreenTime"
        else:
            continue

        rec = {
            "Dia_Sessao": current_day_number,
            "date": current_date,
            f"{metric_key}_day": daily_total,
        }

        for col_idx, hour in hour_cols.items():
            rec[format_hour_col(metric_key, hour)] = to_number(row.iloc[col_idx])

        records.append(rec)

    parsed_long = pd.DataFrame(records)

    if parsed_long.empty:
        raise RuntimeError("Não consegui extrair registos ActionDash.")

    # Consolidar por Dia_Sessao/date.
    # Cada métrica vem numa linha; queremos uma linha por dia com todas as métricas.
    keys = ["Dia_Sessao", "date"]

    # Remover keys sem utilidade se estiverem totalmente vazias
    keys = [k for k in keys if k in parsed_long.columns and parsed_long[k].notna().any()]

    parsed_wide = parsed_long.groupby(keys, as_index=False).first()

    # Garantir todas as colunas esperadas
    for prefix in ["Unlocks", "Notif", "ScreenTime"]:
        for h in range(24):
            col = format_hour_col(prefix, h)
            if col not in parsed_wide.columns:
                parsed_wide[col] = np.nan

        day_col = f"{prefix}_day"
        if day_col not in parsed_wide.columns:
            parsed_wide[day_col] = np.nan

    # Ordenar colunas
    ordered = []
    for k in ["Dia_Sessao", "date"]:
        if k in parsed_wide.columns:
            ordered.append(k)

    for prefix in ["Unlocks", "Notif", "ScreenTime"]:
        ordered.append(f"{prefix}_day")
        ordered.extend([format_hour_col(prefix, h) for h in range(24)])

    remaining = [c for c in parsed_wide.columns if c not in ordered]
    parsed_wide = parsed_wide[ordered + remaining]

    return parsed_wide


# ============================================================
# APLICAÇÃO AO DATASET EXPANDIDO
# ============================================================

def apply_actiondash_to_dataset(dataset, actiondash):
    df = dataset.copy()

    # Preparar Dia_Sessao no dataset
    if "Dia_Sessao" not in df.columns:
        raise RuntimeError("O dataset expandido precisa da coluna Dia_Sessao.")

    df["Dia_Sessao"] = pd.to_numeric(df["Dia_Sessao"], errors="coerce").astype("Int64")

    actiondash = actiondash.copy()
    actiondash["Dia_Sessao"] = pd.to_numeric(actiondash["Dia_Sessao"], errors="coerce").astype("Int64")

    # Garantir uma única linha por Dia_Sessao
    actiondash = (
        actiondash
        .sort_values("Dia_Sessao")
        .groupby("Dia_Sessao", as_index=False)
        .first()
    )

    ad_by_day = actiondash.set_index("Dia_Sessao").to_dict(orient="index")

    # Garantir colunas expandidas no dataset
    for prefix in ["Unlocks", "Notif", "ScreenTime"]:
        for h in range(24):
            col = format_hour_col(prefix, h)
            if col not in df.columns:
                df[col] = np.nan

    # Garantir colunas agregadas no dataset
    aggregate_cols = {
        "actiondash_unlocks_day": "Unlocks_day",
        "actiondash_notifications_day": "Notif_day",
        "actiondash_screen_time_min_day": "ScreenTime_day",
    }

    for target_col in aggregate_cols:
        if target_col not in df.columns:
            df[target_col] = np.nan

    for col in [
        "actiondash_unlocks_hour",
        "actiondash_notifications_hour",
        "actiondash_screen_time_min_hour",
    ]:
        if col not in df.columns:
            df[col] = np.nan

    # Preencher colunas expandidas repetidas por Dia_Sessao
    for dia, values in ad_by_day.items():
        if pd.isna(dia):
            continue

        mask = df["Dia_Sessao"] == dia
        if not mask.any():
            continue

        for prefix in ["Unlocks", "Notif", "ScreenTime"]:
            for h in range(24):
                col = format_hour_col(prefix, h)
                if col in values:
                    df.loc[mask, col] = values[col]

        # Preencher totais diários
        df.loc[mask, "actiondash_unlocks_day"] = values.get("Unlocks_day", np.nan)
        df.loc[mask, "actiondash_notifications_day"] = values.get("Notif_day", np.nan)
        df.loc[mask, "actiondash_screen_time_min_day"] = values.get("ScreenTime_day", np.nan)

    # Preencher colunas "hour" com o valor da hora correspondente à linha
    if "hour" not in df.columns:
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df["hour"] = df["timestamp"].dt.hour
        else:
            raise RuntimeError("O dataset precisa de coluna hour ou timestamp.")

    hours = pd.to_numeric(df["hour"], errors="coerce").astype("Int64")

    for h in range(24):
        mask_h = hours == h

        df.loc[mask_h, "actiondash_unlocks_hour"] = df.loc[mask_h, format_hour_col("Unlocks", h)]
        df.loc[mask_h, "actiondash_notifications_hour"] = df.loc[mask_h, format_hour_col("Notif", h)]
        df.loc[mask_h, "actiondash_screen_time_min_hour"] = df.loc[mask_h, format_hour_col("ScreenTime", h)]

    return df


# ============================================================
# RELATÓRIO
# ============================================================

def build_report(before, after, actiondash):
    lines = []
    lines.append("RELATÓRIO DE CORREÇÃO ACTIONDASH")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"Linhas do dataset: {len(after)}")
    lines.append(f"Colunas do dataset: {after.shape[1]}")
    lines.append(f"Dias ActionDash extraídos: {actiondash['Dia_Sessao'].nunique(dropna=True)}")
    lines.append("")

    cols_check = []
    for prefix in ["Unlocks", "Notif", "ScreenTime"]:
        cols_check.extend([format_hour_col(prefix, h) for h in range(24)])

    lines.append("Missing values antes/depois nas colunas ActionDash expandidas:")
    lines.append("")

    for col in cols_check:
        before_missing = before[col].isna().sum() if col in before.columns else len(before)
        after_missing = after[col].isna().sum() if col in after.columns else len(after)
        lines.append(f"{col}: antes={before_missing} | depois={after_missing}")

    lines.append("")
    lines.append("Colunas horárias compactas:")
    for col in [
        "actiondash_unlocks_hour",
        "actiondash_notifications_hour",
        "actiondash_screen_time_min_hour",
        "actiondash_unlocks_day",
        "actiondash_notifications_day",
        "actiondash_screen_time_min_day",
    ]:
        if col in after.columns:
            lines.append(f"{col}: missing={after[col].isna().sum()}")

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():
    print("[INFO] A ler dataset expandido...")
    dataset = pd.read_excel(DATASET_FILE, sheet_name=0)

    print("[INFO] A converter dataset original para CSV...")
    dataset.to_csv(OUTPUT_ORIGINAL_DATASET_CSV, index=False)

    print("[INFO] A ler e tratar ActionDash...")
    actiondash = parse_actiondash_excel(ACTIONDASH_FILE)

    print("[INFO] A guardar ActionDash tratado em CSV...")
    actiondash.to_csv(OUTPUT_ACTIONDASH_PARSED_CSV, index=False)

    print("[INFO] A preencher ActionDash no dataset expandido...")
    fixed = apply_actiondash_to_dataset(dataset, actiondash)

    print("[INFO] A guardar outputs...")
    fixed.to_csv(OUTPUT_DATASET_CSV, index=False)
    fixed.to_excel(OUTPUT_DATASET_XLSX, index=False)

    report = build_report(dataset, fixed, actiondash)
    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\n=== CONCLUÍDO ===")
    print(f"ActionDash tratado: {OUTPUT_ACTIONDASH_PARSED_CSV}")
    print(f"Dataset corrigido CSV: {OUTPUT_DATASET_CSV}")
    print(f"Dataset corrigido Excel: {OUTPUT_DATASET_XLSX}")
    print(f"Relatório: {REPORT_FILE}")

    print("\nResumo rápido:")
    print(f"Dataset: {fixed.shape[0]} linhas x {fixed.shape[1]} colunas")
    print(f"Dias ActionDash: {actiondash['Dia_Sessao'].nunique(dropna=True)}")


if __name__ == "__main__":
    main()
