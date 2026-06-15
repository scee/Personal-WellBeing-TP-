from pathlib import Path
import json
import pandas as pd


def merge_jsons(input_folder, output_file):
    input_folder = Path(input_folder)
    files = sorted(input_folder.glob("*.json"))

    all_records = []

    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            records = None
            for value in data.values():
                if isinstance(value, list):
                    records = value
                    break
            if records is None:
                records = [data]
        else:
            continue

        for record in records:
            if isinstance(record, dict):
                record["source_file"] = file.name

        all_records.extend(records)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=2)

    print(f"JSONs unidos: {len(files)} ficheiros -> {output_file}")


def merge_csvs(input_folder, output_file):
    input_folder = Path(input_folder)
    files = sorted(input_folder.glob("*.csv"))

    dfs = []

    for file in files:
        df = pd.read_csv(file, sep=None, engine="python")
        df["source_file"] = file.name
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)
    merged.to_csv(output_file, index=False)

    print(f"CSVs unidos: {len(files)} ficheiros -> {output_file}")


# =========================
# EXECUTAR AQUI
# =========================

# merge_jsons("data/activity/jsons", "todos_os_jsons.json")


merge_csvs("data/activity/body_temp", "body_temp")
merge_csvs("data/activity/calories", "calories")
merge_csvs("data/activity/caloriesinHRzone", "caloriesinHRzone")
merge_csvs("data/activity/dailyHRvariabilitySummary", "dailyHRvariabilitySummary")
merge_csvs("data/activity/distance", "distance")
merge_csvs("data/activity/HR", "HR")
merge_csvs("data/activity/sedentaryPeriod", "sedentaryPeriod")
merge_csvs("data/activity/steps", "steps")
merge_csvs("data/activity/HRvariabilityDetails", "HRvariabilityDetails")

#