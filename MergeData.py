import os
import pandas as pd

# -------------------- CONFIG --------------------
data_dir          = "data"
subject_info_path = os.path.join(data_dir, "subject_info.csv")

conditions = {
    "all":       os.path.join(data_dir, "population_fixation_data.csv"),
    "reach":     os.path.join(data_dir, "population_fixation_data_reach.csv"),
    "transport": os.path.join(data_dir, "population_fixation_data_transport.csv"),
}

# -------------------- MERGE --------------------
subject_info    = pd.read_csv(subject_info_path)
subject_folders = sorted(subject_info["subject_id"].dropna().unique().tolist())

if not subject_folders:
    print(f"No subjects found in '{subject_info_path}'")
else:
    for cond, output_path in conditions.items():
        all_dfs = []

        for subject_id in subject_folders:
            file_path = os.path.join(
                data_dir, subject_id, "day1", "general_results",
                f"fixation_metrics_long_{cond}.csv"
            )

            if not os.path.exists(file_path):
                print(f"Missing: {file_path} — skipping")
                continue

            df = pd.read_csv(file_path)
            df.insert(0, "subject_id", subject_id)
            all_dfs.append(df)
            print(f"Loaded: {file_path}  ({len(df)} rows)")

        if all_dfs:
            merged = pd.concat(all_dfs, ignore_index=True)
            merged.to_csv(output_path, index=False)
            print(f"\nSaved: {output_path}  ({len(merged)} rows total, {len(all_dfs)} subjects)\n")
        else:
            print(f"No files loaded for condition '{cond}' — nothing to merge.\n")