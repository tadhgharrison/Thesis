import os
import pandas as pd
import glob
import re

# -------------------- CONFIG --------------------
subject_id = "subject_006"
results_base = f"data/{subject_id}/day1"
direction_filter = "all"  # options: "all", "left", "right"
output_dir = os.path.join(results_base, "general_results")
os.makedirs(output_dir, exist_ok=True)

blocks = range(6)
weights = {0:2,
           1:1,
           2:0,
           3:2,
           4:1,
           5:0
           }

trialattrs_file = os.path.join(results_base, "trialattrs.csv")
trialattrs_df = pd.read_csv(trialattrs_file)

def get_direction(trial_num):
    return "moving_left" if trial_num % 2 == 1 else "moving_right"

conditions = ["all", "reach", "transport"]

# -------------------- LOOP OVER CONDITIONS --------------------
for cond in conditions:

    all_trials = []

    # -------------------- LOAD TRIAL FIXATION DATA --------------------
    for block_id in blocks:
        block_folder = os.path.join(results_base, f"Block_{block_id}_results", cond)

        # skip if folder doesn't exist (important safety)
        if not os.path.exists(block_folder):
            continue

        for trial_file in sorted(
                glob.glob(os.path.join(block_folder, f"fixation_metrics_block_{block_id}_trial_*.csv")),
                key=lambda x: int(re.search(r'_trial_(\d+)\.csv$', x).group(1))
        ):
            trial_num = int(re.search(r'_trial_(\d+)\.csv$', trial_file).group(1))

            df = pd.read_csv(trial_file)
            df['block'] = block_id
            df['weight'] = weights[block_id]
            df['trial'] = trial_num
            df['direction'] = get_direction(trial_num)

            if direction_filter != "all" and df['direction'].iloc[0] != f"moving_{direction_filter}":
                continue

            all_trials.append(df)

    if len(all_trials) == 0:
        print(f"No trial files found for condition '{cond}'")
        continue

    # -------------------- COMBINE INTO LONG FORMAT --------------------
    long_df = pd.concat(all_trials, ignore_index=True)

    # Merge dropped status
    long_df['trial_for_merge'] = long_df['trial'] - 1

    long_df = long_df.merge(
        trialattrs_df[['block','trial','dropped?']],
        left_on=['block','trial_for_merge'],
        right_on=['block','trial'],
        how='left'
    )

    long_df = long_df.drop(columns=['trial_for_merge','trial_y']) \
                     .rename(columns={'trial_x':'trial'})

    # -------------------- CALCULATE METRICS --------------------
    long_df['total_fix_duration'] = long_df['avg_fix_dur_sec'] * long_df['fixation_count']

    trial_total = long_df.groupby(['block','trial'])['total_fix_duration'].transform('sum')
    long_df['duration'] = trial_total

    long_df['percentage_fix'] = long_df['total_fix_duration'] / long_df['duration'] * 100

    # -------------------- REORDER COLUMNS --------------------
    columns_order = [
        'block', 'weight', 'trial', 'direction', 'duration', 'dropped?',
        'tag_id', 'fixation_count', 'avg_fix_dur_sec',
        'total_fix_duration', 'percentage_fix'
    ]
    long_df = long_df[columns_order]

    # -------------------- SAVE --------------------
    long_csv_path = os.path.join(output_dir, f"fixation_metrics_long_{cond}.csv")
    long_df.to_csv(long_csv_path, index=False)

    print(f"Saved: {long_csv_path}")