import cv2
import csv
import math
import re
import os
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from pupil_apriltags import Detector

# ------------------------ PATHS -----------------------------
for block_id in [0,1,2,3,4,5]:
    print(f"Block: {block_id}")

    subject_id = "subject_016"
    REPROCESS_ONLY = False  # True = skip video/tag detection

    print(f"Subject: {subject_id}")

    dir_path = f"data/{subject_id}/day1"
    os.makedirs(dir_path, exist_ok=True)
    results_dir = os.path.join(dir_path, f"Block_{block_id}_results")
    os.makedirs(results_dir, exist_ok=True)

    # Inputs
    raw_video_path = f"{dir_path}/scene_raw_{block_id}.avi"
    gaze_csv_path = f"{dir_path}/gaze_data_{block_id}.csv"

    # Outputs
    combined_csv_path = os.path.join(results_dir, f"combined_gaze_tag_data_wide_block_{block_id}.csv")
    interpolated_csv_path = os.path.join(results_dir, f"combined_gaze_tag_data_wide_interpolated_block_{block_id}.csv")
    tag_csv_path = os.path.join(results_dir, f"tag_positions_block_{block_id}.csv")
    annotated_video_path = os.path.join(results_dir, f"scene_with_gaze_tags_block_{block_id}.avi")
    gaze_on_tag_csv = os.path.join(results_dir, f"gaze_on_tag_vector_block_{block_id}.csv")

    # ---------------------- PARAMETERS --------------------------
    FPS = 25
    MAX_INTERP_GAP = 5
    MIN_FIX_FRAMES = 3

    all_tag_ids = [0,2,4,6]
    # TAG Threshold Values (pixel extensions from tag centre or polygon bounds)
    TAG_THRESHOLDS = {
        # tag_id: (left, right, top, bottom)
        0: (100, 100, 200, 100),
        2: (100, 100, 200, 100),
        4: (100, 100, 100, 100),
        6: (300, 100, 100, 100)
    }
    DEFAULT_THRESH = (100, 100, 100, 100)

    # -------------------- FUNCTIONS ----------------------
    def gaze_on_tag_directional(gx, gy, tag, thresholds):
        if math.isnan(gx) or math.isnan(gy):
            return False

        tid = tag['id']
        cx, cy = tag['center']

        left, right, top, bottom = thresholds.get(tid, DEFAULT_THRESH)

        x_min = cx - left
        x_max = cx + right
        y_min = cy - top
        y_max = cy + bottom

        return (x_min <= gx <= x_max) and (y_min <= gy <= y_max)

    def euclidean_dist(p1, p2):
        return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5

    def print_progress(current, total, prefix="Processing"):
        percent = 100 * current / total
        print(f"\r{prefix}: {current}/{total} ({percent:.1f}%)", end="")
        if current == total:
            print("")

    # -------------------- APRILTAG DETECTOR ----------------------
    at_detector = Detector(
        families="tag36h11",
        nthreads=1,
        quad_decimate=1.0,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0
    )

    if not REPROCESS_ONLY:
        # -------------------- VIDEO INFO --------------------------
        cap = cv2.VideoCapture(raw_video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(annotated_video_path, fourcc, fps, (width, height))

        # -------------------- LOAD GAZE DATA ----------------------
        gaze_df = pd.read_csv(gaze_csv_path)

        gaze_x = gaze_df['gaze_x'].replace(["", "None"], np.nan).astype(float).to_numpy()
        gaze_y = gaze_df['gaze_y'].replace(["", "None"], np.nan).astype(float).to_numpy()
        gaze_times = gaze_df['system_time'].astype(float).to_numpy()

        frames = np.arange(total_frames)

        # gaze arrays match video length
        gaze_x = gaze_x[:total_frames]
        gaze_y = gaze_y[:total_frames]
        gaze_times = gaze_times[:total_frames]

        # pad if gaze is shorter than video
        if len(gaze_x) < total_frames:
            pad_len = total_frames - len(gaze_x)
            gaze_x = np.concatenate([gaze_x, np.full(pad_len, np.nan)])
            gaze_y = np.concatenate([gaze_y, np.full(pad_len, np.nan)])
            gaze_times = np.concatenate([gaze_times, np.full(pad_len, np.nan)])

        print("Gaze Data Loaded")

        # -------------------- LOAD TRIAL FILES ----------------------
        trial_files = sorted(
            [os.path.join(dir_path, f)
             for f in os.listdir(dir_path)
             if re.match(rf'^{block_id}_(\d+)\.csv$', f)],
            key=lambda x: int(re.search(r'_(\d+)\.csv$', x).group(1))
        )
        print("Trial Files Loaded")

        # -------------------- BUILD TRIAL ACTIVE & TRIAL NUMBER ----------------------
        trial_active = np.zeros(total_frames, dtype=int)
        trial_number = np.full(total_frames, np.nan)

        for i, trial_file in enumerate(trial_files):
            df = pd.read_csv(trial_file)

            # only rows where TimeCam has valid number
            valid_times = df['TimeCam'].dropna()
            if len(valid_times) == 0:
                continue

            start_time = valid_times.iloc[0]
            end_time = valid_times.iloc[-1]

            mask = (~np.isnan(gaze_times)) & (gaze_times >= start_time) & (gaze_times <= end_time)
            trial_active[mask] = 1
            trial_number[mask] = i

        # -------------------- INTERPOLATE GAZE ----------------------
        def interpolate_with_gap_limit(arr, max_gap):
            s = pd.Series(arr)
            is_nan = s.isna()
            groups = (is_nan != is_nan.shift()).cumsum()

            for g in groups[is_nan].unique():
                idxs = s[groups == g].index

                if len(idxs) <= max_gap:
                    start = idxs[0] - 1
                    end = idxs[-1] + 1

                    if start >= 0 and end < len(s):
                        if not np.isnan(s[start]) and not np.isnan(s[end]):
                            s.loc[idxs] = np.interp(
                                idxs,
                                [start, end],
                                [s[start], s[end]]
                            )
            return s.to_numpy()

        gaze_x = interpolate_with_gap_limit(gaze_x, MAX_INTERP_GAP)
        gaze_y = interpolate_with_gap_limit(gaze_y, MAX_INTERP_GAP)

        print("Gaze Interpolated")

        # -------------------- CREATE CSVs ----------------
        wide_header = ['frame_idx','timestamp','gaze_x','gaze_y','trial_active','trial_number']
        for tid in all_tag_ids:
            wide_header += [
                f'tag{tid}_center_x', f'tag{tid}_center_y',
                f'tag{tid}_corner1_x', f'tag{tid}_corner1_y',
                f'tag{tid}_corner2_x', f'tag{tid}_corner2_y',
                f'tag{tid}_corner3_x', f'tag{tid}_corner3_y',
                f'tag{tid}_corner4_x', f'tag{tid}_corner4_y'
            ]

        combined_f = open(combined_csv_path, 'w', newline='')
        combined_writer = csv.writer(combined_f)
        combined_writer.writerow(wide_header)

        tag_f = open(tag_csv_path, 'w', newline='')
        tag_writer = csv.writer(tag_f)
        tag_writer.writerow([
            'frame_idx','timestamp','tag_id','center_x','center_y',
            'corner1_x','corner1_y','corner2_x','corner2_y',
            'corner3_x','corner3_y','corner4_x','corner4_y'
        ])

        # -------------------- MAIN LOOP --------------------------
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for frame_idx in range(total_frames):
            print_progress(frame_idx + 1, total_frames, prefix="Video frames")
            ret, frame = cap.read()
            if not ret:
                break

            gx, gy = gaze_x[frame_idx], gaze_y[frame_idx]
            ta = trial_active[frame_idx]
            timestamp = gaze_times[frame_idx]

            row = [frame_idx, timestamp, gx, gy, ta, trial_number[frame_idx]] + [np.nan]*(len(all_tag_ids)*10)
            tags = at_detector.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))

            for tag in tags:
                if tag.tag_id not in all_tag_ids:
                    continue

                idx = all_tag_ids.index(tag.tag_id)
                start = 6 + idx*10
                cx, cy = tag.center
                corners = tag.corners.astype(int)

                row[start:start+10] = [cx, cy, *corners.flatten()]
                tag_writer.writerow([frame_idx,timestamp,tag.tag_id,cx,cy,*corners.flatten()])

                for i in range(4):
                    cv2.line(frame, tuple(corners[i-1]), tuple(corners[i]), (0,255,0), 2)
                cv2.circle(frame, (int(cx),int(cy)), 4, (0,0,255), -1)

            if not np.isnan(gx) and not np.isnan(gy):
                cv2.circle(frame, (int(gx),int(gy)), 20, (0,0,255), 3)

            # overlay trial number in top-left corner
            tn = trial_number[frame_idx]
            trial_text = f"Trial: {int(tn)}" if not np.isnan(tn) else "Trial: NaN"
            cv2.putText(frame, trial_text, (20, 40),  # position
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA)  # line type
            combined_writer.writerow(row)
            out.write(frame)

        cap.release()
        out.release()
        combined_f.close()
        tag_f.close()

        # -------------------- TAG INTERPOLATION -------------------
        df = pd.read_csv(combined_csv_path)
        tag_cols = [c for c in df.columns if c.startswith('tag')]
        tag_ids = sorted(set(int(c.split('_')[0][3:]) for c in tag_cols))

        for idx, tid in enumerate(tag_ids, start=1):
            print_progress(idx, len(tag_ids), prefix="Interpolating tags")
            for attr in ['center_x','center_y',
                         'corner1_x','corner1_y',
                         'corner2_x','corner2_y',
                         'corner3_x','corner3_y',
                         'corner4_x','corner4_y']:
                col = f'tag{tid}_{attr}'
                if col in df:
                    s = df[col]
                    mask = s.notna().astype(int)
                    groups = (mask.diff() != 0).cumsum()
                    for g in groups.unique():
                        idxs = groups[groups==g].index
                        if len(idxs) <= MAX_INTERP_GAP:
                            df.loc[idxs, col] = s.loc[idxs].interpolate()
        df.to_csv(interpolated_csv_path, index=False)

    else:
        print("Skipping video + tag detection, using existing interpolated file")

        # still need trial_files + gaze_times
        gaze_df = pd.read_csv(gaze_csv_path)
        gaze_times = gaze_df['system_time'].astype(float).to_numpy()

        trial_files = sorted(
            [os.path.join(dir_path, f)
             for f in os.listdir(dir_path)
             if re.match(rf'^{block_id}_(\d+)\.csv$', f)],
            key=lambda x: int(re.search(r'_(\d+)\.csv$', x).group(1))
        )

    # ALWAYS load interpolated data
    df = pd.read_csv(interpolated_csv_path)

    all_dir = os.path.join(results_dir, "all")
    reach_dir = os.path.join(results_dir, "reach")
    transport_dir = os.path.join(results_dir, "transport")

    os.makedirs(all_dir, exist_ok=True)
    os.makedirs(reach_dir, exist_ok=True)
    os.makedirs(transport_dir, exist_ok=True)

    # -------------------- GAZE ON TAG VECTOR -------------------
    frame_rows = {}
    with open(interpolated_csv_path,'r') as f:
        reader = csv.DictReader(f)
        tag_pattern = re.compile(r'tag(\d+)_center_x')
        tag_ids = sorted(int(tag_pattern.match(c).group(1))
                         for c in reader.fieldnames if tag_pattern.match(c))

        for row in reader:
            frame = int(row['frame_idx'])
            gx = float(row['gaze_x']) if row['gaze_x'] not in ("", "None") else float('nan')
            gy = float(row['gaze_y']) if row['gaze_y'] not in ("", "None") else float('nan')
            ta = int(row['trial_active']) if 'trial_active' in row else 0

            tags_list = []
            for tid in tag_ids:
                try:
                    corners = [(float(row[f'tag{tid}_corner{i}_x']),
                                float(row[f'tag{tid}_corner{i}_y'])) for i in range(1,5)]
                    if all(not math.isnan(x) for p in corners for x in p):
                        tags_list.append({'id':tid,'corners':corners,
                                          'center':(float(row[f'tag{tid}_center_x']),
                                                    float(row[f'tag{tid}_center_y']))})
                except:
                    pass
            frame_rows[frame] = {'gaze':(gx,gy),'tags':tags_list,'trial_active':ta}

    max_frame = max(frame_rows) if frame_rows else 0
    gaze_lookup = {}
    closest_tag_lookup = {}

    gaze_on_tag_trial_csv = os.path.join(results_dir,f"gaze_on_tag_vector_with_trial_block_{block_id}.csv")
    with open(gaze_on_tag_trial_csv,'w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame_idx','trial_active','gaze_on_tags','closest_tag_id','distance_to_closest'])
        for frame in range(max_frame+1):
            data = frame_rows.get(frame,{'gaze':(np.nan,np.nan),'tags':[],'trial_active':0})
            gx, gy = data['gaze']
            ta = data['trial_active']
            looked_tags = []
            closest = None
            min_d = float('inf')

            for tag in data['tags']:
                if gaze_on_tag_directional(gx, gy, tag, TAG_THRESHOLDS):
                    looked_tags.append(tag['id'])
                d = euclidean_dist((gx,gy), tag['center'])
                if d < min_d:
                    min_d, closest = d, tag['id']

            writer.writerow([
                frame,
                ta,
                looked_tags if looked_tags else None,
                closest,
                min_d if closest else np.nan
            ])
            gaze_lookup[frame] = looked_tags
            closest_tag_lookup[frame] = closest

    # -------------------- SPLIT BY TRIAL -------------------
    trial_blocks = []

    for trial_file in trial_files:
        df_trial = pd.read_csv(trial_file)

        valid_rows = df_trial.dropna(subset=['TimeCam'])
        if len(valid_rows) == 0:
            continue

        trial_data = {
            "all": [],
            "reach": [],
            "transport": []
        }

        for _, row in valid_rows.iterrows():
            t = row['TimeCam']
            picked = row['PickedUp?']

            frame_idx = np.where((~np.isnan(gaze_times)) & (gaze_times >= t))[0]
            if len(frame_idx) == 0:
                continue

            f = frame_idx[0]

            trial_data["all"].append(f)

            if picked == 0:
                trial_data["reach"].append(f)
            elif picked == 1:
                trial_data["transport"].append(f)

        trial_blocks.append(trial_data)

    # Per-trial gaze-on-tag CSVs and fixation metrics
    for i, trial_dict in enumerate(trial_blocks, start=1):

        for condition, frames_list in trial_dict.items():

            if len(frames_list) == 0:
                continue

            if condition == "all":
                out_dir = all_dir
            elif condition == "reach":
                out_dir = reach_dir
            else:
                out_dir = transport_dir
            trial_frames = frames_list
            trial_gaze = [
                closest_tag_lookup[f] if gaze_lookup[f] else None
                for f in trial_frames
            ]
            trial_duration_sec = len(trial_frames) / FPS

            trial_csv_path = os.path.join(out_dir, f"gaze_on_tag_block_{block_id}_trial_{i}.csv")
            with open(trial_csv_path,'w',newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['frame_idx','gaze_on_tag'])
                for f_idx, val in zip(trial_frames, trial_gaze):
                    writer.writerow([f_idx, val])

            # Fixation metrics
            frames_list = trial_frames
            tags_list = trial_gaze
            fixations = []
            if tags_list:
                current = tags_list[0]
                start = frames_list[0]
                for j in range(1,len(tags_list)):
                    if tags_list[j] != current:
                        dur = frames_list[j-1] - start + 1
                        if dur >= MIN_FIX_FRAMES:
                            fixations.append((current,dur))
                        current, start = tags_list[j], frames_list[j]
                dur = frames_list[-1] - start + 1
                if dur >= MIN_FIX_FRAMES:
                    fixations.append((current,dur))

            fix_count = defaultdict(int)
            fix_dur = defaultdict(int)
            for t,d in fixations:
                fix_count[t]+=1
                fix_dur[t]+=d

            raw_counts = Counter(tags_list)
            raw_pct = {k:(v/len(tags_list))*100 for k,v in raw_counts.items()}

            trial_metrics_csv = os.path.join(out_dir, f"fixation_metrics_block_{block_id}_trial_{i}.csv")
            with open(trial_metrics_csv,'w',newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'tag_id',
                    'fixation_count',
                    'avg_fix_dur_sec',
                    'percentage_raw_gaze_time',
                    'trial_duration_sec'
                ])

                for t in fix_count:
                    writer.writerow([
                        t if t else 'None',
                        fix_count[t],
                        (fix_dur[t] / fix_count[t]) / FPS,
                        raw_pct.get(t, 0),
                        trial_duration_sec
                    ])
