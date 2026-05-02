import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import pingouin as pg
import warnings
from matplotlib.colors import to_rgb
warnings.filterwarnings('ignore')

# -------------------- CONFIG --------------------

CONDITION  = "reach"   # "all", "reach", "transport"

data_path  = f"data/population_fixation_data{'_' + CONDITION if CONDITION != 'all' else ''}.csv"
output_dir = f"data/analysis_results_{CONDITION}"
os.makedirs(output_dir, exist_ok=True)

AOI_MAP     = {4: "object", 6: "hand", 2: "destination"}
AOI_COLOURS = {"hand": "#E63946", "object": "#457B9D", "destination": "#2A9D8F",
               "none": "#AAAAAA", "held_object": "#9B5DE5"}

if CONDITION == "reach":
    AOIS = ["hand", "object", "none"]
elif CONDITION == "transport":
    AOIS = ["held_object", "destination", "none"]
else:
    AOIS = ["hand", "object", "destination", "none"]

BLOCKS = [0, 1, 2, 3, 4, 5]
ALPHA  = 0.05

print(f"Condition: {CONDITION.upper()}")
print(f"Data:      {data_path}")
print(f"Output:    {output_dir}")
print()

# -------------------- LOAD + CLEAN --------------------

df = pd.read_csv(data_path)

df = df[df["direction"] == "moving_left"].copy()
df = df[(df["dropped?"] != 1) & (df["flag"] != 1)].copy()
df["aoi"] = df["tag_id"].map(AOI_MAP)
df["aoi"] = df["aoi"].fillna("none")
df = df[~((df["tag_id"] == 0) & df["tag_id"].notna())].copy()

if CONDITION == "transport":
    df["aoi"] = df["aoi"].replace({"hand": "held_object", "object": "held_object"})

print(f"Loaded {len(df)} rows across {df['subject_id'].nunique()} subjects (moving_left only)")
print(f"Blocks:  {sorted(df['block'].unique())}")
print(f"AOIs:    {sorted(df['aoi'].unique())}")
print()

# -------------------- TRIAL-LEVEL AGGREGATION --------------------
# held_object: hand + object rows already remapped, summing is correct

trial_raw = (
    df.groupby(["subject_id", "block", "trial", "weight", "aoi"])
    .agg(
        fixations_per_sec  = ("fixation_count",  "sum"),
        avg_fix_dur_sec = ("avg_fix_dur_sec", "mean"),
        percentage_fix  = ("percentage_fix",  "sum"),
        duration        = ("duration",        "mean"),
    )
    .reset_index()
)

trial_raw["fixations_per_sec"] = trial_raw["fixations_per_sec"] / trial_raw["duration"]

# pre-fill copy for correlations — excludes zero-fixation trials per AOI
trial_raw_corr = trial_raw.copy()

# fill zero rows for AOIs not fixated in a given trial
# avg_fix_dur_sec stays NaN where there were no fixations (undefined)
trial_keys = trial_raw[["subject_id", "block", "trial", "weight", "duration"]].drop_duplicates()
aoi_frame  = pd.DataFrame({"aoi": AOIS})
full_index = trial_keys.merge(aoi_frame, how="cross")

trial_raw = full_index.merge(
    trial_raw[["subject_id", "block", "trial", "weight", "aoi",
               "fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]],
    on=["subject_id", "block", "trial", "weight", "aoi"],
    how="left",
)

trial_raw["fixations_per_sec"] = trial_raw["fixations_per_sec"].fillna(0)
trial_raw["percentage_fix"]    = trial_raw["percentage_fix"].fillna(0)

# -------------------- SUBJECT x BLOCK x AOI AGGREGATION --------------------

agg = (
    trial_raw.groupby(["subject_id", "block", "aoi"])
    .agg(
        fixations_per_sec  = ("fixations_per_sec",  "mean"),
        avg_fix_dur_sec = ("avg_fix_dur_sec", "mean"),
        percentage_fix  = ("percentage_fix",  "mean"),
        completion_time = ("duration",        "mean"),
    )
    .reset_index()
)

agg_block = (
    trial_raw.groupby(["subject_id", "block"])
    .agg(completion_time=("duration", "mean"))
    .reset_index()
)

agg_weight = (
    trial_raw.groupby(["subject_id", "weight", "aoi"])
    .agg(
        fixations_per_sec  = ("fixations_per_sec",  "mean"),
        avg_fix_dur_sec = ("avg_fix_dur_sec", "mean"),
        percentage_fix  = ("percentage_fix",  "mean"),
    )
    .reset_index()
)

agg_weight_time = (
    trial_raw.groupby(["subject_id", "weight"])
    .agg(completion_time=("duration", "mean"))
    .reset_index()
)

trial_level      = trial_raw.rename(columns={"duration": "completion_time"})
trial_level_corr = trial_raw_corr.rename(columns={"duration": "completion_time"})

# -------------------- HELPER FUNCTIONS --------------------

def pivot_for_rm(data, subject_col, within_col, value_col):
    return data.pivot_table(index=subject_col, columns=within_col, values=value_col)

def shapiro_table(data, subject_col, within_col, value_col, label):
    rows = []
    for level in sorted(data[within_col].unique()):
        vals = data.loc[data[within_col] == level, value_col].dropna()
        if len(vals) >= 3:
            stat, p = stats.shapiro(vals)
            rows.append({"level": level, "n": len(vals), "W": round(stat,4),
                         "p": round(p,4), "normal": p > ALPHA})
    result = pd.DataFrame(rows)
    print(f"\n  Shapiro-Wilk [{label}]")
    print(result.to_string(index=False))
    return result

def run_omnibus(wide_df, label):
    long = (wide_df.reset_index()
            .melt(id_vars="subject_id", var_name="level", value_name="value")
            .dropna(subset=["value"]))
    long["level"] = long["level"].astype(str)

    normality  = shapiro_table(long, "subject_id", "level", "value", label)
    all_normal = normality["normal"].all() if len(normality) > 0 else False

    print(f"\n  >>> {label}: {'RM-ANOVA' if all_normal else 'Friedman'}")

    if all_normal:
        try:
            res = pg.rm_anova(data=long, dv="value", within="level",
                              subject="subject_id", detailed=True)
            p_col  = next((c for c in res.columns if c.lower() in ("p-unc","p_unc","punc","p")), None)
            es_col = next((c for c in res.columns if c.lower() in ("np2","eta_sq","eta2","n2","ng2")), None)
            if p_col is None:
                raise KeyError(f"Cannot find p-value column in: {list(res.columns)}")
            print(res.to_string(index=False))
            source_row = res[res["Source"] == "level"]
            sig = float(source_row[p_col].values[0]) < ALPHA
            return "anova", res, sig
        except Exception as e:
            print(f"  RM-ANOVA failed ({e}), falling back to Friedman")

    groups  = [wide_df[c].dropna().values for c in wide_df.columns]
    min_len = min(len(g) for g in groups)
    groups  = [g[:min_len] for g in groups]
    if len(groups) < 3:
        print(f"  Skipping — fewer than 3 levels ({len(groups)} found), cannot run Friedman")
        return "friedman", {"stat": np.nan, "p": np.nan, "kendall_w": np.nan}, False
    stat, p = stats.friedmanchisquare(*groups)
    n, k    = min_len, len(groups)
    w       = stat / (n * (k-1)) if n*(k-1) > 0 else np.nan
    print(f"  χ²={stat:.3f}  p={p:.4f}  Kendall's W={w:.3f}")
    return "friedman", {"stat": stat, "p": p, "kendall_w": w}, p < ALPHA

def posthoc(wide_df, test_used, label):
    print(f"\n  Post-hoc [{label}]")
    cols   = list(wide_df.columns)
    pairs  = [(cols[i], cols[j]) for i in range(len(cols)) for j in range(i+1, len(cols))]
    n_comparisons = len(pairs)
    rows   = []
    for (a, b) in pairs:
        paired = wide_df[[a, b]].dropna()
        x, y = paired[a].values, paired[b].values
        if test_used == "anova":
            stat, p_raw = stats.ttest_rel(x, y)
        else:
            try:
                stat, p_raw = stats.wilcoxon(x, y)
            except ValueError:
                stat, p_raw = np.nan, 1.0
        p_bonf = min(p_raw * n_comparisons, 1.0)
        rows.append({"pair": f"{a} vs {b}", "stat": round(stat,3),
                     "p_raw": round(p_raw,4),
                     "p_bonf": round(p_bonf,4),
                     "sig": p_bonf < ALPHA})
    ph_df = pd.DataFrame(rows)
    print(ph_df.to_string(index=False))
    return ph_df

# -------------------- 1. PRIMARY: CHANGE OVER BLOCKS --------------------

print("=" * 65)
print(f"1. PRIMARY ANALYSIS — CHANGE OVER BLOCKS [{CONDITION.upper()}]")
print("=" * 65)

primary_results = {}

wide = pivot_for_rm(agg_block, "subject_id", "block", "completion_time").dropna()
wide.columns.name = None
test, res, sig = run_omnibus(wide, "Completion Time ~ Block")
primary_results["completion_time"] = {"test": test, "result": res, "sig": sig, "wide": wide}
if sig:
    ct_posthoc_df = posthoc(wide, test, "Completion Time")
    ct_posthoc_df.to_csv(os.path.join(output_dir, "completion_time_posthoc.csv"), index=False)
    print("  Saved: completion_time_posthoc.csv")
else:
    posthoc(wide, test, "Completion Time")

for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = agg[agg["aoi"]==aoi][["subject_id","block",metric]].dropna()
        wide = pivot_for_rm(data_sub, "subject_id", "block", metric).dropna()
        wide.columns.name = None
        if wide.shape[1] < 2: continue
        label = f"{metric} [{aoi}] ~ Block"
        test, res, sig = run_omnibus(wide, label)
        primary_results[f"{metric}_{aoi}"] = {"test": test, "result": res, "sig": sig, "wide": wide}
        if sig: posthoc(wide, test, label)

# -------------------- 2. SECONDARY: AOI DIFFERENCES IN % FIXATION --------------------

print("\n" + "=" * 65)
print(f"2. SECONDARY — AOI DIFFERENCES IN % FIXATION [{CONDITION.upper()}]")
print("=" * 65)

aoi_results = {}
aoi_omnibus_rows = []
aoi_posthoc_rows = []

for block_id in BLOCKS:
    data_sub = (agg[agg["block"]==block_id][["subject_id","aoi","percentage_fix"]]
                .dropna()
                .pivot_table(index="subject_id", columns="aoi", values="percentage_fix")
                .dropna())
    data_sub.columns.name = None
    if data_sub.shape[1] < 2: continue
    label = f"AOI % fixation — Block {block_id}"
    test, res, sig = run_omnibus(data_sub, label)
    aoi_results[block_id] = {"test": test, "result": res, "sig": sig}

    if test == "anova":
        p_col  = next((c for c in res.columns if c.lower() in ("p-unc","p_unc","punc","p")), None)
        es_col = next((c for c in res.columns if c.lower() in ("np2","eta_sq","eta2","n2","ng2")), None)
        row_r  = res[res["Source"]=="level"]
        aoi_omnibus_rows.append({
            "block": block_id, "test": "RM-ANOVA",
            "stat":        round(float(row_r["F"].values[0]),3) if len(row_r) else np.nan,
            "p":           round(float(row_r[p_col].values[0]),4) if (len(row_r) and p_col) else np.nan,
            "effect_size": round(float(row_r[es_col].values[0]),3) if (len(row_r) and es_col) else np.nan,
            "effect_type": "ng2", "sig": sig
        })
    else:
        aoi_omnibus_rows.append({
            "block": block_id, "test": "Friedman",
            "stat":        round(res["stat"],3) if not np.isnan(res["stat"]) else np.nan,
            "p":           round(res["p"],4) if not np.isnan(res["p"]) else np.nan,
            "effect_size": round(res["kendall_w"],3) if not np.isnan(res["kendall_w"]) else np.nan,
            "effect_type": "Kendall's W", "sig": sig
        })

    if sig:
        ph_df = posthoc(data_sub, test, label)
        ph_df.insert(0, "block", block_id)
        ph_df.insert(1, "test", test)
        aoi_posthoc_rows.append(ph_df)

pd.DataFrame(aoi_omnibus_rows).to_csv(os.path.join(output_dir, "secondary_aoi_omnibus.csv"), index=False)
if aoi_posthoc_rows:
    pd.concat(aoi_posthoc_rows, ignore_index=True).to_csv(
        os.path.join(output_dir, "secondary_aoi_posthoc.csv"), index=False)
print("  Saved: secondary_aoi_omnibus.csv")
print("  Saved: secondary_aoi_posthoc.csv")

# -------------------- 3. SPEARMAN CORRELATIONS --------------------
# correlations use pre-fill data — zero-fixation trials excluded per AOI

print("\n" + "=" * 65)
print(f"3. SPEARMAN CORRELATIONS — COMPLETION TIME vs GAZE [{CONDITION.upper()}]")
print("    (correlations exclude zero-fixation trials per AOI)")
print("=" * 65)

corr_rows = []
for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = trial_level_corr[trial_level_corr["aoi"]==aoi][["completion_time",metric]].dropna()
        if len(data_sub) < 5: continue
        r, p = stats.spearmanr(data_sub["completion_time"], data_sub[metric])
        sig_str = "*" if p < ALPHA else ""
        print(f"  {aoi:12s}  {metric:22s}  r={r:+.3f}  p={p:.4f}  {sig_str}")
        corr_rows.append({"aoi": aoi, "metric": metric, "spearman_r": round(r,4),
                          "p": round(p,4), "sig": p < ALPHA})

corr_df = pd.DataFrame(corr_rows)

# -------------------- 4. WEIGHT CONDITION ANALYSIS --------------------

print("\n" + "=" * 65)
print(f"4. WEIGHT CONDITION ANALYSIS [{CONDITION.upper()}]")
print("=" * 65)

print("\n  --- Completion Time ~ Weight ---")
wide = pivot_for_rm(agg_weight_time, "subject_id", "weight", "completion_time").dropna()
wide.columns.name = None
if wide.shape[1] >= 2:
    test, res, sig = run_omnibus(wide, "Completion Time ~ Weight")
    if sig: posthoc(wide, test, "Completion Time ~ Weight")

for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = (agg_weight[agg_weight["aoi"]==aoi][["subject_id","weight",metric]]
                    .dropna())
        wide = pivot_for_rm(data_sub, "subject_id", "weight", metric).dropna()
        wide.columns.name = None
        if wide.shape[1] < 2: continue
        label = f"{metric} [{aoi}] ~ Weight"
        test, res, sig = run_omnibus(wide, label)
        if sig: posthoc(wide, test, label)

# -------------------- STATS SUMMARY --------------------

summary_rows = []
for key, res in primary_results.items():
    r = res["result"]
    if res["test"] == "anova":
        row_r  = r.loc[r["Source"]=="level"]
        p_col  = next((c for c in r.columns if c.lower() in ("p-unc","p_unc","punc","p")), None)
        es_col = next((c for c in r.columns if c.lower() in ("np2","eta_sq","eta2","n2","ng2")), None)
        summary_rows.append({
            "metric": key, "test": "RM-ANOVA",
            "stat":        round(float(row_r["F"].values[0]),3) if len(row_r) else np.nan,
            "p":           round(float(row_r[p_col].values[0]),4) if (len(row_r) and p_col) else np.nan,
            "effect_size": round(float(row_r[es_col].values[0]),3) if (len(row_r) and es_col) else np.nan,
            "effect_type": "partial eta²"
        })
    else:
        summary_rows.append({
            "metric": key, "test": "Friedman",
            "stat":        round(r["stat"],3),
            "p":           round(r["p"],4),
            "effect_size": round(r["kendall_w"],3),
            "effect_type": "Kendall's W"
        })

pd.DataFrame(summary_rows).to_csv(os.path.join(output_dir,"stats_summary.csv"), index=False)
corr_df.to_csv(os.path.join(output_dir,"correlation_results.csv"), index=False)
print(f"\nStats summary saved to {output_dir}/")

# -------------------- PLOTS --------------------

print("\nGenerating plots...")
sns.set_style("whitegrid")
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11})
COND_LABEL = CONDITION.capitalize()
n_aois = len(AOIS)

fig, ax = plt.subplots(figsize=(8, 5))
bs = agg_block.groupby("block")["completion_time"].agg(["mean","sem"]).reset_index()
ax.errorbar(bs["block"], bs["mean"], yerr=bs["sem"],
            marker='o', linewidth=2, capsize=4, color="#E63946")
ax.set_xlabel("Block"); ax.set_ylabel("Completion Time (s)")
ax.set_title(f"Completion Time Across Blocks — {COND_LABEL} (Mean ± SE)", fontweight="bold")
ax.set_xticks(BLOCKS)
plt.tight_layout()
plt.savefig(os.path.join(output_dir,"plot_completion_time.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_completion_time.png")

fig, axes = plt.subplots(1, n_aois, figsize=(5*n_aois, 5))
axes = np.array(axes).flatten()
for ax, aoi in zip(axes, AOIS):
    data_sub = (agg[agg["aoi"]==aoi]
                .groupby(["subject_id","block"])["percentage_fix"].mean().reset_index())
    bs = data_sub.groupby("block")["percentage_fix"].agg(["mean","sem"]).reset_index()
    ax.errorbar(bs["block"], bs["mean"], yerr=bs["sem"],
                marker='o', linewidth=2, capsize=4, color=AOI_COLOURS[aoi])
    ax.set_title(f"{aoi.capitalize()}")
    ax.set_xlabel("Block"); ax.set_ylabel("% Fixation Time")
    ax.set_xticks(BLOCKS)
plt.suptitle(f"% Fixation Time per AOI Across Blocks — {COND_LABEL} (Mean ± SE)", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(output_dir,"plot_aoi_lines.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_aoi_lines.png")

fig, ax = plt.subplots(figsize=(9, 6))
for aoi in AOIS:
    colour = AOI_COLOURS[aoi]
    data_sub = (agg[agg["aoi"]==aoi]
                .groupby(["subject_id","block"])["percentage_fix"].mean().reset_index())
    bs = data_sub.groupby("block")["percentage_fix"].agg(["mean","sem"]).reset_index()
    ax.errorbar(bs["block"], bs["mean"], yerr=bs["sem"],
                marker='o', linewidth=2.5, capsize=4,
                color=colour, zorder=2, markersize=7,
                markeredgecolor="white", markeredgewidth=1,
                label=aoi.replace("_", " ").capitalize())
ax.set_xlabel("Block", fontsize=12)
ax.set_ylabel("Mean % Fixation Time", fontsize=12)
ax.set_title(f"Percentage Fixation Time per AOI Across Blocks — {COND_LABEL}",
             fontweight="bold", fontsize=13)
ax.set_xticks(BLOCKS)
ax.legend(title="AOI", fontsize=10, title_fontsize=10, framealpha=0.9)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#DDDDDD", zorder=0)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(os.path.join(output_dir,"plot_aoi_lines_combined.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_aoi_lines_combined.png")

fig, axes = plt.subplots(n_aois, 3, figsize=(15, 4*n_aois))
axes = np.array(axes).reshape(n_aois, 3)
for row_idx, aoi in enumerate(AOIS):
    for col_idx, metric in enumerate(["fixations_per_sec","avg_fix_dur_sec","percentage_fix"]):
        ax = axes[row_idx][col_idx]
        data_sub = trial_level_corr[trial_level_corr["aoi"]==aoi][["completion_time",metric]].dropna()
        if len(data_sub) < 5:
            ax.set_visible(False); continue
        r, p = stats.spearmanr(data_sub["completion_time"], data_sub[metric])
        ax.scatter(data_sub[metric], data_sub["completion_time"],
                   alpha=0.3, color=AOI_COLOURS[aoi], edgecolors="none", s=20)
        m, b = np.polyfit(data_sub[metric], data_sub["completion_time"], 1)
        x_line = np.linspace(data_sub[metric].min(), data_sub[metric].max(), 100)
        ax.plot(x_line, m*x_line+b, color="#333", linewidth=1.5)
        ax.set_xlabel(metric.replace("_"," ").title(), fontsize=9)
        ax.set_ylabel("Completion Time (s)" if col_idx==0 else "", fontsize=9)
        ax.set_title(f"{aoi} — r={r:.3f}, p={p:.3f}{'*' if p<ALPHA else ''}", fontsize=9)
plt.suptitle(f"Spearman Correlations: Completion Time vs Gaze — {COND_LABEL} (trial level)",
             fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(output_dir,"plot_correlations.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_correlations.png")

weight_labels = {0: "0 g", 1: "100 g", 2: "200 g"}
weight_vals   = sorted(agg_weight_time["weight"].unique())
wt_data       = [agg_weight_time[agg_weight_time["weight"]==w]["completion_time"].dropna().values
                 for w in weight_vals]
wt_labels     = [weight_labels.get(w, str(w)) for w in weight_vals]
wt_positions  = list(range(len(weight_vals)))

fig, ax = plt.subplots(figsize=(7, 5))

for subj in agg_weight_time["subject_id"].unique():
    sd = agg_weight_time[agg_weight_time["subject_id"]==subj].sort_values("weight")
    ax.plot(
        [weight_vals.index(w) for w in sd["weight"]],
        sd["completion_time"],
        color="#AAAAAA", alpha=0.4, linewidth=0.9,
        marker="o", markersize=3, markerfacecolor="#AAAAAA",
        markeredgewidth=0, zorder=1,
    )

bp = ax.boxplot(
    wt_data, positions=wt_positions, widths=0.45,
    patch_artist=True, showfliers=False,
    medianprops=dict(color="#E63946", linewidth=2.5, solid_capstyle="round"),
    boxprops=dict(facecolor="white", edgecolor="#444444", linewidth=1.2),
    whiskerprops=dict(color="#666666", linewidth=1.0, linestyle="--"),
    capprops=dict(color="#666666", linewidth=1.2),
    zorder=2,
)

rng = np.random.default_rng(seed=42)
for pos, vals in zip(wt_positions, wt_data):
    jitter = rng.uniform(-0.13, 0.13, size=len(vals))
    ax.scatter(np.full(len(vals), pos) + jitter, vals,
               color="#E63946", alpha=0.6, s=25,
               edgecolors="white", linewidths=0.5, zorder=3)

ax.set_xticks(wt_positions)
ax.set_xticklabels(wt_labels, fontsize=10)
ax.set_xlabel("Weight Condition", fontsize=12)
ax.set_ylabel("Completion Time (s)", fontsize=12)
ax.set_title(f"Completion Time by Weight — {COND_LABEL}", fontweight="bold", fontsize=13)
all_ct = agg_weight_time["completion_time"].dropna()
y_pad  = (all_ct.max() - all_ct.min()) * 0.08
ax.set_ylim(all_ct.min() - y_pad, all_ct.max() + y_pad)
ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#DDDDDD", zorder=0)
ax.set_axisbelow(True)
ax.xaxis.grid(False)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_color("#CCCCCC")
plt.tight_layout()
plt.savefig(os.path.join(output_dir,"plot_weight_completion_time.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_weight_completion_time.png")

fig, axes = plt.subplots(n_aois, 3, figsize=(15, 4*n_aois))
axes = np.array(axes).reshape(n_aois, 3)
for row_idx, aoi in enumerate(AOIS):
    for col_idx, metric in enumerate(["fixations_per_sec","avg_fix_dur_sec","percentage_fix"]):
        ax = axes[row_idx][col_idx]
        data_sub = (agg_weight[agg_weight["aoi"]==aoi]
                    .groupby(["subject_id","weight"])[metric].mean().reset_index())
        ws = data_sub.groupby("weight")[metric].agg(["mean","sem"]).reset_index()
        labels = [weight_labels.get(w, str(w)) for w in ws["weight"]]
        ax.bar(labels, ws["mean"], yerr=ws["sem"], capsize=4,
               color=AOI_COLOURS[aoi], alpha=0.8, edgecolor="white")
        ax.set_title(f"{aoi} — {metric.replace('_',' ')}", fontsize=9)
        ax.set_xlabel("Weight"); ax.set_ylabel("Mean" if col_idx==0 else "")
plt.suptitle(f"Gaze Metrics by Weight Condition per AOI — {COND_LABEL} (Mean ± SE)",
             fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(output_dir,"plot_weight_fixation_metrics.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_weight_fixation_metrics.png")

print(f"\nDone. All outputs in: {output_dir}")

# -------------------- TRIAL SUMMARY --------------------

df_raw = pd.read_csv(data_path)
df_raw = df_raw[df_raw["direction"] == "moving_left"].copy()

trial_id_cols = ["subject_id", "block", "trial"]
df_trials_raw = df_raw.drop_duplicates(subset=trial_id_cols)

total_trials   = len(df_trials_raw)
flagged_trials = int((df_trials_raw["flag"] == 1).sum())
dropped_trials = int((df_trials_raw["dropped?"] == 1).sum())

print(f"\n--- Trial Summary ---")
print(f"Total trials (moving_left):  {total_trials}")
print(f"Flagged (flag=1):            {flagged_trials}")
print(f"Dropped (dropped?=1):        {dropped_trials}")
print(f"Excluded total:              {flagged_trials + dropped_trials}")
print(f"Remaining after exclusion:   {total_trials - flagged_trials - dropped_trials}")

trial_summary = pd.DataFrame([{
    "condition":        CONDITION,
    "total_trials":     total_trials,
    "flagged":          flagged_trials,
    "dropped":          dropped_trials,
    "total_excluded":   flagged_trials + dropped_trials,
    "remaining":        total_trials - flagged_trials - dropped_trials,
}])
trial_summary.to_csv(os.path.join(output_dir, "trial_summary.csv"), index=False)
print(f"  Saved: trial_summary.csv")

drops_per_trial = (
    df_trials_raw.groupby(["subject_id", "block"])
    .agg(n_trials =("trial",    "count"),
         n_dropped=("dropped?", lambda x: (x==1).sum()))
    .reset_index()
)
drops_per_trial["pct_dropped"] = drops_per_trial["n_dropped"] / drops_per_trial["n_trials"] * 100

drops_block = drops_per_trial.groupby("block")["n_dropped"].agg(["mean","sem"]).reset_index()

fig, ax = plt.subplots(figsize=(9, 5))
bs = drops_per_trial.groupby("block")["n_dropped"].agg(["mean","sem"]).reset_index()
ax.bar(bs["block"], bs["mean"], yerr=bs["sem"], capsize=5,
       color="#E63946", edgecolor="white", linewidth=1.2, alpha=0.9, zorder=2)
rng = np.random.default_rng(seed=42)
for b in BLOCKS:
    vals = drops_per_trial[drops_per_trial["block"]==b]["n_dropped"].dropna().values
    jitter = rng.uniform(-0.15, 0.15, size=len(vals))
    ax.scatter(np.full(len(vals), b) + jitter, vals,
               color="white", edgecolors="#E63946", linewidths=0.8,
               alpha=0.8, s=26, zorder=3)
ax.set_xticks(BLOCKS)
ax.set_xticklabels([f"Block {b}" for b in BLOCKS], fontsize=10)
ax.set_xlabel("Block", fontsize=12); ax.set_ylabel("Dropped Trials", fontsize=12)
ax.set_title(f"Dropped Trials per Block — {COND_LABEL}", fontweight="bold", fontsize=13)
all_drop = drops_per_trial["n_dropped"].dropna()
y_top = all_drop.max() + max(all_drop.max() * 0.15, 0.4)
ax.set_ylim(-0.4, y_top)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#DDDDDD", zorder=0)
ax.set_axisbelow(True); ax.xaxis.grid(False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC"); ax.spines["bottom"].set_color("#CCCCCC")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "plot_drops_per_block.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_drops_per_block.png")

df_trials_raw_w = df_raw.drop_duplicates(subset=["subject_id", "block", "trial"])

if "weight" not in df_trials_raw_w.columns:
    weight_lookup = trial_raw[["subject_id","block","trial","weight"]].drop_duplicates()
    df_trials_raw_w = df_trials_raw_w.merge(weight_lookup, on=["subject_id","block","trial"], how="left")

drops_per_trial_w = (
    df_trials_raw_w.groupby(["subject_id", "weight"])
    .agg(n_trials  =("trial",    "count"),
         n_dropped =("dropped?", lambda x: (x==1).sum()))
    .reset_index()
)

drops_weight = drops_per_trial_w.groupby("weight")["n_dropped"].agg(["mean","sem"]).reset_index()

weight_labels_drop = {0: "0 kg", 1: "1 kg", 2: "2 kg"}
weight_vals_drop   = sorted(drops_per_trial_w["weight"].dropna().unique())
wdrop_data         = [drops_per_trial_w[drops_per_trial_w["weight"]==w]["n_dropped"].dropna().values
                      for w in weight_vals_drop]
wdrop_labels       = [weight_labels_drop.get(w, str(w)) for w in weight_vals_drop]
wdrop_positions    = list(range(len(weight_vals_drop)))

fig, ax = plt.subplots(figsize=(6, 5))
ws_drop = drops_per_trial_w.groupby("weight")["n_dropped"].agg(["mean","sem"]).reset_index()
ax.bar(wdrop_positions, ws_drop["mean"], yerr=ws_drop["sem"], capsize=5,
       color="#E63946", edgecolor="white", linewidth=1.2, alpha=0.9, zorder=2)
rng2 = np.random.default_rng(seed=42)
for pos, vals in zip(wdrop_positions, wdrop_data):
    jitter = rng2.uniform(-0.15, 0.15, size=len(vals))
    ax.scatter(np.full(len(vals), pos) + jitter, vals,
               color="white", edgecolors="#E63946", linewidths=0.8,
               alpha=0.8, s=26, zorder=3)
ax.set_xticks(wdrop_positions)
ax.set_xticklabels(wdrop_labels, fontsize=10)
ax.set_xlabel("Weight Condition", fontsize=12); ax.set_ylabel("Dropped Trials", fontsize=12)
ax.set_title(f"Dropped Trials per Weight — {COND_LABEL}", fontweight="bold", fontsize=13)
all_wdrop = drops_per_trial_w["n_dropped"].dropna()
y_top2 = all_wdrop.max() + max(all_wdrop.max() * 0.15, 0.4)
ax.set_ylim(-0.4, y_top2)
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#DDDDDD", zorder=0)
ax.set_axisbelow(True); ax.xaxis.grid(False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC"); ax.spines["bottom"].set_color("#CCCCCC")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "plot_drops_per_weight.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_drops_per_weight.png")

fig, axes = plt.subplots(1, n_aois, figsize=(5*n_aois, 5))
axes = np.array(axes).flatten()
for ax, aoi in zip(axes, AOIS):
    colour = AOI_COLOURS[aoi]
    data_sub = (agg[agg["aoi"]==aoi]
                .groupby(["subject_id","block"])["percentage_fix"].mean().reset_index())
    for subj in data_sub["subject_id"].unique():
        subj_data = data_sub[data_sub["subject_id"]==subj].sort_values("block")
        ax.plot(subj_data["block"], subj_data["percentage_fix"],
                color=colour, alpha=0.2, linewidth=0.8, marker='o',
                markersize=3, zorder=1)
    bs = data_sub.groupby("block")["percentage_fix"].agg(["mean","sem"]).reset_index()
    ax.errorbar(bs["block"], bs["mean"], yerr=bs["sem"],
                marker='o', linewidth=2.5, capsize=4,
                color=colour, zorder=2, markersize=7,
                markeredgecolor="white", markeredgewidth=1)
    if aoi == "held_object":
        ax.set_title("Held Object", fontsize=15)
    elif aoi is None:
        ax.set_title("No AOI", fontsize=15)
    else:
        ax.set_title(f"{aoi.capitalize()}", fontsize=15)
    ax.set_xticks(BLOCKS)
    ax.tick_params(axis="both", labelsize=12)

fig.supxlabel("Block", fontsize=15, fontweight="bold")
fig.supylabel("% Fixation Time", fontsize=15, fontweight="bold")
plt.suptitle(f"Percentage Fixation Time per AOI — {COND_LABEL}",
             fontweight="bold", fontsize=17)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "plot_aoi_lines_individual.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_aoi_lines_individual.png")

fig, ax = plt.subplots(figsize=(8, 5))
for subj in agg_block["subject_id"].unique():
    subj_data = agg_block[agg_block["subject_id"]==subj].sort_values("block")
    ax.plot(subj_data["block"], subj_data["completion_time"],
            color="#E63946", alpha=0.2, linewidth=0.8, marker='o',
            markersize=3, zorder=1)
bs = agg_block.groupby("block")["completion_time"].agg(["mean","sem"]).reset_index()
ax.errorbar(bs["block"], bs["mean"], yerr=bs["sem"],
            marker='o', linewidth=2.5, capsize=4, color="#E63946",
            zorder=2, markersize=7, markeredgecolor="white", markeredgewidth=1)
ax.set_xlabel("Block"); ax.set_ylabel("Completion Time (s)")
ax.set_title(f"Completion Time Across Blocks — {COND_LABEL} (Bold=Mean±SE, Faint=Individual)",
             fontweight="bold")
ax.set_xticks(BLOCKS)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "plot_completion_time_individual.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_completion_time_individual.png")

fig, ax = plt.subplots(figsize=(9, 6))
ACCENT = "#E63946"
subjects = agg_block["subject_id"].unique()
for subj in subjects:
    subj_data = agg_block[agg_block["subject_id"] == subj].sort_values("block")
    ax.plot(subj_data["block"], subj_data["completion_time"],
            color="#AAAAAA", alpha=0.4, linewidth=0.9, marker='o',
            markersize=3, markerfacecolor="#AAAAAA",
            markeredgewidth=0, zorder=1)
block_data = [agg_block[agg_block["block"] == b]["completion_time"].dropna().values for b in BLOCKS]
bp = ax.boxplot(block_data, positions=BLOCKS, widths=0.45,
    patch_artist=True, showfliers=False,
    medianprops=dict(color=ACCENT, linewidth=2.5, solid_capstyle="round"),
    boxprops=dict(facecolor="white", edgecolor="#444444", linewidth=1.2),
    whiskerprops=dict(color="#666666", linewidth=1.0, linestyle="--"),
    capprops=dict(color="#666666", linewidth=1.2),
    zorder=2)
rng = np.random.default_rng(seed=42)
for b, vals in zip(BLOCKS, block_data):
    jitter = rng.uniform(-0.13, 0.13, size=len(vals))
    ax.scatter(np.full(len(vals), b) + jitter, vals,
               color=ACCENT, alpha=0.6, s=25,
               edgecolors="white", linewidths=0.5, zorder=3)
ax.set_xlabel("Block", fontsize=12); ax.set_ylabel("Completion Time (s)", fontsize=12)
ax.set_title(f"Completion Time Across Blocks — {COND_LABEL}", fontweight="bold", fontsize=13)
ax.set_xticks(BLOCKS)
ax.set_xticklabels([f"Block {b}" for b in BLOCKS], fontsize=10)
all_vals = agg_block["completion_time"].dropna()
y_pad = (all_vals.max() - all_vals.min()) * 0.08
ax.set_ylim(all_vals.min() - y_pad, all_vals.max() + y_pad)
ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#DDDDDD", zorder=0)
ax.set_axisbelow(True); ax.xaxis.grid(False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC"); ax.spines["bottom"].set_color("#CCCCCC")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "plot_completion_time_boxplot.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: plot_completion_time_boxplot.png")

# -------------------- WEIGHT ANALYSIS CSV --------------------

weight_rows = []
for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = (agg_weight[agg_weight["aoi"]==aoi][["subject_id","weight",metric]].dropna())
        wide = pivot_for_rm(data_sub, "subject_id", "weight", metric).dropna()
        wide.columns.name = None
        if wide.shape[1] < 2: continue
        long = (wide.reset_index()
                .melt(id_vars="subject_id", var_name="level", value_name="value")
                .dropna(subset=["value"]))
        long["level"] = long["level"].astype(str)
        normality = shapiro_table(long, "subject_id", "level", "value",
                                  f"{metric} [{aoi}] ~ Weight (CSV)")
        all_normal = normality["normal"].all() if len(normality) > 0 else False
        if all_normal:
            try:
                res = pg.rm_anova(data=long, dv="value", within="level",
                                  subject="subject_id", detailed=True)
                p_col  = next((c for c in res.columns if c.lower() in
                               ("p-unc","p_unc","punc","p")), None)
                es_col = next((c for c in res.columns if c.lower() in
                               ("np2","eta_sq","eta2","n2","ng2")), None)
                row_r  = res[res["Source"]=="level"]
                weight_rows.append({
                    "aoi": aoi, "metric": metric, "test": "RM-ANOVA",
                    "stat":        round(float(row_r["F"].values[0]),3) if len(row_r) else np.nan,
                    "p":           round(float(row_r[p_col].values[0]),4) if (len(row_r) and p_col) else np.nan,
                    "effect_size": round(float(row_r[es_col].values[0]),3) if (len(row_r) and es_col) else np.nan,
                    "effect_type": "ng2",
                    "sig": float(row_r[p_col].values[0]) < ALPHA if (len(row_r) and p_col) else False
                })
                continue
            except Exception:
                pass
        groups  = [wide[c].dropna().values for c in wide.columns]
        min_len = min(len(g) for g in groups)
        groups  = [g[:min_len] for g in groups]
        if len(groups) < 3: continue
        stat, p = stats.friedmanchisquare(*groups)
        n, k    = min_len, len(groups)
        w       = stat / (n*(k-1)) if n*(k-1) > 0 else np.nan
        weight_rows.append({
            "aoi": aoi, "metric": metric, "test": "Friedman",
            "stat": round(stat,3), "p": round(p,4),
            "effect_size": round(w,3), "effect_type": "Kendall's W",
            "sig": p < ALPHA
        })

data_sub = agg_weight_time[["subject_id","weight","completion_time"]].dropna()
wide = pivot_for_rm(data_sub, "subject_id", "weight", "completion_time").dropna()
wide.columns.name = None
if wide.shape[1] >= 2:
    long = (wide.reset_index()
            .melt(id_vars="subject_id", var_name="level", value_name="value")
            .dropna(subset=["value"]))
    long["level"] = long["level"].astype(str)
    normality = shapiro_table(long, "subject_id", "level", "value",
                              "Completion Time ~ Weight (CSV)")
    all_normal = normality["normal"].all() if len(normality) > 0 else False

    inserted = False
    if all_normal:
        try:
            res = pg.rm_anova(data=long, dv="value", within="level",
                              subject="subject_id", detailed=True)
            p_col  = next((c for c in res.columns if c.lower() in
                           ("p-unc","p_unc","punc","p")), None)
            es_col = next((c for c in res.columns if c.lower() in
                           ("np2","eta_sq","eta2","n2","ng2")), None)
            row_r  = res[res["Source"]=="level"]
            weight_rows.insert(0, {
                "aoi": "all", "metric": "completion_time", "test": "RM-ANOVA",
                "stat":        round(float(row_r["F"].values[0]),3) if len(row_r) else np.nan,
                "p":           round(float(row_r[p_col].values[0]),4) if (len(row_r) and p_col) else np.nan,
                "effect_size": round(float(row_r[es_col].values[0]),3) if (len(row_r) and es_col) else np.nan,
                "effect_type": "ng2",
                "sig": float(row_r[p_col].values[0]) < ALPHA if (len(row_r) and p_col) else False
            })
            inserted = True
        except Exception:
            pass

    if not inserted:
        groups  = [wide[c].dropna().values for c in wide.columns]
        min_len = min(len(g) for g in groups)
        groups  = [g[:min_len] for g in groups]
        if len(groups) >= 3:
            stat, p = stats.friedmanchisquare(*groups)
            n, k    = min_len, len(groups)
            w       = stat / (n*(k-1)) if n*(k-1) > 0 else np.nan
            weight_rows.insert(0, {
                "aoi": "all", "metric": "completion_time", "test": "Friedman",
                "stat": round(stat,3), "p": round(p,4),
                "effect_size": round(w,3), "effect_type": "Kendall's W",
                "sig": p < ALPHA
            })

pd.DataFrame(weight_rows).to_csv(os.path.join(output_dir, "weight_analysis.csv"), index=False)
print("  Saved: weight_analysis.csv")

# -------------------- BLOCK MEANS --------------------

block_means_rows = []
for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = agg[agg["aoi"]==aoi].groupby("block")[metric].agg(["mean","std","sem"]).reset_index()
        for _, row in data_sub.iterrows():
            block_means_rows.append({
                "aoi": aoi, "metric": metric, "block": int(row["block"]),
                "mean": round(row["mean"],3), "sd": round(row["std"],3),
                "se": round(row["sem"],3)
            })

ct = agg_block.groupby("block")["completion_time"].agg(["mean","std","sem"]).reset_index()
for _, row in ct.iterrows():
    block_means_rows.append({
        "aoi": "all", "metric": "completion_time", "block": int(row["block"]),
        "mean": round(row["mean"],3), "sd": round(row["std"],3),
        "se": round(row["sem"],3)
    })

pd.DataFrame(block_means_rows).to_csv(os.path.join(output_dir, "block_means.csv"), index=False)
print("  Saved: block_means.csv")

# -------------------- CORRELATION HEATMAP --------------------

if len(corr_df) > 0:
    try:
        pivot_r = corr_df.pivot(index="aoi", columns="metric", values="spearman_r")
        pivot_p = corr_df.pivot(index="aoi", columns="metric", values="p")
        METRIC_LABELS = {
            "fixations_per_sec": "Fixations per Second",
            "avg_fix_dur_sec":   "Mean Fixation Duration (s)",
            "percentage_fix":    "Fixation Time (%)",
        }
        AOI_LABELS = {
            "hand":        "Hand",
            "object":      "Object",
            "destination": "Destination",
            "held_object": "Held Object",
            "none":        "No AOI",
        }
        def sig_stars(p):
            if p < 0.001: return "***"
            if p < 0.01:  return "**"
            if p < 0.05:  return "*"
            return "ns"
        n_rows, n_cols = pivot_r.shape
        cell_w, cell_h = 2.8, 1.6
        fig, ax = plt.subplots(figsize=(n_cols * cell_w + 1.5, n_rows * cell_h + 1.2))
        for i in range(n_rows):
            for j in range(n_cols):
                r_val = pivot_r.values[i, j]
                p_val = pivot_p.values[i, j]
                if np.isnan(r_val): continue
                is_sig = p_val < ALPHA
                if is_sig:
                    vmin, vmax = -0.6, 0.6
                    t = (r_val - vmin) / (vmax - vmin)
                    face_col = plt.cm.RdBu_r(np.clip(t, 0, 1))
                else:
                    face_col = to_rgb("#EFEFEF")
                rect = plt.Rectangle([j - 0.5, i - 0.5], 1, 1,
                                     facecolor=face_col, edgecolor="white", linewidth=1.5)
                ax.add_patch(rect)
                lum = 0.299*face_col[0] + 0.587*face_col[1] + 0.114*face_col[2]
                txt_col = "white" if (is_sig and lum < 0.55) else "#333333"
                stars = sig_stars(p_val)
                star_str = f" {stars}" if stars != "ns" else " (ns)"
                ax.text(j, i, f"{r_val:+.3f}{star_str}",
                        ha="center", va="center", fontsize=10,
                        fontweight="bold" if is_sig else "normal",
                        color=txt_col)
        col_labels = [METRIC_LABELS.get(c, c) for c in pivot_r.columns]
        row_labels  = [AOI_LABELS.get(r, r.capitalize()) for r in pivot_r.index]
        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(row_labels, fontsize=10, fontweight="bold")
        ax.xaxis.set_ticks_position("bottom")
        ax.xaxis.set_label_position("bottom")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        from matplotlib.lines import Line2D

        cbar_ax = fig.add_axes([0.93, 0.35, 0.03, 0.52])
        sm = plt.cm.ScalarMappable(cmap="RdBu_r",
                                   norm=plt.Normalize(vmin=-0.6, vmax=0.6))
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label("Spearman's r", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        blank = Line2D([], [], linestyle="none", marker="")
        legend_elements = [
            (blank, "ns  (p ≥ .05)"),
            (blank, " *   (p < .05)"),
            (blank, " **  (p < .01)"),
            (blank, " *** (p < .001)"),
        ]
        ax.legend([h for h, _ in legend_elements],
                  [l for _, l in legend_elements],
                  loc="lower right",
                  bbox_to_anchor=(1.13, 0), fontsize=8,
                  title="Significance", title_fontsize=8,
                  frameon=True, framealpha=0.9,
                  handlelength=0, handletextpad=0)
        ax.set_title(f"Spearman Correlations: Completion Time vs Gaze Metrics",
                     fontsize=11, fontweight="bold", pad=12)
        plt.savefig(os.path.join(output_dir, "plot_correlation_heatmap.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: plot_correlation_heatmap.png")
    except Exception as e:
        import traceback
        print(f"  Skipping correlation heatmap: {e}")
        traceback.print_exc()

n_table = (
    agg.groupby(["block","aoi"])["fixations_per_sec"]
    .count().reset_index()
    .rename(columns={"fixations_per_sec":"n_subjects"})
    .pivot(index="block", columns="aoi", values="n_subjects")
    .fillna(0).astype(int)
)
n_table.to_csv(os.path.join(output_dir, "n_per_block_aoi.csv"))
print("  Saved: n_per_block_aoi.csv")
print(f"\nDone. All outputs in: {output_dir}")

# -------------------- LEARNING RATE vs GAZE CHANGE --------------------

print("\n--- Learning Rate vs Gaze Change Correlation ---")

from scipy.stats import linregress

lr_rows = []
for subj in agg_block["subject_id"].unique():
    subj_ct = agg_block[agg_block["subject_id"]==subj].sort_values("block")
    if len(subj_ct) < 3: continue
    ct_slope, _, _, _, _ = linregress(subj_ct["block"], subj_ct["completion_time"])
    for aoi in AOIS:
        subj_gaze = (agg[(agg["subject_id"]==subj) & (agg["aoi"]==aoi)]
                     .sort_values("block"))
        if len(subj_gaze) < 3: continue
        for metric in ["percentage_fix", "fixations_per_sec", "avg_fix_dur_sec"]:
            vals = subj_gaze[metric].dropna()
            blocks_valid = subj_gaze.loc[vals.index, "block"]
            if len(vals) < 3: continue
            gaze_slope, _, _, _, _ = linregress(blocks_valid, vals)
            lr_rows.append({
                "subject_id":  subj, "aoi": aoi, "metric": metric,
                "ct_slope":    ct_slope, "gaze_slope":  gaze_slope,
            })

lr_df = pd.DataFrame(lr_rows)
lr_corr_rows = []

if len(lr_df) > 0:
    for aoi in AOIS:
        for metric in ["percentage_fix", "fixations_per_sec", "avg_fix_dur_sec"]:
            sub = lr_df[(lr_df["aoi"]==aoi) & (lr_df["metric"]==metric)].dropna()
            if len(sub) < 5: continue
            r, p = stats.spearmanr(sub["ct_slope"], sub["gaze_slope"])
            sig_str = "*" if p < ALPHA else ""
            print(f"  {aoi:15s}  {metric:22s}  r={r:+.3f}  p={p:.4f}  {sig_str}")
            lr_corr_rows.append({
                "aoi": aoi, "metric": metric,
                "spearman_r": round(r,4), "p": round(p,4), "sig": p < ALPHA
            })
    lr_corr_df = pd.DataFrame(lr_corr_rows)
    lr_corr_df.to_csv(os.path.join(output_dir, "learning_rate_gaze_correlation.csv"), index=False)
    print("  Saved: learning_rate_gaze_correlation.csv")

    key_aoi = "destination" if "destination" in AOIS else ("held_object" if "held_object" in AOIS else AOIS[0])
    sub = lr_df[(lr_df["aoi"]==key_aoi) & (lr_df["metric"]=="percentage_fix")].dropna()
    if len(sub) >= 5:
        r, p = stats.spearmanr(sub["ct_slope"], sub["gaze_slope"])
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(sub["gaze_slope"], sub["ct_slope"],
                   color=AOI_COLOURS.get(key_aoi, "#888"), s=60, edgecolors="white", zorder=2)
        for _, row in sub.iterrows():
            ax.annotate(row["subject_id"].replace("subject_","S"),
                        (row["gaze_slope"], row["ct_slope"]),
                        fontsize=7, alpha=0.7,
                        xytext=(4,4), textcoords="offset points")
        if len(sub) > 2:
            m, b = np.polyfit(sub["gaze_slope"], sub["ct_slope"], 1)
            x_line = np.linspace(sub["gaze_slope"].min(), sub["gaze_slope"].max(), 100)
            ax.plot(x_line, m*x_line+b, color="#333", linewidth=1.5, zorder=1)
        ax.set_xlabel(f"{key_aoi} % Fixation Slope (per block)", fontsize=11)
        ax.set_ylabel("Completion Time Slope (per block)", fontsize=11)
        ax.set_title(f"Learning Rate vs {key_aoi.capitalize()} Gaze Change\nr={r:.3f}, p={p:.3f}{'*' if p<ALPHA else ''}",
                     fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "plot_learning_rate_vs_gaze_change.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: plot_learning_rate_vs_gaze_change.png")

# -------------------- DESCRIPTIVE STATS --------------------

desc_rows = []
for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = agg[agg["aoi"]==aoi].groupby("block")[metric].agg(["mean","std"]).reset_index()
        for _, row in data_sub.iterrows():
            desc_rows.append({
                "aoi": aoi, "metric": metric, "block": int(row["block"]),
                "mean": round(row["mean"],3), "sd": round(row["std"],3),
                "mean_sd_str": f"{row['mean']:.2f} ± {row['std']:.2f}"
            })

ct = agg_block.groupby("block")["completion_time"].agg(["mean","std"]).reset_index()
for _, row in ct.iterrows():
    desc_rows.append({
        "aoi": "all", "metric": "completion_time", "block": int(row["block"]),
        "mean": round(row["mean"],3), "sd": round(row["std"],3),
        "mean_sd_str": f"{row['mean']:.2f} ± {row['std']:.2f}"
    })

pd.DataFrame(desc_rows).to_csv(os.path.join(output_dir, "descriptive_stats.csv"), index=False)
print("  Saved: descriptive_stats.csv")

# -------------------- VALIDATION BOXPLOT --------------------

print("\nGenerating validation boxplot...")

AOI_DISPLAY_LABELS = {
    "hand":        "Hand",
    "object":      "Object",
    "held_object": "Held Object",
    "destination": "Destination",
    "none":        "No AOI",
}

ACCENT = "#E63946"

val_agg = (
    agg.groupby(["subject_id", "aoi"])["percentage_fix"]
    .mean()
    .reset_index()
)

aoi_positions = list(range(len(AOIS)))
aoi_data      = [val_agg[val_agg["aoi"] == aoi]["percentage_fix"].dropna().values
                 for aoi in AOIS]

fig, ax = plt.subplots(figsize=(9, 6))

bp = ax.boxplot(
    aoi_data, positions=aoi_positions, widths=0.45,
    patch_artist=True, showfliers=False,
    medianprops=dict(color=ACCENT, linewidth=2.5, solid_capstyle="round"),
    boxprops=dict(facecolor="white", edgecolor="#444444", linewidth=1.2),
    whiskerprops=dict(color="#666666", linewidth=1.0, linestyle="--"),
    capprops=dict(color="#666666", linewidth=1.2),
    zorder=2,
)

rng_v = np.random.default_rng(seed=99)
for pos, vals in zip(aoi_positions, aoi_data):
    jitter = rng_v.uniform(-0.13, 0.13, size=len(vals))
    ax.scatter(np.full(len(vals), pos) + jitter, vals,
               color=ACCENT, alpha=0.6, s=25,
               edgecolors="white", linewidths=0.5, zorder=3)

for pos, vals in zip(aoi_positions, aoi_data):
    if len(vals) == 0: continue
    m  = float(np.mean(vals))
    q1 = float(np.percentile(vals, 25))
    q3 = float(np.percentile(vals, 75))
    label_y = q1 + (q3 - q1) * 0.20
    ax.text(pos, label_y, rf"$\bar{{x}}$ = {m:.1f}",
            ha="center", va="center", fontsize=9, fontweight="bold",
            color="#1A1A1A",
            bbox=dict(facecolor="white", edgecolor="#CCCCCC",
                      boxstyle="round,pad=0.25", alpha=0.95),
            zorder=5)

ax.set_xticks(aoi_positions)
ax.set_xticklabels([AOI_DISPLAY_LABELS.get(a, a) for a in AOIS], fontsize=11)
ax.set_xlabel("Area of Interest", fontsize=12)
ax.set_ylabel("Mean % Fixation Time", fontsize=12)
ax.set_title(f"AOI Fixation Distribution — {COND_LABEL} Phase",
             fontweight="bold", fontsize=13)
all_vals = val_agg["percentage_fix"].dropna()
y_pad = (all_vals.max() - all_vals.min()) * 0.08
ax.set_ylim(max(all_vals.min() - y_pad, 0), all_vals.max() + y_pad)
ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#DDDDDD", zorder=0)
ax.set_axisbelow(True); ax.xaxis.grid(False)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC"); ax.spines["bottom"].set_color("#CCCCCC")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, f"plot_validation_{CONDITION}.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved: plot_validation_{CONDITION}.png")

print(f"\nAll additional outputs saved to: {output_dir}")

# -------------------- WRITE-UP ADDITIONS --------------------

print("\n" + "=" * 65)
print(f"ADDITIONS FOR WRITE-UP [{CONDITION.upper()}]")
print("=" * 65)

print("\n--- Pooled Validation: % Fixation across AOIs (block collapsed) ---")

val_pooled = (
    agg.groupby(["subject_id", "aoi"])["percentage_fix"]
    .mean()
    .reset_index()
)

val_wide = (
    val_pooled.pivot_table(index="subject_id", columns="aoi", values="percentage_fix")
    .dropna()
)
val_wide.columns.name = None

if val_wide.shape[1] >= 2:
    test_pooled, res_pooled, sig_pooled = run_omnibus(val_wide, "Pooled AOI % fixation")

    print("\n  Per-AOI descriptives (mean ± SD across subjects):")
    val_desc = (
        val_pooled.groupby("aoi")["percentage_fix"]
        .agg(["mean", "std", "median"])
        .reset_index()
    )
    for _, row in val_desc.iterrows():
        print(f"    {row['aoi']:15s}  mean={row['mean']:6.2f}  "
              f"SD={row['std']:6.2f}  median={row['median']:6.2f}")

    val_out_rows = []
    if test_pooled == "anova":
        p_col = next((c for c in res_pooled.columns
                      if c.lower() in ("p-unc", "p_unc", "punc", "p")), None)
        es_col = next((c for c in res_pooled.columns
                       if c.lower() in ("np2", "eta_sq", "eta2", "n2", "ng2")), None)
        row_r = res_pooled[res_pooled["Source"] == "level"]
        val_out_rows.append({
            "test": "RM-ANOVA",
            "stat": round(float(row_r["F"].values[0]), 3) if len(row_r) else np.nan,
            "df1": int(row_r["ddof1"].values[0]) if ("ddof1" in row_r.columns and len(row_r)) else np.nan,
            "df2": int(row_r["ddof2"].values[0]) if ("ddof2" in row_r.columns and len(row_r)) else np.nan,
            "p": round(float(row_r[p_col].values[0]), 4) if (len(row_r) and p_col) else np.nan,
            "effect_size": round(float(row_r[es_col].values[0]), 3) if (len(row_r) and es_col) else np.nan,
            "effect_type": "partial eta²",
            "sig": sig_pooled,
        })
    else:
        val_out_rows.append({
            "test": "Friedman",
            "stat": round(res_pooled["stat"], 3),
            "df1": val_wide.shape[1] - 1,
            "df2": np.nan,
            "p": round(res_pooled["p"], 4),
            "effect_size": round(res_pooled["kendall_w"], 3),
            "effect_type": "Kendall's W",
            "sig": sig_pooled,
        })

    pd.DataFrame(val_out_rows).to_csv(
        os.path.join(output_dir, "validation_pooled.csv"), index=False
    )
    val_desc.to_csv(
        os.path.join(output_dir, "validation_pooled_descriptives.csv"), index=False
    )
    print("  Saved: validation_pooled.csv")
    print("  Saved: validation_pooled_descriptives.csv")

print("\n--- Overall Completion Time ---")
ct_all = agg_block["completion_time"].dropna()
print(f"  n (subject-block means): {len(ct_all)}")
print(f"  mean ± SD:               {ct_all.mean():.2f} ± {ct_all.std():.2f} s")
print(f"  median [IQR]:            {ct_all.median():.2f} "
      f"[{ct_all.quantile(0.25):.2f}, {ct_all.quantile(0.75):.2f}] s")

ct_trials = trial_level.drop_duplicates(subset=["subject_id", "block", "trial"])["completion_time"].dropna()
print(f"  Trial level — n:         {len(ct_trials)}")
print(f"  Trial level — mean ± SD: {ct_trials.mean():.2f} ± {ct_trials.std():.2f} s")

# correlations use pre-fill data
print("\n--- Correlation analysis sample size (zero-fixation trials excluded) ---")
for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = trial_level_corr[trial_level_corr["aoi"] == aoi][["completion_time", metric]].dropna()
        print(f"  {aoi:15s}  {metric:22s}  n = {len(data_sub)}")

print("\n--- Weight descriptives: Completion Time ---")
weight_ct_desc = (
    agg_weight_time.groupby("weight")["completion_time"]
    .agg(["mean", "std", "median"])
    .reset_index()
)
for _, row in weight_ct_desc.iterrows():
    print(f"    weight={row['weight']}   mean={row['mean']:.2f}  "
          f"SD={row['std']:.2f}  median={row['median']:.2f}")
weight_ct_desc.to_csv(
    os.path.join(output_dir, "weight_descriptives_completion_time.csv"), index=False
)
print("  Saved: weight_descriptives_completion_time.csv")

print("\n--- Weight descriptives: Gaze metrics per AOI ---")
weight_gaze_desc_rows = []
for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = agg_weight[agg_weight["aoi"] == aoi]
        if len(data_sub) == 0: continue
        grp = data_sub.groupby("weight")[metric].agg(["mean", "std", "median"]).reset_index()
        for _, row in grp.iterrows():
            weight_gaze_desc_rows.append({
                "aoi": aoi, "metric": metric, "weight": row["weight"],
                "mean": round(row["mean"], 3),
                "sd": round(row["std"], 3),
                "median": round(row["median"], 3),
            })
            print(f"    {aoi:15s}  {metric:22s}  w={row['weight']}  "
                  f"mean={row['mean']:.3f}  SD={row['std']:.3f}")
pd.DataFrame(weight_gaze_desc_rows).to_csv(
    os.path.join(output_dir, "weight_descriptives_gaze.csv"), index=False
)
print("  Saved: weight_descriptives_gaze.csv")

print("\n--- Block 1 vs Block 6 summary (mean ± SD) ---")
print(f"  {'Metric':30s} {'AOI':15s} {'Block 1':>18s}  {'Block 6':>18s}  {'Δ':>10s}")

def fmt(m, s):
    return f"{m:6.2f} ± {s:6.2f}"

ct_b = agg_block.groupby("block")["completion_time"].agg(["mean", "std"]).reset_index()
b1 = ct_b[ct_b["block"] == BLOCKS[0]].iloc[0]
b6 = ct_b[ct_b["block"] == BLOCKS[-1]].iloc[0]
delta = b6["mean"] - b1["mean"]
print(f"  {'completion_time':30s} {'-':15s} {fmt(b1['mean'], b1['std']):>18s}  "
      f"{fmt(b6['mean'], b6['std']):>18s}  {delta:>+10.2f}")

for aoi in AOIS:
    for metric in ["fixations_per_sec", "avg_fix_dur_sec", "percentage_fix"]:
        data_sub = agg[agg["aoi"] == aoi].groupby("block")[metric].agg(["mean", "std"]).reset_index()
        if len(data_sub) == 0: continue
        b1 = data_sub[data_sub["block"] == BLOCKS[0]]
        b6 = data_sub[data_sub["block"] == BLOCKS[-1]]
        if len(b1) == 0 or len(b6) == 0: continue
        b1, b6 = b1.iloc[0], b6.iloc[0]
        delta = b6["mean"] - b1["mean"]
        print(f"  {metric:30s} {aoi:15s} {fmt(b1['mean'], b1['std']):>18s}  "
              f"{fmt(b6['mean'], b6['std']):>18s}  {delta:>+10.2f}")

# -------------------- DROPPED TRIALS SUMMARY --------------------

print("\n--- Dropped trials per block ---")
drops_block_summary = (
    drops_per_trial.groupby("block")["n_dropped"]
    .agg(["sum", "mean", "std"])
    .reset_index()
    .rename(columns={"sum": "total_dropped", "mean": "mean_per_subject", "std": "sd_per_subject"})
)
for _, row in drops_block_summary.iterrows():
    print(f"  Block {int(row['block'])}:  total dropped = {int(row['total_dropped'])}  "
          f"mean per subject = {row['mean_per_subject']:.2f} ± {row['sd_per_subject']:.2f}")
drops_block_summary.to_csv(
    os.path.join(output_dir, "drops_per_block_summary.csv"), index=False
)
print("  Saved: drops_per_block_summary.csv")

total_drops_overall = int(drops_per_trial["n_dropped"].sum())
total_trials_overall = int(drops_per_trial["n_trials"].sum())
print(f"\n  Overall: {total_drops_overall} drops across {total_trials_overall} trials "
      f"({100*total_drops_overall/total_trials_overall:.1f}%)")

print("\n" + "=" * 65)
print("End of write-up additions")
print("=" * 65)