import pandas as pd
import numpy as np

FILE = "results/neuroai_v3_test_predictions_threshold_047.csv"

df = pd.read_csv(FILE)
df = df[
    (df["patient"].astype(str).str.lower() == "chb05") &
    (df["actual_label"] == 0)
].copy()

df = df.sort_values(["recording", "dataset_index"])

WINDOW_SECONDS = 10
MAX_GAP_SECONDS = WINDOW_SECONDS

results = []

for recording, group in df.groupby("recording"):
    group = group.copy()
    group["time_seconds"] = (
        group["dataset_index"] -
        group["dataset_index"].min()
    ) * WINDOW_SECONDS

    group["false_positive"] = (
        group["predicted_label"] == 1
    )

    times = group.loc[
        group["false_positive"], "time_seconds"
    ].to_numpy()

    if len(times) == 0:
        continue

    episode_start = times[0]
    previous_time = times[0]
    episodes = []

    for current_time in times[1:]:
        if current_time - previous_time > MAX_GAP_SECONDS:
            episodes.append(
                (episode_start, previous_time + WINDOW_SECONDS)
            )
            episode_start = current_time

        previous_time = current_time

    episodes.append(
        (episode_start, previous_time + WINDOW_SECONDS)
    )

    durations = [
        end - start for start, end in episodes
    ]

    results.append({
        "recording": recording,
        "false_positive_windows": len(times),
        "alarm_episodes": len(episodes),
        "longest_episode_minutes": max(durations) / 60,
        "average_episode_minutes": np.mean(durations) / 60
    })

result = pd.DataFrame(results)

print("\nCHB05 FALSE-POSITIVE TIME DISTRIBUTION")
print(result.round(2).to_string(index=False))

output = "results/chb05_fp_time_distribution.csv"
result.to_csv(output, index=False)

print("\nSaved:", output)