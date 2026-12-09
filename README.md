# Cloud Storage Performance Anomaly Detector

A local Python pipeline simulates a week of cloud storage telemetry, checks the readings, and flags unusual five-minute intervals with Isolation Forest. Each row belongs to a storage cluster and has a UTC timestamp.

## Run the pipeline

From the repository root, create an environment and install the dependencies. The published run used Python 3.10 and scikit-learn 1.7.2.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/generate_data.py
python src/explore_data.py
python src/detect_anomalies.py
python src/visualize.py
```

## Follow a reading through the pipeline

1. **Generate.** A daily workload drives IOPS and throughput. Higher demand raises latency and queue depth as storage approaches capacity. The generator adds seven labeled events and saves the readings to [the raw CSV](data/raw/storage_metrics.csv).
2. **Explore.** The exploration script checks required fields, metric ranges, five-minute spacing by cluster, and agreement between injection labels. It prints summary statistics and marks all seven events on the [weekly chart](reports/figures/storage_metrics.png).
3. **Build features.** The detector calls [feature_engineering.py](src/feature_engineering.py) on each cluster in chronological order. Prior six-reading averages describe recent latency, IOPS, throughput, and queue depth. Prior latency standard deviation captures variability. One-step percentage changes capture abrupt drops or bursts. Latency per 1,000 IOPS can expose slow responses at modest load. Rolling windows exclude the current reading. The first six readings and rows with undefined ratios have incomplete features.
4. **Detect.** Two Isolation Forest models train on complete readings from the first three days per cluster, including any incidents in that period. One uses the five raw metrics and the other adds the engineered features. Both score the same complete observations in the final four days. The 2% contamination setting selects a decision threshold using training scores. Injection labels are used only for checking and evaluating the data. The [processed CSV](data/processed/storage_predictions.csv) contains features, split membership, and the engineered model's predictions. Positive scores indicate an alert. Unscored rows have empty prediction and score fields.
5. **Review.** The [detection chart](reports/figures/detections.png) overlays injected events and predicted alerts on the five storage metrics and the anomaly score. The dashed score line is the alert threshold.

## Interpret the evaluation

The [evaluation CSV](reports/evaluation.csv) compares both models on held-out five-minute readings. A true positive is an alert during an injected event. A false positive is an alert during a normal interval. A false negative is an injected interval the model missed. Precision measures the share of alerts that match an injection. Recall measures the share of injected readings flagged.

This synthetic week has one incident of each type. The held-out period covers CPU and queue-depth spikes, gradual degradation, and a workload burst. The latency spike, IOPS drop, and throughput degradation fall in training. These results describe this split of this simulated cluster.

| Model | True positives | False positives | Missed readings | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw metrics | 29 | 4 | 10 | 87.9% | 74.4% |
| Raw and engineered features | 30 | 5 | 9 | 85.7% | 76.9% |

The engineered model flagged 20 of 24 gradual-degradation readings, four of five queue-depth spike readings, and all six workload-burst readings. It missed all four CPU-spike readings. This is a useful case to inspect in the CPU panel of the detection chart.

## Replay held-out readings in the terminal

Running `python src/detect_anomalies.py` also saves the fitted engineered model and the last six training readings for each cluster locally. With the project environment active, start the replay:

```bash
python src/replay.py --interval 1
```

Each second the terminal displays the next five-minute observation's UTC timestamp, cluster, score, and alert decision. Use Ctrl+C to stop or pass `--interval 0` to play the whole file at full speed. Replay reads the raw CSV sequentially, skips the training period, and calculates each score using the saved model, current observation, and recent cluster history. A zero denominator yields an unscored observation when a required feature is undefined.

Run `python -m unittest discover -s tests -v` to check the pipeline, including score and alert parity between replay and batch over the full held-out period.

## Monitor incidents

The terminal replay opens an incident on a positive score, keeps its highest score and flagged-reading count, and closes it on the next scored normal reading. An unscored observation leaves the incident open. Each cluster has its own tracker.

With the environment active and dependencies installed, launch the dashboard:

```bash
streamlit run src/dashboard.py
```

Choose a cluster and move the replay-time slider. The dashboard reconstructs the active incident, opening time, peak score, and incident history through that observation using the saved batch scores. Metric changes use up to six earlier observations as a baseline. Try January 7 at 07:25 UTC to see the workload burst. All six injected readings belong to one incident. An additional alert at 07:30 keeps it open until the normal reading at 07:35.

## Evaluate incident detection across weeks

```bash
python src/detect_anomalies.py
python src/evaluate_incidents.py
```

The evaluation freezes the reference model and scores eight new synthetic weeks (seeds 43–50). Each week is a separate incident-counting trial, with feature history carried across week boundaries. Noise varies while the daily workload profile, injection schedule and fault types stay fixed. An injection counts as caught when any of its readings raises an alert. Delay runs from injection start to the first such alert. A false incident has zero alerts during an injection.

Across 56 days the model caught 48 of 56 injected incidents. All eight misses were CPU spikes. Median delay among detected events was five minutes, and six false incidents yielded 0.11 false incidents per day. Review the [weekly totals](reports/incident_weeks.csv) and [individual event delays](reports/incident_events.csv).
