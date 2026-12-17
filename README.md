# Cloud Storage Performance Anomaly Detector

A local Python pipeline simulates a week of cloud storage telemetry, checks the readings, and flags unusual five-minute intervals with Isolation Forest and rolling Z-scores. Each row belongs to a storage cluster and has a UTC timestamp.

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
4. **Detect.** Two Isolation Forest models train on complete readings from the first three days per cluster, including any incidents in that period. One uses the five raw metrics and the other adds the engineered features. Both score the same complete observations in the final four days. The 2% contamination setting selects a decision threshold using training scores. Injection labels are used only for checking and evaluating the data. The [processed CSV](data/processed/storage_predictions.csv) contains features, split membership, and the hybrid predictions and alert explanations. Positive scores indicate an alert. Unscored rows have empty prediction and score fields.
5. **Review.** The [detection chart](reports/figures/detections.png) overlays injected events and predicted alerts on the five storage metrics and the anomaly score. The dashed score line is the alert threshold.

## Interpret the evaluation

The [evaluation CSV](reports/evaluation.csv) compares four detectors on held-out five-minute readings. A true positive is an alert during an injected event. A false positive is an alert during a normal interval. A false negative is an injected interval the model missed. Precision measures the share of alerts that match an injection. Recall measures the share of injected readings flagged.

This synthetic week has one incident of each type. The held-out period covers CPU and queue-depth spikes, gradual degradation, and a workload burst. The latency spike, IOPS drop, and throughput degradation fall in training. These results describe this split of this simulated cluster.

| Model | True positives | False positives | Missed readings | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw metrics | 29 | 4 | 10 | 87.9% | 74.4% |
| Forest with engineered features | 30 | 5 | 9 | 85.7% | 76.9% |
| Rolling Z-score | 3 | 2 | 36 | 60.0% | 7.7% |
| Hybrid | 32 | 5 | 7 | 86.5% | 82.1% |

The engineered model flagged 20 of 24 gradual-degradation readings, four of five queue-depth spike readings, and all six workload-burst readings. It missed all four CPU-spike readings. The hybrid flagged the first CPU-spike reading. Inspect January 4 at 09:40 UTC in the dashboard.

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

## Reproduce the original forest-only incident benchmark

```bash
python src/detect_anomalies.py
python src/evaluate_incidents.py
```

The evaluation freezes the reference model and scores eight new synthetic weeks (seeds 43–50). Each week is a separate incident-counting trial, with feature history carried across week boundaries. Noise varies while the daily workload profile, injection schedule and fault types stay fixed. An injection counts as caught when any of its readings raises an alert. Delay runs from injection start to the first such alert. A false incident has zero alerts during an injection.

Across 56 days the model caught 48 of 56 injected incidents. All eight misses were CPU spikes. Median delay among detected events was five minutes, and six false incidents yielded 0.11 false incidents per day. Review the [weekly totals](reports/incident_weeks.csv) and [individual event delays](reports/incident_events.csv).


## Phase 6 — Hybrid detection

Run `python src/benchmark.py` to reproduce the [detector comparison](reports/benchmark.csv) and [event breakdown](reports/benchmark_events.csv). The benchmark trains once on the first three days of the reference week and compares all three methods on identical observations from seeds 101–112. Each new week varies the workload amplitude and time of peak demand, event order, onset, duration and severity. The spike schedule and measurements are synthetic.

| Detector | Precision | Recall | F1 | Incidents caught | Median delay | False incidents/day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 78.8% | 52.0% | 0.626 | 54/84 | 5 min | 0.69 |
| Rolling Z-score | 64.1% | 6.9% | 0.124 | 50/84 | 0 min | 0.33 |
| Hybrid | 78.3% | 56.5% | 0.657 | 65/84 | 0 min | 0.75 |

Precision, recall and F1 count five-minute observations. Delay measures time to the first flagged observation among detected events. The hybrid caught eight of twelve CPU spikes and five of twelve throughput degradations. The forest caught zero and two respectively. The hybrid is the default because it caught eleven additional incidents with five additional false incidents over 84 days.

For each metric, subtract the prior six-reading mean and divide by the prior standard deviation, with a minimum scale per metric to handle quiet periods. The rolling detector fires when any absolute standardized deviation exceeds five. On the original spike, CPU rose to 99.74% with the other metrics near normal. The forest combines evidence across features and its score stayed below zero. The CPU deviation reached +7.8, triggering the hybrid immediately. As high readings enter the rolling window the deviation can fall quickly.

The hybrid uses the larger of the forest score and a bounded rolling margin, `0.1 * tanh(max_abs_z - 5)`. Positive values flag a reading. The scale is a heuristic and scores are uncalibrated. The processed CSV records both component values and an `alert_reason`. For forest alerts the explanation identifies the individual input whose replacement by its training median most reduces the score. This measures sensitivity and cannot establish the cause of a fault.

## Phase 7 — PostgreSQL storage

Each import saves an immutable snapshot of the processed CSV. After installing the project dependencies, use these commands for a local database on this Mac.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install pgserver==0.1.4
export STORAGE_DATABASE_URL=local
python src/storage.py
streamlit run src/dashboard.py
```

The optional pgserver runtime starts PostgreSQL on a local socket and keeps its files in `~/.storage-anomaly-pg` between launches. For a running PostgreSQL instance, set `STORAGE_DATABASE_URL` to its connection URL, for example `postgresql://localhost/storage_monitor`. The database must exist and the importing role needs permission to create tables. With the variable unset the dashboard loads the CSV.

Run `python src/storage.py` after each new detector run. The file's SHA-256 digest identifies the run. Identical bytes reuse the saved run. A changed file creates another snapshot, even if only formatting changed. All writes commit together. The dashboard's PostgreSQL run selector lets you inspect earlier snapshots and reconstructs incident status through the selected replay time.

| Table | Contents |
| --- | --- |
| storage_runs | Run ID and import timestamp |
| storage_readings | Five metrics, split and synthetic labels for every reading |
| storage_predictions | Scores, alert decision and explanation for scored readings |
| storage_incidents | Opening timestamp, first normal reading time, peak score and alert count |

The run ID, provider, cluster and UTC timestamp identify a reading. Each incident references its first flagged prediction. An open incident has a null closing time. To inspect recent incidents, run this query in your PostgreSQL client.

```sql
SELECT cloud_provider, cluster_id, timestamp AS opened, closed, peak_score, readings
FROM storage_incidents
WHERE run_id = (SELECT run_id FROM storage_runs ORDER BY created_at DESC LIMIT 1)
ORDER BY timestamp DESC;
```

With pgserver installed, `python -m unittest discover -s tests -v` includes a disposable PostgreSQL integration test covering duplicate imports, reading and score recovery, multiple clusters, open incidents and transaction rollback.

## Phase 8 — Read-only REST API

From the project root, activate the environment and use the same database configuration as Phase 7. This example uses the local pgserver runtime and the existing processed CSV.

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install pgserver==0.1.4
export STORAGE_DATABASE_URL=local
python src/storage.py
python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8018
```

Open [interactive API documentation](http://127.0.0.1:8018/docs) to try requests. The service binds to localhost and reads saved detector outputs. Each list response is a JSON array, newest first.

| GET route | Response |
| --- | --- |
| /health | Checks database connectivity and the four tables |
| /runs | Import IDs and creation timestamps |
| /metrics | Storage readings, dataset split and injection labels |
| /predictions | Scores, alert decisions and explanations. Use alerts_only=true for flagged readings |
| /incidents | Opening timestamp, closing time, peak score and flagged reading count. Use open_only=true for incidents still open at the end of a saved run |

Use `limit` (default 100, maximum 1000) and `offset` (default 0) to page through lists. Metrics, predictions and incidents default to the latest import. Pass the same `run_id` from /runs on each page to keep results consistent across new imports. Filter by `cloud_provider`, `cluster_id`, inclusive `start` and exclusive `end`. Use timestamps with a timezone. Incident time filters apply to the opening timestamp.

```bash
curl 'http://127.0.0.1:8018/runs?limit=1'
curl 'http://127.0.0.1:8018/metrics?cluster_id=storage-01&limit=3'
curl 'http://127.0.0.1:8018/predictions?alerts_only=true&start=2026-01-04T09:40:00Z&end=2026-01-04T10:00:00Z'
curl 'http://127.0.0.1:8018/incidents?open_only=true'
```

An unknown run returns HTTP 404, invalid ranges or pagination return 422, and unavailable database queries return 503. A valid filter with no matches returns an empty list. Run `python -m unittest discover -s tests -v` with pgserver installed to exercise the HTTP endpoints against a disposable database.

## Phase 9 — Continuous synthetic monitoring

The worker reads one observation at a time from the reference AWS cluster (storage-01). After the four held-out days, it generates successive weeks with varied workloads and incidents. Each step represents five simulated minutes. The worker runs independently of the dashboard.

Install the project dependencies and pgserver as in Phase 7. Run `python src/detect_anomalies.py` once if the local model is missing. From the repository root, use three terminals.

**1. Start the worker**

```bash
STORAGE_DATABASE_URL=local .venv/bin/python src/monitor.py --interval 1
```

**2. Serve the API**

```bash
STORAGE_DATABASE_URL=local .venv/bin/python -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8018
```

**3. Start Streamlit**

```bash
STORAGE_DATABASE_URL=local STORAGE_API_URL=http://127.0.0.1:8018 .venv/bin/streamlit run src/dashboard.py --server.address 127.0.0.1 --server.port 8514
```

Open the [live dashboard](http://127.0.0.1:8514). Live mode polls [GET /live](http://127.0.0.1:8018/live?limit=3) every two seconds and warns after ten seconds without an update. The endpoint returns the most recently updated stream, its progress, the latest 72 observations by default and up to ten incidents. Use Replay in the sidebar to inspect saved runs.

Stop the worker with Ctrl+C or add `--count 120` for a bounded run. Each step locks its PostgreSQL cursor and saves the reading, prediction, incident changes and cursor in one transaction. Restarting with identical model and CSV bytes resumes at the first uncommitted observation. Changing either creates a separate stream. The worker keeps growing the database while running. For a remote PostgreSQL instance use the same database URL in all three terminals.

## Phase 10 — Start the monitoring stack with Docker

With Docker Engine and Compose v2 or later running, execute this command in the repository root.

```bash
docker compose up --build -d
```

The first build installs dependencies and trains the model from the bundled synthetic CSV inside the Linux image. PostgreSQL starts with a dedicated data volume. The one-time `init` service imports the reference run and exits successfully before the API and worker start. The dashboard waits for API health. Check startup with `docker compose ps -a` and inspect issues with `docker compose logs --tail 50`.

- [Live dashboard](http://127.0.0.1:8515) refreshes every two seconds. Switch to Replay to inspect the imported run.
- [API documentation](http://127.0.0.1:8019/docs) lists available queries.
- [Latest reading](http://127.0.0.1:8019/live?limit=1) shows the simulated timestamp, score and stream position. Refresh to confirm progress.

The API and dashboard bind to loopback on the host. PostgreSQL has networking disabled and accepts local connections through a shared Unix socket. Keep this stack on a trusted development machine. Its database is independent of the native pgserver data directory.

To change the host ports or seconds between readings, set `API_PORT`, `DASHBOARD_PORT` or `MONITOR_INTERVAL` in a local .env file. Defaults are 8019, 8515 and 1. Use `docker compose stop worker` to pause and `docker compose start worker` to resume. The dashboard marks a pause after ten seconds.

Use `docker compose down` to stop the stack and retain the named volumes. Run `docker compose up -d` to reuse the image and resume progress. Rebuilding with a different model or input creates a new stream. The synthetic worker adds data continuously while running.
