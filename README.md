# Whale Player Churn Risk Forecasting System

This project predicts **whale churn risk for the next 7 days** and serves results through:
- an ML training/inference pipeline
- a Flask inference API
- a Dash dashboard
- optional Jupyter notebooks

## What is predicted

For each scoring timestamp and whale player, the model outputs a probability:
- `prediction` in `[0, 1]`
- interpreted as estimated probability of churn within the next 7 days

The current setup uses a CatBoost **classification** model (`Logloss`, `AUC`).

## Whale sample setup

The demo data is generated as a fixed whale cohort:
- `30` whales (`player_id` `9001` to `9030`)
- one row per whale per day
- UI top chart shows **sample-level mean churn** by timestamp
- prediction output stores one row per whale per scoring timestamp

## Current feature set

The default churn model uses these gameplay/behavior signals:
- `sessions_last_7d`
- `avg_session_minutes`
- `days_since_last_login`
- `purchases_last_30d`
- `quest_completion_rate`
- `friends_online_ratio`
- `fail_streak`
- `support_tickets_last_30d`

Label:
- `churn_risk_7d` (0/1)

## Services

`docker-compose.yml` defines these services:
- `app-ml-train`: one-time model training job (expected to exit with code `0`)
- `app-ml-inference-api`: Flask API (`POST /run-inference`, `GET /health`, `GET /`)
- `app-ui`: Dash dashboard
- `notebooks`: Jupyter Notebook on port `8888`

## Quick start (Docker)

From project root:

```bash
docker compose build
docker compose up -d
```

Open:
- UI: `http://localhost:8050`
- API health: `http://localhost:5001/health`
- Notebooks: `http://localhost:8888/tree`

Check status/logs:

```bash
docker compose ps
docker compose logs -f
```

## Trigger inference

From UI, click **Score Next Step**, or call API directly:

```bash
curl -X POST http://localhost:5001/run-inference
```

Predictions are written to:
- `data/prod_data/real_time_prediction.csv` (inside containers: `/data/prod_data/real_time_prediction.csv`)

Prediction file columns:
- `datetime`
- `player_id`
- `prediction`

## Regenerate demo churn data

The repo includes a synthetic data generator for churn scenarios:

```bash
python3 app-ml/scripts/generate_churn_data.py
```

It writes:
- `data/raw_data/database.csv`
- `data/raw_data/raw_data_full.csv`
- `data/prod_data/database_prod.csv`
- `data/prod_data/real_time_data_prod.csv`
- resets `data/prod_data/real_time_prediction.csv`

After regenerating data, retrain and restart:

```bash
docker compose build app-ml-train app-ml-inference-api app-ui
docker compose run --rm app-ml-train
docker compose up -d app-ml-inference-api app-ui
```

## Run components individually

Start only API + UI:

```bash
docker compose up -d app-ml-inference-api app-ui
```

Run a fresh training job:

```bash
docker compose run --rm app-ml-train
```

Start notebooks only:

```bash
docker compose up -d notebooks
```

## Project layout

```text
ml-whale-churn-risk/
├── app-ml/
│   ├── entrypoint/
│   │   ├── train.py
│   │   ├── inference.py
│   │   └── inference_api.py
│   ├── notebooks/
│   ├── scripts/
│   │   └── generate_churn_data.py
│   ├── src/pipelines/
│   │   ├── preprocessing.py
│   │   ├── feature_engineering.py
│   │   ├── training.py
│   │   ├── inference.py
│   │   ├── postprocessing.py
│   │   └── pipeline_runner.py
│   ├── Dockerfile
│   └── requirements.txt
├── app-ui/
│   ├── app.py
│   └── Dockerfile
├── common/
│   ├── data_manager.py
│   └── utils.py
├── config/
│   └── config.yaml
├── data/
│   ├── raw_data/
│   └── prod_data/
├── models/
├── docker-compose.yml
└── README.md
```

## License

This project is licensed under a custom personal-use license.
