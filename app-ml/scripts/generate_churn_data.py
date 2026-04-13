import csv
import math
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path


FIELDS = [
    "datetime",
    "player_id",
    "sessions_last_7d",
    "avg_session_minutes",
    "days_since_last_login",
    "purchases_last_30d",
    "quest_completion_rate",
    "friends_online_ratio",
    "fail_streak",
    "support_tickets_last_30d",
    "churn_risk_7d",
]

NUM_WHALES = 30
FIRST_WHALE_ID = 9001


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def poisson(lam: float) -> int:
    # Knuth algorithm for small lambdas, enough for deterministic demo data.
    l_val = math.exp(-lam)
    k = 0
    p = 1.0
    while p > l_val:
        k += 1
        p *= random.random()
    return max(0, k - 1)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def make_whale_profiles(player_ids: list[int]) -> dict[int, dict[str, float]]:
    profiles = {}
    for player_id in player_ids:
        profiles[player_id] = {
            "engagement": random.gauss(0.0, 1.0),
            "spend": random.gauss(0.0, 1.0),
            "social": random.gauss(0.0, 1.0),
            "support_need": random.gauss(0.0, 1.0),
        }
    return profiles


def make_rows(
    start: datetime,
    end: datetime,
    player_ids: list[int],
    profiles: dict[int, dict[str, float]],
    push_early_high_risk: bool,
) -> list[dict]:
    rows = []
    total_days = (end - start).days + 1

    for i in range(total_days):
        ts = start + timedelta(days=i)
        seasonality = 0.5 + 0.5 * math.sin((i / max(1, total_days - 1)) * 4 * math.pi)
        weekend_boost = 1.0 if ts.weekday() in (4, 5) else 0.0

        for player_id in player_ids:
            profile = profiles[player_id]
            engagement = profile["engagement"]
            spend = profile["spend"]
            social = profile["social"]
            support_need = profile["support_need"]

            sessions = max(
                0.0,
                random.gauss(
                    14 + (6 * seasonality) + (2.5 * weekend_boost) + (2.8 * engagement),
                    3.8,
                ),
            )
            avg_minutes = max(
                5.0,
                random.gauss(
                    34 + (10 * seasonality) + (4.0 * engagement),
                    7.0,
                ),
            )
            days_off = max(
                0.0,
                random.gauss(
                    2.8 - (1.1 * seasonality) - (0.9 * engagement),
                    1.4,
                ),
            )
            purchases = max(0, poisson(1.3 + (1.6 * seasonality) + (0.7 * max(spend, -0.4))))
            quest_rate = clamp(
                random.gauss(0.52 + (0.18 * seasonality) + (0.10 * engagement), 0.11),
                0.0,
                1.0,
            )
            friends_ratio = clamp(
                random.gauss(0.38 + (0.20 * seasonality) + (0.12 * social), 0.12),
                0.0,
                1.0,
            )
            fail_streak = int(
                clamp(
                    poisson(
                        1.5
                        + ((1.0 - seasonality) * 1.5)
                        + (0.9 * max(-engagement, 0.0))
                    ),
                    0,
                    14,
                )
            )
            tickets = int(
                clamp(
                    poisson(
                        0.3
                        + ((1.0 - seasonality) * 0.8)
                        + (0.5 * max(support_need, 0.0))
                    ),
                    0,
                    8,
                )
            )

            # Make first future rows visibly risky so first UI inference is non-zero.
            if push_early_high_risk and i < 10:
                sessions = max(0.0, sessions - random.uniform(5.5, 9.5))
                avg_minutes = max(5.0, avg_minutes - random.uniform(10.0, 18.0))
                days_off += random.uniform(2.2, 4.8)
                purchases = max(0, purchases - random.randint(1, 2))
                quest_rate = clamp(quest_rate - random.uniform(0.14, 0.28), 0.0, 1.0)
                friends_ratio = clamp(friends_ratio - random.uniform(0.12, 0.24), 0.0, 1.0)
                fail_streak = int(clamp(fail_streak + random.randint(1, 4), 0, 14))
                tickets = int(clamp(tickets + random.randint(1, 3), 0, 8))

            logit = (
                -0.20
                + (0.43 * days_off)
                - (0.08 * sessions)
                - (0.013 * avg_minutes)
                - (0.17 * purchases)
                - (1.25 * quest_rate)
                - (1.00 * friends_ratio)
                + (0.18 * fail_streak)
                + (0.28 * tickets)
                + (0.30 * max(-engagement, 0.0))
                + (0.20 * max(support_need, 0.0))
                + random.gauss(0.0, 0.35)
            )
            if push_early_high_risk and i < 10:
                logit += 1.00

            prob = sigmoid(logit)
            churn = 1 if random.random() < prob else 0

            rows.append({
                "datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "player_id": player_id,
                "sessions_last_7d": round(sessions, 2),
                "avg_session_minutes": round(avg_minutes, 2),
                "days_since_last_login": round(days_off, 2),
                "purchases_last_30d": int(purchases),
                "quest_completion_rate": round(quest_rate, 3),
                "friends_online_ratio": round(friends_ratio, 3),
                "fail_streak": int(fail_streak),
                "support_tickets_last_30d": int(tickets),
                "churn_risk_7d": int(churn),
            })

    rows.sort(key=lambda row: (row["datetime"], int(row["player_id"])))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def positive_rate(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    positives = sum(int(r["churn_risk_7d"]) for r in rows)
    return positives / len(rows)


def rows_per_timestamp(rows: list[dict]) -> int:
    if not rows:
        return 0
    counts = Counter(row["datetime"] for row in rows)
    return counts.most_common(1)[0][1]


def main() -> None:
    random.seed(42)

    project = Path(__file__).resolve().parents[2]
    raw_dir = project / "data" / "raw_data"
    prod_dir = project / "data" / "prod_data"
    whale_ids = [FIRST_WHALE_ID + i for i in range(NUM_WHALES)]
    whale_profiles = make_whale_profiles(whale_ids)

    hist_rows = make_rows(
        start=datetime(2025, 1, 1),
        end=datetime(2025, 9, 30),
        player_ids=whale_ids,
        profiles=whale_profiles,
        push_early_high_risk=False,
    )
    future_rows = make_rows(
        start=datetime(2025, 10, 1),
        end=datetime(2025, 12, 31),
        player_ids=whale_ids,
        profiles=whale_profiles,
        push_early_high_risk=True,
    )

    write_csv(raw_dir / "database.csv", hist_rows)
    write_csv(raw_dir / "raw_data_full.csv", hist_rows + future_rows)
    write_csv(prod_dir / "database_prod.csv", hist_rows)
    write_csv(prod_dir / "real_time_data_prod.csv", future_rows)

    # reset predictions
    with (prod_dir / "real_time_prediction.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["datetime", "player_id", "prediction"])
        writer.writeheader()

    print("Generated churn demo data")
    print("whales:", NUM_WHALES, f"(ids {whale_ids[0]}-{whale_ids[-1]})")
    print("hist rows:", len(hist_rows), "positive_rate:", round(positive_rate(hist_rows), 4))
    print("future rows:", len(future_rows), "positive_rate:", round(positive_rate(future_rows), 4))
    print("rows per timestamp:", rows_per_timestamp(future_rows))
    print("first future row:", future_rows[0])


if __name__ == "__main__":
    main()
