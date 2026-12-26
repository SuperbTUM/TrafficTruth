from datetime import datetime
import os
import sqlite3
import threading
from typing import Optional

import holidays
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from coords import haversine_miles

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "traffic_truth.db")


class BackupCongestionPredictor:
    """
    ML Model to predict congestion % when TomTom sensor confidence is low.
    Trains strictly on verified, high-confidence endpoint sensor readings to avoid
    circular LLM/fallback feedback loops.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        min_samples: int = 10,
        min_confidence: float = 0.5,
        max_distance_miles: Optional[float] = 25.0,
    ):
        self.db_path = db_path or DEFAULT_DB_PATH
        self.min_samples = min_samples
        self.min_confidence = min_confidence
        self.max_distance_miles = max_distance_miles
        self.us_holidays = holidays.US()
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.is_trained = False
        self._loaded_once = False
        self._training_coords = []
        self._lock = threading.Lock()

    def retrain(self) -> None:
        """Public thread-safe method to retrain the model on verified historical sensor rows."""
        with self._lock:
            self._train_from_history_locked()

    def _train_from_history_locked(self) -> None:
        """Load verified high-confidence endpoint sensor records and fit the regressor."""
        self._loaded_once = True
        self.is_trained = False
        self._training_coords = []

        if not os.path.exists(self.db_path):
            return

        conn = None
        try:
            conn = sqlite3.connect(self.db_path)
            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(traffic_audits)").fetchall()
            }
            required = {
                "my_lat",
                "my_lon",
                "dest_lat",
                "dest_lon",
                "timestamp",
                "is_holiday",
                "start_sensor_congestion",
                "start_sensor_confidence",
                "end_sensor_congestion",
                "end_sensor_confidence",
            }
            if not required.issubset(columns):
                return

            query = """
                SELECT
                    my_lat, my_lon, dest_lat, dest_lon, timestamp, is_holiday,
                    start_sensor_congestion, start_sensor_confidence,
                    end_sensor_congestion, end_sensor_confidence
                FROM traffic_audits
            """
            raw_df = pd.read_sql_query(query, conn)
        except Exception as e:
            print(f"⚠️ ML Training Error: {e}")
            return
        finally:
            if conn is not None:
                conn.close()

        if len(raw_df) == 0:
            return

        samples = []
        for _, row in raw_df.iterrows():
            ts = row.get("timestamp")
            hol = row.get("is_holiday")
            for lat_col, lon_col, val_col, conf_col in (
                ("my_lat", "my_lon", "start_sensor_congestion", "start_sensor_confidence"),
                ("dest_lat", "dest_lon", "end_sensor_congestion", "end_sensor_confidence"),
            ):
                lat = row.get(lat_col)
                lon = row.get(lon_col)
                val = row.get(val_col)
                conf = row.get(conf_col)
                if pd.isna(lat) or pd.isna(lon) or pd.isna(val) or pd.isna(conf) or pd.isna(ts):
                    continue
                if float(conf) < self.min_confidence:
                    continue
                samples.append(
                    {
                        "lat": float(lat),
                        "lon": float(lon),
                        "timestamp": ts,
                        "is_holiday": 0 if pd.isna(hol) else int(bool(hol)),
                        "target": max(0.0, min(100.0, float(val))),
                    }
                )

        if len(samples) < self.min_samples:
            return

        try:
            df = pd.DataFrame(samples)
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
            df = df.dropna(subset=["lat", "lon", "timestamp", "target"])
            if len(df) < self.min_samples:
                return

            df["hour"] = df["timestamp"].dt.hour
            df["day_of_week"] = df["timestamp"].dt.dayofweek
            df["is_holiday"] = pd.to_numeric(df["is_holiday"], errors="coerce").fillna(0).astype(int)

            X = df[["lat", "lon", "hour", "day_of_week", "is_holiday"]]
            y = df["target"]

            self.model.fit(X, y)
            self._training_coords = list(zip(df["lat"].tolist(), df["lon"].tolist()))
            self.is_trained = True
            print(f"📊 ML Retrained on {len(df)} verified endpoint sensor observations.")
        except Exception as e:
            print(f"⚠️ ML Training Error: {e}")

    @staticmethod
    def _heuristic_predict(hour: int, is_holiday: int) -> float:
        """Time- and holiday-aware fallback when no local ML history is available."""
        if is_holiday:
            return 10.0
        if (8 <= hour <= 10) or (16 <= hour <= 19):
            return 50.0
        return 15.0

    def predict(self, lat: float, lon: float) -> float:
        """Predict congestion % factoring in location, time, and holidays."""
        now = datetime.now()
        hour = now.hour
        day_of_week = now.weekday()
        is_holiday = int(now in self.us_holidays)

        with self._lock:
            if not self._loaded_once:
                self._train_from_history_locked()

            if not self.is_trained or not self._training_coords:
                return self._heuristic_predict(hour, is_holiday)

            if self.max_distance_miles is not None:
                nearest_miles = min(
                    haversine_miles(lat, lon, t_lat, t_lon)
                    for t_lat, t_lon in self._training_coords
                )
                if nearest_miles > self.max_distance_miles:
                    return self._heuristic_predict(hour, is_holiday)

            features = pd.DataFrame(
                [[lat, lon, hour, day_of_week, is_holiday]],
                columns=["lat", "lon", "hour", "day_of_week", "is_holiday"],
            )
            prediction = float(self.model.predict(features)[0])
            return round(max(0.0, min(100.0, prediction)), 1)


# Global lazy instance (does not query SQLite on import)
backup_predictor = BackupCongestionPredictor()
