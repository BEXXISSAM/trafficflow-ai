from collections import deque
from typing import Dict, List, Union
import joblib
import numpy as np
import pandas as pd


class ArrivalPredictor:
    """Real-time 15-second passenger arrival predictor backed by LightGBM (v2)."""

    def __init__(self, model_path: str = "models/lgbm_passengers_15s.joblib") -> None:
        artifact = joblib.load(model_path)
        self.model = artifact["model"]
        self.feature_cols: List[str] = artifact["feature_cols"]
        self.cat_cols: List[str] = artifact["cat_cols"]
        self.noise_threshold: float = artifact.get("noise_threshold", 2.0)
        self.history: Dict[str, deque] = {}

    def update_and_predict(
        self, detector_snapshots: Union[Dict[str, dict], List[dict]]
    ) -> Dict[str, float]:
        """Update rolling 4-step detector buffers and return filtered 15s passenger predictions."""
        if not detector_snapshots:
            return {}

        if isinstance(detector_snapshots, dict):
            items = [
                {**snap, "det_id": snap.get("det_id", det_id)}
                for det_id, snap in detector_snapshots.items()
            ]
        else:
            items = detector_snapshots

        rows = []
        det_ids = []

        for snap in items:
            det_id = snap["det_id"]
            if det_id not in self.history:
                self.history[det_id] = deque(maxlen=4)

            buf = self.history[det_id]
            buf.append(snap)

            s0 = buf[-1]
            s1 = buf[-2] if len(buf) >= 2 else buf[0]
            s2 = buf[-3] if len(buf) >= 3 else buf[0]
            s3 = buf[-4] if len(buf) >= 4 else buf[0]

            row = {
                "det_id": det_id,
                "tls_id": s0.get("tls_id", ""),
                "veh_count": s0.get("veh_count", 0),
                "halting_count": s0.get("halting_count", 0),
                "occupancy": s0.get("occupancy", 0.0),
                "mean_speed": s0.get("mean_speed", 0.0),
                "jam_length_m": s0.get("jam_length_m", 0.0),
                "bus_count": s0.get("bus_count", 0),
                "tram_count": s0.get("tram_count", 0),
                "passengers": s0.get("passengers", 0.0),
                "passengers_lag1": s1.get("passengers", 0.0),
                "passengers_lag2": s2.get("passengers", 0.0),
                "passengers_lag3": s3.get("passengers", 0.0),
            }
            rows.append({col: row.get(col, 0.0) for col in self.feature_cols})
            det_ids.append(det_id)

        X = pd.DataFrame(rows, columns=self.feature_cols)
        for col in self.cat_cols:
            X[col] = X[col].astype("category")

        raw_preds = np.clip(self.model.predict(X), 0.0, None)
        filtered_preds = np.where(raw_preds < self.noise_threshold, 0.0, raw_preds)

        return {det_id: float(pred) for det_id, pred in zip(det_ids, filtered_preds)}