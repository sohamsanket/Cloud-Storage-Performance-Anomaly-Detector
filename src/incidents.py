"""Group consecutive alerts for one cluster into incidents."""

from dataclasses import dataclass

import pandas as pd


@dataclass
class Incident:
    start: pd.Timestamp
    peak_score: float
    readings: int = 1
    closed: pd.Timestamp | None = None


class IncidentTracker:
    def __init__(self):
        self.active = None
        self.incidents = []

    def update(self, timestamp, score):
        if pd.isna(score):
            return None
        if score > 0:
            if self.active is None:
                self.active = Incident(timestamp, score)
                self.incidents.append(self.active)
                return "opened"
            self.active.readings += 1
            self.active.peak_score = max(self.active.peak_score, score)
        elif self.active is not None:
            self.active.closed = timestamp
            self.active = None
            return "closed"
        return None
