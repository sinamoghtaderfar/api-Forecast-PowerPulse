"""
Read-only access to the observed history of the forecast target.

The observations come from the same validated dataset the models are trained
on (:func:`app.services.features.read_energy_csv`): consecutive years, no
duplicates and a positive target value for every year. The target is never
imputed - the loader rejects a dataset with a missing target value - so every
returned year is a real observation. Exogenous columns are not exposed.
"""

from __future__ import annotations

import copy
import logging
import threading
from pathlib import Path
from typing import Any

from app.services.base import DEFAULT_DATA_PATH
from app.services.features import read_energy_csv

logger = logging.getLogger(__name__)

REGION = "Germany"
SOURCE = "Our World in Data energy dataset (github.com/owid/energy-data)"


class HistoryService:
    """Annual observations of electricity generation (TWh), loaded once."""

    def __init__(self, data_path: str | Path | None = None) -> None:
        self.data_path = Path(data_path) if data_path else DEFAULT_DATA_PATH
        self._observations: list[dict[str, Any]] | None = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        """Whether the observations have been loaded."""
        return self._observations is not None

    def load(self) -> list[dict[str, Any]]:
        """Read and validate the dataset; raises ``ValueError`` if invalid."""
        raw = read_energy_csv(self.data_path)
        observations = [
            {"year": int(year), "value": float(value)}
            for year, value in zip(raw["year"], raw["y"])
        ]
        with self._lock:
            self._observations = observations
        logger.info(
            "History loaded: %d observations %d-%d",
            len(observations),
            observations[0]["year"],
            observations[-1]["year"],
        )
        return copy.deepcopy(observations)

    def observations(self) -> list[dict[str, Any]]:
        """Observations sorted by year (loaded on first use)."""
        with self._lock:
            cached = self._observations
        if cached is None:
            return self.load()
        return copy.deepcopy(cached)
