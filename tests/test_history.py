import shutil

import pandas as pd
import pytest

from app.dependencies import history_service
from app.services.base import DEFAULT_DATA_PATH
from app.services.history import HistoryService


def test_history_returns_the_validated_observations(client, raw):
    response = client.get("/history")
    assert response.status_code == 200
    body = response.json()
    observations = body["observations"]
    years = [point["year"] for point in observations]
    assert years == raw["year"].tolist()
    assert years == list(range(1985, 2026))
    assert [point["value"] for point in observations] == pytest.approx(
        raw["y"].tolist()
    )
    assert all(set(point) == {"year", "value"} for point in observations)
    meta = body["metadata"]
    assert meta == {
        "target": "electricity_generation",
        "unit": "TWh",
        "region": "Germany",
        "source": meta["source"],
        "first_year": 1985,
        "last_year": 2025,
        "n_observations": 41,
        "imputed": False,
    }
    assert "owid" in meta["source"].lower()


def test_history_matches_the_csv_file_exactly(client):
    csv = pd.read_csv(DEFAULT_DATA_PATH)
    body = client.get("/history").json()
    assert {p["year"]: p["value"] for p in body["observations"]} == dict(
        zip(csv["year"], csv["electricity_generation"].astype(float))
    )


def test_last_observation_is_the_persistence_origin(client):
    history = client.get("/history").json()["observations"]
    persistence = client.get("/forecast/persistence", params={"years_ahead": 1}).json()
    assert persistence["forecast"][0]["year"] == history[-1]["year"] + 1
    assert persistence["forecast"][0]["forecast"] == pytest.approx(history[-1]["value"])


def test_history_is_listed_and_read_only(client):
    assert client.get("/").json()["endpoints"]["history"] == "/history"
    assert client.post("/history").status_code == 405


def test_history_unavailable_returns_503_without_details(client, monkeypatch):
    monkeypatch.setattr(history_service, "_observations", None)
    monkeypatch.setattr(history_service, "data_path", DEFAULT_DATA_PATH / "missing")
    response = client.get("/history")
    assert response.status_code == 503
    assert response.json() == {"detail": "Historical data is not available"}


def test_missing_target_values_are_rejected_not_invented(tmp_path):
    data = tmp_path / "data.csv"
    frame = pd.read_csv(DEFAULT_DATA_PATH)
    frame.loc[frame["year"] == 2010, "electricity_generation"] = None
    frame.to_csv(data, index=False)
    with pytest.raises(ValueError, match="present and positive"):
        HistoryService(data).load()


def test_returned_observations_are_copies(tmp_path):
    data = tmp_path / "data.csv"
    shutil.copy(DEFAULT_DATA_PATH, data)
    service = HistoryService(data)
    assert not service.is_ready
    first = service.observations()
    assert service.is_ready
    first[0]["value"] = -1.0
    assert service.observations()[0]["value"] > 0
