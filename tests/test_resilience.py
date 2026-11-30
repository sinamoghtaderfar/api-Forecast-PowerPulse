"""A model whose library cannot load must not take the whole API down."""

import sys

import pytest

from app import main
from app.services.xgboost_service import XGBoostForecastService


def test_missing_xgboost_library_only_disables_that_model(tmp_path, monkeypatch):
    # ``None`` in sys.modules makes ``import xgboost`` raise ImportError.
    monkeypatch.setitem(sys.modules, "xgboost", None)
    service = XGBoostForecastService(models_dir=tmp_path, calibrate=False)
    service.load_data()
    with pytest.raises(ImportError):
        service.train_model()
    assert not service.is_ready


def test_load_models_continues_after_a_model_fails(monkeypatch):
    class FakeService:
        def __init__(self, name, fail):
            self.model_name, self.fail, self.trained = name, fail, False

        def load_data(self):
            return None

        def train_model(self):
            if self.fail:
                raise ImportError("native library blocked")
            self.trained = True

    services = {"a": FakeService("A", True), "b": FakeService("B", False)}
    monkeypatch.setattr(main, "SERVICES", services)
    main.load_models()
    assert services["b"].trained and not services["a"].trained
