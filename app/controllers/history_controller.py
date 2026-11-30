"""Read-only endpoint for the observed history of the forecast target."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from app.dependencies import history_service
from app.schemas import HistoryResponse
from app.services.history import REGION, SOURCE

logger = logging.getLogger(__name__)

router = APIRouter(tags=["History"])


@router.get("/history", response_model=HistoryResponse)
def get_history() -> dict[str, Any]:
    """Observed annual electricity generation (TWh) from the validated dataset."""
    try:
        observations = history_service.observations()
    except Exception as exc:
        logger.exception("Historical data could not be loaded")
        raise HTTPException(
            status_code=503, detail="Historical data is not available"
        ) from exc
    if not observations:
        raise HTTPException(status_code=503, detail="Historical data is not available")
    return {
        "observations": observations,
        "metadata": {
            "region": REGION,
            "source": SOURCE,
            "first_year": observations[0]["year"],
            "last_year": observations[-1]["year"],
            "n_observations": len(observations),
        },
    }
