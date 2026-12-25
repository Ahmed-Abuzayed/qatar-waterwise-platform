"""Water demand forecasting."""

from .features import HORIZON_LABELS, HORIZONS
from .models import MODEL_LABELS
from .service import ForecastError, ForecastService

__all__ = ["HORIZONS", "HORIZON_LABELS", "MODEL_LABELS", "ForecastError", "ForecastService"]
