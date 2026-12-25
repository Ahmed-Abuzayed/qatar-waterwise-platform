"""Central configuration: paths, environment overrides and economic assumptions.

Every monetary or physical constant that is an *assumption* lives here (or in
``waterwise.data.district``) so that it can be found, questioned and changed in one place.
None of the prices below is an official tariff.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SYNTHETIC_DATA_NOTICE = "Synthetic demonstration data. No real building, meter, tariff or utility record is used."


def _load_dotenv(path: Path) -> None:
    """Load ``KEY=VALUE`` lines from ``path`` without overriding existing variables."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc
    if value < 0:
        raise ValueError(f"Environment variable {name} must not be negative, got {value}.")
    return value


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc


@dataclass(frozen=True)
class EconomicAssumptions:
    """Simulated prices and physical conversion factors (assumptions, not official tariffs)."""

    water_price_qar_per_m3: float = 6.0
    energy_price_qar_per_kwh: float = 0.15
    # Electricity embedded in each cubic meter delivered (supply plus local pumping).
    energy_intensity_kwh_per_m3: float = 4.0
    # Simulated time-of-use multipliers on the energy price: cheap at night, dear in the afternoon.
    tou_multipliers: tuple[float, ...] = (
        0.55, 0.55, 0.55, 0.55, 0.55, 0.70,  # 00-05
        0.90, 1.00, 1.00, 1.05, 1.15, 1.25,  # 06-11
        1.35, 1.40, 1.40, 1.40, 1.35, 1.25,  # 12-17
        1.20, 1.15, 1.10, 1.00, 0.85, 0.65,  # 18-23
    )  # fmt: skip

    def __post_init__(self) -> None:
        if len(self.tou_multipliers) != 24:
            raise ValueError("tou_multipliers must contain 24 hourly values.")


@dataclass(frozen=True)
class Settings:
    """Runtime settings, resolved from environment variables with safe local defaults."""

    data_dir: Path = PROJECT_ROOT / "data"
    #: SQLAlchemy address. The default is a SQLite file in the processed folder.
    database_url: str = ""
    seed: int = 42
    log_level: str = "INFO"
    economics: EconomicAssumptions = field(default_factory=EconomicAssumptions)

    def __post_init__(self) -> None:
        if not self.database_url:
            default = f"sqlite:///{(self.processed_dir / 'waterwise.db').as_posix()}"
            object.__setattr__(self, "database_url", default)

    @property
    def raw_dir(self) -> Path:
        """Folder with the generated raw dataset."""
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """Folder with the database and trained artifacts."""
        return self.data_dir / "processed"

    @property
    def sample_dir(self) -> Path:
        """Folder with small committed sample files."""
        return self.data_dir / "sample"

    @property
    def evaluation_dir(self) -> Path:
        """Folder with evaluation results and charts."""
        return PROJECT_ROOT / "evaluation"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings object.

    Call ``get_settings.cache_clear()`` after changing environment variables (used by tests).
    """
    _load_dotenv(PROJECT_ROOT / ".env")
    data_dir = Path(os.getenv("WATERWISE_DATA_DIR") or PROJECT_ROOT / "data")
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    database_url = os.getenv("WATERWISE_DATABASE_URL") or ""
    if database_url.startswith("sqlite:///") and not database_url.startswith("sqlite:////"):
        relative = database_url.removeprefix("sqlite:///")
        if relative and relative != ":memory:" and not Path(relative).is_absolute():
            database_url = f"sqlite:///{(PROJECT_ROOT / relative).as_posix()}"
    return Settings(
        data_dir=data_dir,
        database_url=database_url,
        seed=_env_int("WATERWISE_SEED", 42),
        log_level=(os.getenv("WATERWISE_LOG_LEVEL") or "INFO").upper(),
        economics=EconomicAssumptions(
            water_price_qar_per_m3=_env_float("WATERWISE_WATER_PRICE", 6.0),
            energy_price_qar_per_kwh=_env_float("WATERWISE_ENERGY_PRICE", 0.15),
        ),
    )


def configure_logging(level: str | None = None) -> None:
    """Configure root logging once with a compact, readable format."""
    chosen = (level or get_settings().log_level).upper()
    logging.basicConfig(
        level=getattr(logging, chosen, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().setLevel(getattr(logging, chosen, logging.INFO))
