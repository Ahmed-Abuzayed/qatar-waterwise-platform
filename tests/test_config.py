"""Settings come from environment variables, with safe defaults."""

from __future__ import annotations

import logging
import tomllib

import pytest

from waterwise import config
from waterwise.config import EconomicAssumptions, Settings


def test_folders_follow_the_data_directory(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path)
    assert settings.raw_dir == tmp_path / "raw"
    assert settings.processed_dir == tmp_path / "processed"


def test_default_database_is_a_file_in_the_processed_folder(tmp_path) -> None:
    assert (
        Settings(data_dir=tmp_path).database_url == f"sqlite:///{(tmp_path / 'processed' / 'waterwise.db').as_posix()}"
    )


@pytest.fixture
def load(monkeypatch, tmp_path):
    """Read the settings from environment variables, without a .env file and without the cache."""
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)

    def _load(**variables: str) -> Settings:
        for name, value in variables.items():
            monkeypatch.setenv(f"WATERWISE_{name}", value)
        config.get_settings.cache_clear()
        return config.get_settings()

    yield _load
    config.get_settings.cache_clear()


def test_environment_variables_are_used(load, tmp_path) -> None:
    settings = load(DATA_DIR="elsewhere", SEED="7", WATER_PRICE="9.5", LOG_LEVEL="debug")
    assert settings.data_dir == tmp_path / "elsewhere"
    assert settings.seed == 7
    assert settings.economics.water_price_qar_per_m3 == 9.5
    assert settings.log_level == "DEBUG"


def test_relative_database_path_starts_at_the_project_folder(load, tmp_path) -> None:
    settings = load(DATABASE_URL="sqlite:///other/my.db")
    assert settings.database_url == f"sqlite:///{(tmp_path / 'other' / 'my.db').as_posix()}"


def test_env_file_does_not_override_real_variables(load, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("WATERWISE_ENERGY_PRICE", raising=False)
    (tmp_path / ".env").write_text("# comment\nWATERWISE_SEED=1\nWATERWISE_ENERGY_PRICE='0.3'\n", encoding="utf-8")
    settings = load(SEED="5")
    assert settings.seed == 5
    assert settings.economics.energy_price_qar_per_kwh == 0.3
    monkeypatch.delenv("WATERWISE_ENERGY_PRICE")


@pytest.mark.parametrize(("name", "value"), [("SEED", "abc"), ("WATER_PRICE", "free"), ("ENERGY_PRICE", "-1")])
def test_wrong_values_are_named(load, name: str, value: str) -> None:
    with pytest.raises(ValueError, match=f"WATERWISE_{name}"):
        load(**{name: value})


def test_there_is_one_price_factor_per_hour() -> None:
    assert len(EconomicAssumptions().tou_multipliers) == 24


def test_dashboard_only_answers_on_this_computer() -> None:
    """The prototype has no login."""
    options = tomllib.loads((config.PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert options["server"]["address"] == "localhost"


def test_logging_can_be_set_up_twice() -> None:
    config.configure_logging()
    handlers = len(logging.getLogger().handlers)
    config.configure_logging()
    assert len(logging.getLogger().handlers) == handlers
