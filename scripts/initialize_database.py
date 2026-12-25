"""Create the database and fill it with readings and analysis results.

Usage:
    python scripts/initialize_database.py
"""

from __future__ import annotations

import logging
import time

from waterwise.config import configure_logging, get_settings
from waterwise.pipeline import initialize_database

logger = logging.getLogger("initialize_database")


def main() -> None:
    """Command-line entry point."""
    configure_logging()
    settings = get_settings()
    started = time.perf_counter()
    initialize_database(settings)
    logger.info("Finished in %.0f s: %s", time.perf_counter() - started, settings.database_url)


if __name__ == "__main__":
    main()
