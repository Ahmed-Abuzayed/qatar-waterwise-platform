"""Create the database and fill it with readings and analysis results.

Usage:
    python scripts/initialize_database.py [--if-missing]
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence

from waterwise.config import configure_logging, get_settings
from waterwise.database import get_engine, is_ready
from waterwise.pipeline import initialize_database

logger = logging.getLogger("initialize_database")


def main(arguments: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--if-missing", action="store_true", help="keep a database that is already complete")
    args = parser.parse_args(arguments)

    configure_logging()
    settings = get_settings()
    if args.if_missing and is_ready(get_engine(settings.database_url)):
        logger.info("The database already exists: %s", settings.database_url)
        return
    started = time.perf_counter()
    initialize_database(settings)
    logger.info("Finished in %.0f s: %s", time.perf_counter() - started, settings.database_url)


if __name__ == "__main__":
    main()
