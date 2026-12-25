"""Run all evaluation studies, draw the charts and write docs/evaluation_report.md.

Usage:
    python scripts/run_evaluation.py                 # full run, replaces the published results
    python scripts/run_evaluation.py --quick         # small run in evaluation/quick, replaces nothing
    python scripts/run_evaluation.py --report-only   # rebuild charts and texts from the saved results
"""

from __future__ import annotations

import os

# Every study runs in its own process. One linear algebra thread per process avoids competition for the processors.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import logging
import time
from pathlib import Path

from waterwise.config import PROJECT_ROOT, configure_logging, get_settings
from waterwise.database.results import store_evaluation
from waterwise.database.session import session_scope
from waterwise.evaluation.charts import draw_charts
from waterwise.evaluation.report import build_report, write_documents
from waterwise.evaluation.runner import QUICK_PLAN, EvaluationPlan, database_rows, run_evaluation
from waterwise.evaluation.saved import SavedResults
from waterwise.service import WaterWise

logger = logging.getLogger("run_evaluation")


def main() -> None:
    """Command-line entry point."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small run, written to evaluation/quick")
    parser.add_argument("--report-only", action="store_true", help="rebuild charts and texts from saved results")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes (default: %(default)s)")
    args = parser.parse_args()

    configure_logging()
    logging.getLogger("waterwise.data").setLevel(logging.WARNING)
    started = time.perf_counter()
    folder = settings.evaluation_dir / "quick" if args.quick else settings.evaluation_dir
    results_folder, charts_folder = folder / "results", folder / "charts"

    if not args.report_only:
        service = WaterWise(settings)
        if not service.ready():
            parser.exit(1, "The database is empty. Run first: python scripts/initialize_database.py\n")
        plan = QUICK_PLAN if args.quick else EvaluationPlan()
        results = run_evaluation(service, plan, workers=args.workers)
        results.save(results_folder)
        with session_scope(service.engine) as session:
            run_id = "quick" if args.quick else "full"
            rows = store_evaluation(session, run_id, database_rows(results.summary))
        logger.info("Stored %d numbers in the database (run %r).", rows, run_id)

    saved = SavedResults.load(results_folder)
    charts = draw_charts(saved, charts_folder)
    logger.info("Drew %d charts in %s", len(charts), charts_folder)
    if args.quick:
        report = folder / "evaluation_report.md"
        report.write_text(build_report(saved), encoding="utf-8")
        written: list[Path] = [report]
    else:
        written = write_documents(saved, PROJECT_ROOT)
    for path in written:
        logger.info("Wrote %s", path)
    logger.info("Finished in %.1f minutes.", (time.perf_counter() - started) / 60.0)


if __name__ == "__main__":
    main()
