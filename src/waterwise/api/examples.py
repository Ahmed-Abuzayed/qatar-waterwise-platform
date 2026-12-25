"""Example requests and answers for the API documentation.

The file ``example_answers.json`` has real answers for the default dataset. Long lists are shortened. After a change of
the API, ``scripts/update_api_docs.py`` asks for new answers and rewrites ``docs/api.md``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

ANSWERS_FILE = Path(__file__).with_name("example_answers.json")


@dataclass(frozen=True)
class Example:
    """One request. The documentation shows the answer to the first example of every endpoint."""

    path: str
    summary: str
    #: Content of a POST request. ``None`` means GET.
    body: dict[str, Any] | None = None
    query: dict[str, Any] = field(default_factory=dict)

    @property
    def method(self) -> str:
        """HTTP method."""
        return "GET" if self.body is None else "POST"

    @property
    def url(self) -> str:
        """Path with the query string."""
        return f"{self.path}?{urlencode(self.query, safe=':')}" if self.query else self.path


EXAMPLES = (
    Example("/health", "State of the service"),
    Example("/buildings", "All buildings"),
    Example("/meters", "Meters of the hotel", query={"building_id": "HTL-01"}),
    Example(
        "/readings",
        "Two hours of one meter",
        query={"meter_id": "MTR-HTL-GR", "start": "2026-09-30T06:00:00", "limit": 2},
    ),
    Example("/forecast", "District, next day", {"horizon": "day"}),
    Example("/forecast", "Hotel, next day", {"horizon": "day", "scope": "building", "scope_id": "HTL-01"}),
    Example("/forecast", "One meter, next week", {"horizon": "week", "scope": "meter", "scope_id": "MTR-HTL-GR"}),
    Example("/detect-anomalies", "Open alerts of the hotel", {"active_only": True, "building_id": "HTL-01"}),
    Example("/detect-anomalies", "All open alerts", {"active_only": True}),
    Example("/detect-anomalies", "All possible leaks of the year", {"classifications": ["possible_leak"]}),
    Example("/recommendations", "Most important action", {"limit": 1}),
    Example("/recommendations", "All actions, with a higher water price", {"scenario": {"water_price": 9}}),
    Example("/optimize-district", "Expected day", {}),
    Example(
        "/optimize-district",
        "Hot day with a mall event and a tight limit",
        {
            "scenario": {
                "temperature_offset_c": 5,
                "visitors": 1500,
                "peak_limit_m3h": 36,
                "conservation_target_pct": 6,
            }
        },
    ),
    Example("/game-theory/analyze", "Expected day", {}),
    Example("/game-theory/analyze", "Only the hotel and the irrigated areas", {"buildings": ["HTL-01", "LND-01"]}),
    Example("/evaluate", "Forecasts only", {"components": ["forecasting"]}),
    Example("/evaluate", "All parts", {}),
)

#: Real messages for the three kinds of errors that the API explains itself.
ERROR_EXAMPLES: dict[int, dict[str, str]] = {
    400: {"code": "invalid_data", "message": "start must not be after end."},
    404: {"code": "not_found", "message": "Unknown building 'NOPE'. See GET /buildings."},
    503: {
        "code": "database_not_ready",
        "message": "The database is not ready. Run: python scripts/generate_demo_data.py and then "
        "python scripts/initialize_database.py",
    },
}


def main_example(path: str) -> Example:
    """Return the example with the documented answer."""
    return next(x for x in EXAMPLES if x.path == path)


def request_examples(path: str) -> dict[str, dict[str, Any]]:
    """Return the example requests of an endpoint for the interactive documentation."""
    chosen = [x for x in EXAMPLES if x.path == path]
    return {f"example_{i}": {"summary": x.summary, "value": x.body} for i, x in enumerate(chosen, start=1)}


@cache
def saved_answers() -> dict[str, dict[str, Any]]:
    """Return the shortened answer (``answer``) and the shortened lists (``shortened``) for every path."""
    if not ANSWERS_FILE.is_file():
        return {}
    return json.loads(ANSWERS_FILE.read_text(encoding="utf-8"))


def success(path: str) -> dict[int | str, dict[str, Any]]:
    """Describe the successful answer of an endpoint, with an example."""
    saved = saved_answers().get(path)
    if saved is None:
        return {}
    note = " Long lists in the example are shortened." if saved["shortened"] else ""
    return {
        200: {
            "description": f"Successful response.{note}",
            "content": {"application/json": {"example": saved["answer"]}},
        }
    }
