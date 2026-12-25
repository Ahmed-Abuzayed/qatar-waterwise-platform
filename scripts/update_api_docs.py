"""Ask the API the documented examples and write its answers into the documentation.

Usage:
    python scripts/update_api_docs.py

Needs the default database. Writes src/waterwise/api/example_answers.json (shown by the page /docs) and docs/api.md.
"""

from __future__ import annotations

import json
import logging
import shlex
from collections.abc import Mapping
from itertools import batched
from typing import Any

from fastapi.testclient import TestClient

from waterwise.api.app import create_app
from waterwise.api.examples import ANSWERS_FILE, EXAMPLES, Example, main_example
from waterwise.config import PROJECT_ROOT, Settings, configure_logging
from waterwise.evaluation.report import replace_block
from waterwise.service import WaterWise

logger = logging.getLogger("update_api_docs")

GUIDE = PROJECT_ROOT / "docs" / "api.md"
SERVER = "http://localhost:8000"
#: Longer lists are cut to this number of entries, or to one entry if the entries are long.
MAX_ENTRIES = 3
LINE_WIDTH = 120


def shorten(value: Any, name: str = "", notes: dict[str, str] | None = None) -> tuple[Any, dict[str, str]]:
    """Cut long lists and note how many entries they had."""
    notes = {} if notes is None else notes
    if isinstance(value, dict):
        return {key: shorten(item, key, notes)[0] for key, item in value.items()}, notes
    if not isinstance(value, list):
        return value, notes
    if len(value) > MAX_ENTRIES:
        short = all(len(json.dumps(item)) <= LINE_WIDTH for item in value[:MAX_ENTRIES])
        shown = MAX_ENTRIES if short else 1
        notes.setdefault(name, f"{shown} of {len(value)}")
        value = value[:shown]
    return [shorten(item, name, notes)[0] for item in value], notes


def compact_json(value: Any, indent: int = 0) -> str:
    """Write JSON with short objects and lists on one line."""
    line = json.dumps(value, ensure_ascii=False)
    if indent + len(line) <= LINE_WIDTH or not isinstance(value, dict | list):
        return line
    if isinstance(value, dict):
        start, end, items = "{", "}", list(value.values())
        rows = [f"{json.dumps(k, ensure_ascii=False)}: {compact_json(v, indent + 2)}" for k, v in value.items()]
    else:
        start, end, items = "[", "]", value
        rows = [compact_json(v, indent + 2) for v in value]
    if all(isinstance(v, int | float) for v in items):
        rows = [", ".join(group) for group in batched(rows, 4)]
    inner = " " * (indent + 2)
    return f"{start}\n" + ",\n".join(inner + row for row in rows) + f"\n{' ' * indent}{end}"


def command(example: Example) -> str:
    """Return the request as a command for the terminal."""
    if example.body is None:
        return f"curl {shlex.quote(SERVER + example.url)}"
    return (
        f"curl -X POST {SERVER}{example.path} \\\n"
        '  -H "Content-Type: application/json" \\\n'
        f"  -d {shlex.quote(json.dumps(example.body))}"
    )


def guide_block(specification: Mapping[str, Any], answers: Mapping[str, Mapping[str, Any]]) -> str:
    """Return the section of the API guide with one request and one answer for every endpoint."""
    parts = []
    for path, saved in answers.items():
        example = main_example(path)
        # The first paragraph of the text in the code of the endpoint.
        purpose = specification["paths"][path][example.method.lower()]["description"].split("\n\n")[0]
        parts.append(f"### {example.method} {path}\n\n{purpose}\n\n**Example:** {example.summary}")
        parts.append(f"```bash\n{command(example)}\n```")
        parts.append(f"```json\n{compact_json(saved['answer'])}\n```")
        if saved["shortened"]:
            cut = ", ".join(f"`{name or 'answer'}` ({note})" for name, note in saved["shortened"].items())
            parts.append(f"Shortened lists: {cut}.")
        others = [x for x in EXAMPLES if x.path == path and x != example]
        if others:
            more = "\n".join(f"- {x.summary}: `{json.dumps(x.body)}`" for x in others)
            parts.append(f"Other requests:\n\n{more}")
    return "\n\n".join(parts)


def ask(client: TestClient, example: Example) -> dict[str, Any]:
    """Send one example and return the shortened answer."""
    response = client.request(example.method, example.url, json=example.body)
    response.raise_for_status()
    answer, notes = shorten(response.json())
    return {"answer": answer, "shortened": notes}


def main() -> None:
    """Command-line entry point."""
    configure_logging()
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    # Always the default settings: a price in a local .env file must not change the published answers.
    service = WaterWise(Settings())
    if not service.ready() or service.info["seed"] != str(Settings.seed):
        raise SystemExit(
            "The examples belong to the default dataset. Run first: python scripts/generate_demo_data.py --seed 42 and "
            "then python scripts/initialize_database.py"
        )
    app = create_app(service)
    client = TestClient(app)
    answers = {path: ask(client, main_example(path)) for path in dict.fromkeys(x.path for x in EXAMPLES)}
    ANSWERS_FILE.write_text(json.dumps(answers, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    block = guide_block(app.openapi(), answers)
    GUIDE.write_text(replace_block(GUIDE.read_text(encoding="utf-8"), "examples", block), encoding="utf-8")
    logger.info("Wrote %d answers to %s and %s", len(answers), ANSWERS_FILE, GUIDE)


if __name__ == "__main__":
    main()
