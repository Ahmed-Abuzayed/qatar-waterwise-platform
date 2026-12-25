"""The walkthrough notebook has to keep working when the code changes."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pytest

from waterwise.config import PROJECT_ROOT, get_settings
from waterwise.service import WaterWise


def code_cells() -> list[dict]:
    notebook = json.loads((PROJECT_ROOT / "notebooks" / "walkthrough.ipynb").read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
def test_code_runs_on_the_small_dataset(
    service: WaterWise, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Jupyter is not needed for this, because the cells contain plain Python."""
    monkeypatch.setenv("WATERWISE_DATA_DIR", str(service.settings.data_dir))
    monkeypatch.setenv("WATERWISE_DATABASE_URL", service.settings.database_url)
    plt.switch_backend("Agg")
    get_settings.cache_clear()
    try:
        names: dict[str, object] = {}
        with plt.rc_context():
            for cell in code_cells():
                exec("".join(cell["source"]), names)
        assert len(plt.get_fignums()) == 5
        assert "possible leak" in capsys.readouterr().out
    finally:
        plt.close("all")
        get_settings.cache_clear()


def test_saved_output_comes_from_one_clean_run() -> None:
    cells = code_cells()
    assert [cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1))
    outputs = [output for cell in cells for output in cell["outputs"]]
    assert sum("image/png" in output.get("data", {}) for output in outputs) == 5
    assert not any(output["output_type"] == "error" or output.get("name") == "stderr" for output in outputs)
