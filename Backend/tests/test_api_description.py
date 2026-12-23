import runpy
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_openapi.py"


def test_the_exported_description_is_current():
    """The interface's types are generated from openapi.json, so it has to follow the code."""
    script = runpy.run_path(str(SCRIPT))
    assert script["OUTPUT"].read_text() == script["describe"](), (
        "The API has changed. Run: python scripts/export_openapi.py && (cd ../Frontend && npm run types)")
