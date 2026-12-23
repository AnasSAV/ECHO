"""
Writes the description of the API that the interface's TypeScript types are generated from:

    python scripts/export_openapi.py && (cd ../Frontend && npm run types)
"""
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
OUTPUT = BACKEND / "openapi.json"


def _without_titles(node):
    """Titles only repeat the names, and the library words them differently between versions."""
    if isinstance(node, dict):
        return {key: _without_titles(value) for key, value in node.items()
                if not (key == "title" and isinstance(value, str))}
    return [_without_titles(item) for item in node] if isinstance(node, list) else node


def describe() -> str:
    from app.main import app
    api = _without_titles(app.openapi())
    # Rejected input is handled in one place and looks the same for every request
    for path in api["paths"].values():
        for operation in path.values():
            operation["responses"].pop("422", None)
    for name in ("HTTPValidationError", "ValidationError"):
        api["components"]["schemas"].pop(name, None)
    # Everything outside of paths and schemas may differ between versions of the library
    described = {"openapi": api["openapi"], "info": {"title": "ECHO API", "version": api["info"]["version"]},
                 "paths": api["paths"], "components": {"schemas": api["components"]["schemas"]}}
    return json.dumps(described, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    OUTPUT.write_text(describe())
    print(f"Wrote {OUTPUT}")
