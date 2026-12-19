"""Serve the built dashboard and API from one origin for the public demo."""

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from quantscope.api.main import app

ROOT = Path(__file__).resolve().parents[1] / "frontend" / "dist"
app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="dashboard-assets")


@app.get("/", include_in_schema=False)
@app.get("/market", include_in_schema=False)
@app.get("/portfolio", include_in_schema=False)
@app.get("/simulation", include_in_schema=False)
@app.get("/backtesting", include_in_schema=False)
@app.get("/ml", include_in_schema=False)
def dashboard() -> FileResponse:
    """Handle direct links without masking API errors."""
    return FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-cache"})
