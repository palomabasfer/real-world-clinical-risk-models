"""HTTP layer of the app: a thin FastAPI wrapper around `AppService`."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..config import load_config
from .service import AppError, AppService

STATIC = Path(__file__).parent / "static"
REPOSITORY = "https://github.com/palomabasfer/real-world-clinical-risk-models"


class StayRequest(BaseModel):
    stay: dict = Field(default_factory=dict)


class PatientRequest(BaseModel):
    patient: dict = Field(default_factory=dict)


def create_app(root: Path | str, config_path: Path | str | None = None, factory=None) -> FastAPI:
    root = Path(root).resolve()
    config = load_config(config_path or root / "configs" / "benchmark.yaml")
    service = AppService(config, root, factory)
    app = FastAPI(
        title="RiskLens", docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json"
    )

    @app.middleware("http")
    async def revalidate_assets(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(AppError)
    async def bad_request(_, error: AppError):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/api/meta")
    def meta():
        return {"repository": REPOSITORY, **service.meta()}

    @app.get("/api/results")
    def results():
        return service.results()

    @app.get("/api/schema")
    def schema():
        return service.schema()

    @app.post("/api/readmission")
    def readmission(request: StayRequest):
        return service.readmission(request.stay)

    @app.post("/api/survival")
    def survival(request: PatientRequest):
        return service.survival(request.patient)

    @app.get("/")
    def home():
        return FileResponse(STATIC / "index.html")

    app.mount("/", StaticFiles(directory=STATIC), name="static")
    return app
