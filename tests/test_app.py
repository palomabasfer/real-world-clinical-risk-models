import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from clinical_risk import models  # noqa: E402
from clinical_risk.app.server import create_app  # noqa: E402
from clinical_risk.data.survival import COVARIATES  # noqa: E402
from clinical_risk.report import build_report  # noqa: E402
from clinical_risk.runner import run_all  # noqa: E402
from clinical_risk.survival_study import fit_cox  # noqa: E402


@pytest.fixture()
def client(tmp_path, readmission, survival, tiny):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "benchmark.yaml").write_text("results_dir: results\ndata_dir: data\n")
    from dataclasses import replace

    config = replace(tiny, results_dir=str(tmp_path / "results"))
    run_all(config, readmission, survival, small=True)
    build_report(config, readme=None)

    def factory(_):
        model = models.build("lightgbm", 0, {"model__n_estimators": 30}).fit(
            readmission.X, readmission.y
        )
        return (
            readmission,
            survival,
            model,
            fit_cox(survival.X, survival.time, survival.event, COVARIATES),
        )

    return TestClient(create_app(tmp_path, factory=factory))


def test_results_and_schema(client):
    results = client.get("/api/results").json()
    assert {"readmission", "survival", "findings"} <= set(results)
    schema = client.get("/api/schema").json()
    assert len(schema["stay"]) == 23 and len(schema["patient"]) == 7
    assert client.get("/").status_code == 200


def test_readmission_scoring_returns_probability_and_drivers(client):
    p = [
        client.post("/api/readmission", json={"stay": {"number_inpatient": n}}).json()
        for n in (0, 8)
    ]
    assert 0 < p[0]["probability"] < 1 and p[0]["drivers"]
    assert all(0 <= x["percentile"] <= 1 and x["relative_risk"] > 0 for x in p)


def test_invalid_input_is_a_400_with_a_message(client):
    r = client.post("/api/readmission", json={"stay": {"age_years": 400}})
    assert r.status_code == 400 and "Age" in r.json()["detail"]
    r = client.post("/api/survival", json={"patient": {"ph_ecog": 9}})
    assert r.status_code == 400


def test_survival_curve_is_decreasing(client):
    r = client.post("/api/survival", json={"patient": {"ph_ecog": 1, "sex": "Female"}}).json()
    assert r["survival"][0] == 1.0 and all(a >= b for a, b in zip(r["survival"], r["survival"][1:]))
    assert json.dumps(r)
