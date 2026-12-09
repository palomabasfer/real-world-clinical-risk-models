"""Run the experiments and write results/*.json. Resumable: finished experiments whose settings
have not changed are skipped."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .config import Config
from .data import Readmission, Survival
from .readmission_study import run_readmission
from .survival_study import run_survival

log = logging.getLogger(__name__)
EXPERIMENTS = ("readmission", "survival")


def path_of(config: Config, name: str) -> Path:
    return Path(config.results_dir) / f"{name}.json"


def load(config: Config, name: str) -> dict | None:
    path = path_of(config, name)
    return json.loads(path.read_text()) if path.exists() else None


def is_done(config: Config, name: str) -> bool:
    saved = load(config, name)
    return bool(saved) and saved.get("fingerprint") == config.fingerprint()


def save(config: Config, name: str, payload: dict) -> None:
    path = path_of(config, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"fingerprint": config.fingerprint(), **payload}))


def run_all(
    config: Config,
    readmission: Readmission,
    survival: Survival,
    only: str | None = None,
    force: bool = False,
    small: bool = False,
) -> None:
    for name in EXPERIMENTS:
        if only and only != name:
            continue
        if is_done(config, name) and not force:
            log.info("%s: up to date, skipping (use --force to rerun)", name)
            continue
        log.info("=== %s ===", name)
        payload = (
            run_readmission(config, readmission, small)
            if name == "readmission"
            else run_survival(config, survival, small)
        )
        save(config, name, payload)
