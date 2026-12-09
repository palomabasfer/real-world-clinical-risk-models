"""Whole pipeline on invented toy tables: no download, seconds."""

import logging

from clinical_risk.config import load_config
from clinical_risk.report import build_report
from clinical_risk.runner import run_all
from clinical_risk.toy import toy_readmission, toy_survival

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config("configs/smoke.yaml")
    run_all(config, toy_readmission(2500), toy_survival(150), force=True, small=True)
    build_report(config, readme=None)
    print("smoke run complete")
