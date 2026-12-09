"""Run the experiments: 30-day readmission (diabetes hospitals) and lung-cancer survival."""

import argparse
import logging

from clinical_risk.config import load_config
from clinical_risk.data import load_readmission, load_survival
from clinical_risk.runner import EXPERIMENTS, run_all

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--only", choices=EXPERIMENTS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = load_config(args.config)
    root = f"{config.data_dir}/raw"
    run_all(config, load_readmission(root), load_survival(root), args.only, args.force)
