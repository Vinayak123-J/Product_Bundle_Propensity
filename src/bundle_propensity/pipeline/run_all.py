"""Unified CLI orchestrator for the end-to-end ML pipeline."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

from bundle_propensity.pipeline.association_rules import run_association_rules
from bundle_propensity.pipeline.backtest_decision_engine import generate_and_save_backtest
from bundle_propensity.pipeline.build_datasets import run_customer_dataset
from bundle_propensity.pipeline.data.catalogue import build_product_catalogue
from bundle_propensity.pipeline.data.cleanse import cleanse_transactions
from bundle_propensity.pipeline.eda import run_eda
from bundle_propensity.pipeline.train_propensity import train_propensity_models
from bundle_propensity.pipeline.train_recommender import train_product_recommender
from bundle_propensity.pipeline.transform_features import transform_features

PIPELINE_STEPS: dict[str, Callable[[], object]] = {
    "eda": run_eda,
    "cleanse": cleanse_transactions,
    "customer_features": run_customer_dataset,
    "transform_features": transform_features,
    "association_rules": run_association_rules,
    "train_propensity": train_propensity_models,
    "catalogue": build_product_catalogue,
    "train_recommender": train_product_recommender,
    "backtest_decision_engine": generate_and_save_backtest,
}


def run_pipeline(steps: list[str] | None = None) -> None:
    """Execute selected pipeline steps in dependency order."""
    ordered_steps = list(PIPELINE_STEPS.keys()) if not steps else steps
    for step_name in ordered_steps:
        if step_name not in PIPELINE_STEPS:
            raise ValueError(
                f"Unknown pipeline step '{step_name}'. Valid steps: {', '.join(PIPELINE_STEPS)}"
            )
        logging.getLogger(__name__).info(f"\n=== Running step: {step_name} ===")
        PIPELINE_STEPS[step_name]()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Run product bundle propensity ML pipeline steps.")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=list(PIPELINE_STEPS.keys()),
        help="Specific ordered steps to run. Runs all steps if omitted.",
    )
    args = parser.parse_args()
    run_pipeline(args.steps)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
