
#!/usr/bin/env python3

"""Evaluate existing ChemBERTa checkpoints on the held-out test set."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from models import MODELS
from prepare_data import REG, CLS
from finetune import metrics, predict


EXPERIMENTS = [
    {
        "name": "chemberta_finetuned_regression",
        "task": "regression",
        "model_config": "conf/model/chemberta.yaml",
        "run_dir": "runs/sweeps/regression/chemberta/chemberta_regression",
    },
    {
        "name": "chemberta_frozen_regression",
        "task": "regression",
        "model_config": "conf/model/chemberta_frozen.yaml",
        "run_dir": "runs/sweeps/regression/chemberta_frozen/chemberta_frozen_regression",
    },
    {
        "name": "chemberta_finetuned_classification",
        "task": "classification",
        "model_config": "conf/model/chemberta.yaml",
        "run_dir": "runs/sweeps/classification/chemberta/chemberta_classification",
    },
    {
        "name": "chemberta_frozen_classification",
        "task": "classification",
        "model_config": "conf/model/chemberta_frozen.yaml",
        "run_dir": "runs/sweeps/classification/chemberta_frozen/chemberta_classification_frozen",
    },
]


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Evaluation device: {device}")

    data_dir = Path("data")
    output_dir = Path("test_evaluation")
    output_dir.mkdir(exist_ok=True)

    summary = {}

    for experiment in EXPERIMENTS:
        name = experiment["name"]
        task = experiment["task"]
        targets = REG if task == "regression" else CLS

        print(f"\n{'=' * 70}")
        print(f"Evaluating: {name}")
        print(f"{'=' * 70}")

        train = pd.read_csv(data_dir / task / "train.csv")
        test = pd.read_csv(data_dir / task / "test.csv")

        if not len(test):
            raise ValueError(f"Empty test set for {task}")

        model_cfg = OmegaConf.load(experiment["model_config"])
        model_cfg = model_cfg.model

        run_base = Path(experiment["run_dir"])

        seed_results = []

        for seed_index in range(3):
            run_dir = run_base / str(seed_index)
            checkpoint_path = run_dir / "best.pt"

            if not checkpoint_path.exists():
                raise FileNotFoundError(checkpoint_path)

            config_path = run_dir / "config.json"
            run_config = json.loads(config_path.read_text())

            seed = run_config["seed"]

            print(f"\nSeed {seed}: {checkpoint_path}")

            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)


            readout_cfg = OmegaConf.load("conf/readout/mlp.yaml")

            model = MODELS["chemberta"](
                model_cfg,
                readout_cfg,
                len(targets),
                data_dir,
                device
            )
            model.fit_preprocessing(train)

            saved = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=True
            )

            if saved["epoch"] != json.loads(
                (run_dir / "validation_metrics.json").read_text()
            ).get("best_epoch", saved["epoch"]):
                print("Checkpoint epoch:", saved["epoch"])

            model.load_state_dict(saved["model"])

            mean = saved["mean"]
            std = saved["std"]

            predictions = predict(
                model,
                model.loader(
                    test,
                    targets,
                    run_config["train"]["batch_size"]
                ),
                task,
                mean,
                std
            )

            scores = metrics(test, predictions, targets, task)

            seed_output = output_dir / name / f"seed_{seed}"
            seed_output.mkdir(parents=True, exist_ok=True)

            (seed_output / "metrics.json").write_text(
                json.dumps(scores, indent=2)
            )

            prediction_output = test[
                ["SMILES", "Molecule_Name"]
            ].copy()

            prediction_output[targets] = predictions

            prediction_output.to_csv(
                seed_output / "predictions.csv",
                index=False
            )

            print(json.dumps(scores, indent=2))

            seed_results.append(scores)

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        primary = (
            "macro_ST-RAE"
            if task == "regression"
            else "macro_MCC"
        )

        values = [
            result[primary]
            for result in seed_results
        ]

        summary[name] = {
            "task": task,
            "metric": primary,
            "seed_values": values,
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)),
        }

        print(
            f"\n{name}: "
            f"{primary} = "
            f"{summary[name]['mean']:.6f} "
            f"+/- {summary[name]['std']:.6f}"
        )

    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print("\nAll evaluations completed.")
    print(f"Results saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
