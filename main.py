"""Train or test SENSE-MoE on the main benchmarks."""

import argparse
from pathlib import Path

import torch

from sense_moe.data import DATASETS, SEEDS, load_graphs
from sense_moe.evaluation import evaluate, report
from sense_moe.model import SENSEMoE
from sense_moe.training import train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "test"))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", help="e.g. cpu or cuda:0 (default: CUDA if available)")
    args = parser.parse_args()
    if (args.dataset is None) != (args.seed is None):
        parser.error("For a single run, specify both --dataset and --seed.")
    datasets = [args.dataset] if args.dataset else DATASETS
    seeds = [args.seed] if args.seed else SEEDS
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    runs = [(d, s, Path("checkpoints") / f"{d}_{s}.pt") for d in datasets for s in seeds]

    if args.action == "train":
        Path("checkpoints").mkdir(exist_ok=True)
        for dataset, seed, path in runs:
            print(f"Training {dataset} (seed {seed}) on {device}", flush=True)
            train, val, _, scaler = load_graphs(dataset)
            model = train_model(train, val, device, seed)
            torch.save(
                {"dataset": dataset, "seed": seed, "scaler": scaler, "model": model.state_dict()},
                path,
            )
        return

    missing = [str(path) for _, _, path in runs if not path.is_file()]
    if missing:
        raise SystemExit("Missing checkpoints:\n" + "\n".join(missing))
    rows = []
    for dataset, seed, path in runs:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["dataset"], state["seed"]) != (dataset, seed):
            raise ValueError(f"Dataset or seed mismatch in {path}")
        model = SENSEMoE()
        model.load_state_dict(state["model"], strict=True)
        _, val, test, _ = load_graphs(dataset, state["scaler"])
        for protocol, f1, acc in evaluate(model.to(device), val, test, device):
            rows.append((dataset, seed, protocol, f1, acc))
    report(rows, datasets, seeds)


if __name__ == "__main__":
    main()
