import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bbb.config import load_config, print_config
from bbb.data import get_mnist_loaders, dataset_stats
from bbb.model import BayesianNet
from bbb.trainer import Trainer
from bbb.metrics import collect_predictions, compute_metrics, plot_training_curves, plot_uncertainty


def parse_args():
    p = argparse.ArgumentParser(description="BBB on MNIST")
    p.add_argument("--config", type=str, default=None, help="Path to YAML config")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--hidden_dims", type=int, nargs="+", default=None)
    p.add_argument("--prior_sigma", type=float, default=None)
    p.add_argument("--n_samples", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--results_dir", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    cfg = load_config(args.config)
    for key in ["epochs", "lr", "batch_size", "hidden_dims", "prior_sigma",
                "n_samples", "device", "results_dir"]:
        val = getattr(args, key)
        if val is not None:
            cfg[key] = val

    print_config(cfg)

    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg["device"] = device

    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MNIST...")
    train_loader, val_loader, test_loader = get_mnist_loaders(
        data_dir=cfg["data_dir"],
        batch_size=cfg["batch_size"],
        val_split=cfg.get("val_split", 0.0),
        num_workers=cfg.get("num_workers", 0),
    )
    print(f"  Train: {dataset_stats(train_loader)}")
    print(f"  Test:  {dataset_stats(test_loader)}")

    model = BayesianNet(
        in_dim=cfg["in_dim"],
        hidden_dims=cfg["hidden_dims"],
        out_dim=cfg["out_dim"],
        prior_mu=cfg["prior_mu"],
        prior_sigma=cfg["prior_sigma"],
        n_samples=cfg["n_samples"],
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {model.__class__.__name__} | Variational params: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        train_loader=train_loader,
        test_loader=test_loader,
        config=cfg,
        results_dir=results_dir,
        device=device,
    )
    history = trainer.fit()

    print("\n── Final Evaluation ───────────────────────────────────────")
    preds = collect_predictions(
        model, test_loader, device=device,
        mc_samples=cfg.get("mc_samples_eval", 10),
    )
    metrics = compute_metrics(preds)
    for k, v in metrics.items():
        print(f"  {k:<25} {v}")

    metrics_path = results_dir / "final_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics saved → {metrics_path}")

    plot_training_curves(history, save_path=results_dir / "training_curves.png")
    plot_uncertainty(model, test_loader, device=device,
                     save_path=results_dir / "uncertainty_misclassified.png")



if __name__ == "__main__":
    main()