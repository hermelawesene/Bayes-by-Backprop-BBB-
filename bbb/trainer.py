import csv
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        train_loader: DataLoader,
        test_loader: DataLoader,
        config: dict,
        results_dir: Path,
        device: str = "cpu",
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.config = config
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.device = device

        self.n_batches = len(train_loader)
        self.history = []  
        self.log_path = self.results_dir / "metrics.csv"
        self._csv_initialized = False

    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss, total_kl, total_nll = 0.0, 0.0, 0.0
        n_samples = self.config.get("n_samples", 1)

        for x, y in self.train_loader:
            x, y = x.view(x.size(0), -1).to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            loss, kl, nll = self.model.elbo_loss(
                x, y, self.n_batches, n_samples=n_samples
            )
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item()
            total_kl += kl.item()
            total_nll += nll.item()

        n = len(self.train_loader)
        return {
            "train_loss": total_loss / n,
            "train_kl": total_kl / n,
            "train_nll": total_nll / n,
        }

    @torch.no_grad()
    def evaluate(self, loader: DataLoader, mc_samples: int = 10) -> dict:
        self.model.eval()
        map_correct, mc_correct, total = 0, 0, 0
        total_nll = 0.0

        for x, y in loader:
            x, y = x.view(x.size(0), -1).to(self.device), y.to(self.device)

            map_logits = self.model.predict_map(x)
            map_pred = map_logits.argmax(dim=1)
            map_correct += (map_pred == y).sum().item()

            mc_probs = self.model.predict_mc(x, n_samples=mc_samples)
            mc_pred = mc_probs.argmax(dim=1)
            mc_correct += (mc_pred == y).sum().item()

            total_nll += F.cross_entropy(map_logits, y, reduction="sum").item()
            total += y.size(0)

        return {
            "map_acc": 100.0 * map_correct / total,
            "mc_acc": 100.0 * mc_correct / total,
            "nll": total_nll / total,
        }

    def fit(self) -> list:
        epochs = self.config.get("epochs", 20)
        mc_samples_eval = self.config.get("mc_samples_eval", 10)

        print(f"\n{'='*60}")
        print(f"  Bayes by Backprop - MNIST Training")
        print(f"  Epochs: {epochs} | Device: {self.device}")
        print(f"  Batches/epoch: {self.n_batches}")
        print(f"{'='*60}\n")

        for epoch in range(1, epochs + 1):
            t0 = time.time()

            train_metrics = self.train_epoch(epoch)
            test_metrics = self.evaluate(self.test_loader, mc_samples=mc_samples_eval)
            train_eval = self.evaluate(self.train_loader, mc_samples=mc_samples_eval)

            elapsed = time.time() - t0
            row = {
                "epoch": epoch,
                **train_metrics,
                "train_map_acc": train_eval["map_acc"],
                "train_mc_acc": train_eval["mc_acc"],
                "test_map_acc": test_metrics["map_acc"],
                "test_mc_acc": test_metrics["mc_acc"],
                "test_nll": test_metrics["nll"],
                "elapsed_s": round(elapsed, 2),
            }
            self.history.append(row)
            self._write_csv(row)

            print(
                f"Epoch {epoch:>3}/{epochs} | "
                f"Loss {row['train_loss']:8.2f} | "
                f"KL {row['train_kl']:8.2f} | "
                f"Train MAP {row['train_map_acc']:5.2f}% | "
                f"Test MAP {row['test_map_acc']:5.2f}% | "
                f"Test MC {row['test_mc_acc']:5.2f}% | "
                f"{elapsed:.1f}s"
            )

        self.save_checkpoint("final_model.pt")
        print(f"\nTraining complete. Logs saved to {self.log_path}")
        return self.history

    def _write_csv(self, row: dict):
        if not self._csv_initialized:
            with open(self.log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            self._csv_initialized = True
        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writerow(row)

    def save_checkpoint(self, name: str = "checkpoint.pt"):
        path = self.results_dir / name
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "history": self.history,
                "config": self.config,
            },
            path,
        )
        print(f"  Checkpoint saved → {path}")

    def load_checkpoint(self, name: str = "final_model.pt"):
        path = self.results_dir / name
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.history = ckpt.get("history", [])
        print(f"  Checkpoint loaded ← {path}")