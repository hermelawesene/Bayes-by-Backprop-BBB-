from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import numpy as np



def expected_calibration_error(
    probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15
) -> float:
    
    confidences, predictions = probs.max(dim=1)
    accuracies = predictions.eq(labels)

    ece = 0.0
    bin_edges = torch.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean().item()
        bin_acc = accuracies[mask].float().mean().item()
        ece += mask.sum().item() * abs(bin_acc - bin_conf)

    return ece / len(labels)

def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    n_classes = probs.size(1)
    one_hot = F.one_hot(labels, n_classes).float()
    return ((probs - one_hot) ** 2).sum(dim=1).mean().item()


def nll(probs: torch.Tensor, labels: torch.Tensor) -> float:
    return F.nll_loss(probs.log().clamp(min=-100), labels).item()


@torch.no_grad()
def collect_predictions(model, loader, device="cpu", mc_samples=10):
    map_probs_list, mc_probs_list, labels_list = [], [], []

    model.eval()
    for x, y in loader:
        x = x.view(x.size(0), -1).to(device)
        map_logits = model.predict_map(x)
        map_p = F.softmax(map_logits, dim=-1)
        mc_p = model.predict_mc(x, n_samples=mc_samples)

        map_probs_list.append(map_p.cpu())
        mc_probs_list.append(mc_p.cpu())
        labels_list.append(y)

    return {
        "map_probs": torch.cat(map_probs_list),
        "mc_probs": torch.cat(mc_probs_list),
        "labels": torch.cat(labels_list),
    }


def compute_metrics(preds: dict) -> dict:
    mp = preds["map_probs"]
    mcp = preds["mc_probs"]
    y = preds["labels"]

    map_acc = (mp.argmax(1) == y).float().mean().item() * 100
    mc_acc = (mcp.argmax(1) == y).float().mean().item() * 100

    return {
        "map_accuracy_%": round(map_acc, 3),
        "mc_accuracy_%": round(mc_acc, 3),
        "map_nll": round(nll(mp, y), 5),
        "mc_nll": round(nll(mcp, y), 5),
        "map_brier": round(brier_score(mp, y), 5),
        "mc_brier": round(brier_score(mcp, y), 5),
        "map_ece": round(expected_calibration_error(mp, y), 5),
        "mc_ece": round(expected_calibration_error(mcp, y), 5),
    }

def plot_training_curves(history: list, save_path: Optional[Path] = None):
    epochs = [r["epoch"] for r in history]
    train_acc = [r["train_map_acc"] for r in history]
    test_map = [r["test_map_acc"] for r in history]
    test_mc = [r["test_mc_acc"] for r in history]
    loss = [r["train_loss"] for r in history]
    kl = [r["train_kl"] for r in history]
    nll_vals = [r["train_nll"] for r in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, train_acc, label="Train MAP", linewidth=2)
    axes[0].plot(epochs, test_map, label="Test MAP", linewidth=2)
    axes[0].plot(epochs, test_mc, label="Test MC", linewidth=2, linestyle="--")
    axes[0].set_title("Classification Accuracy on MNIST")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, kl, label="KL (scaled)", color="orange", linewidth=2)
    axes[1].plot(epochs, nll_vals, label="NLL", color="red", linewidth=2)
    axes[1].set_title("ELBO Components")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Value")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, loss, color="purple", linewidth=2)
    axes[2].set_title("Total ELBO Loss")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved → {save_path}")
    else:
        plt.show()
    plt.close()


def plot_uncertainty(model, loader, device="cpu", n_samples=50, save_path=None):

    model.eval()
    images, entropies, preds, trues = [], [], [], []

    with torch.no_grad():
        for x, y in loader:
            xf = x.view(x.size(0), -1).to(device)
            ent = model.predictive_entropy(xf, n_samples=n_samples)
            mc_probs = model.predict_mc(xf, n_samples=n_samples)
            pred = mc_probs.argmax(1).cpu()

            images.append(x)
            entropies.append(ent.cpu())
            preds.append(pred)
            trues.append(y)

            if sum(len(e) for e in entropies) >= 1000:
                break

    images = torch.cat(images)[:1000]
    entropies = torch.cat(entropies)[:1000]
    preds = torch.cat(preds)[:1000]
    trues = torch.cat(trues)[:1000]

    wrong_mask = preds != trues
    wrong_images = images[wrong_mask][:16]
    wrong_ent = entropies[wrong_mask][:16]
    wrong_pred = preds[wrong_mask][:16]
    wrong_true = trues[wrong_mask][:16]

    n = min(16, len(wrong_images))
    fig, axes = plt.subplots(2, 8, figsize=(16, 4))
    fig.suptitle("Misclassified digits (darker = higher uncertainty)", fontsize=12)

    for i in range(n):
        ax = axes[i // 8][i % 8]
        img = wrong_images[i].squeeze().numpy()
        alpha = float(wrong_ent[i]) / (entropies.max().item() + 1e-8)
        ax.imshow(img, cmap="Reds", alpha=0.4 + 0.6 * alpha)
        ax.set_title(f"T:{wrong_true[i]} P:{wrong_pred[i]}", fontsize=8)
        ax.axis("off")

    for i in range(n, 16):
        axes[i // 8][i % 8].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Uncertainty plot saved {save_path}")
    else:
        plt.show()
    plt.close()