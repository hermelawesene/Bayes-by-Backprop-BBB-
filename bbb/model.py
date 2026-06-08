import torch
import torch.nn as nn
import torch.nn.functional as F

from bbb.layer import BayesianLinear


class BayesianNet(nn.Module):
    def __init__(
        self,
        in_dim: int = 784,
        hidden_dims: list = None,
        out_dim: int = 10,
        prior_mu: float = 0.0,
        prior_sigma: float = 0.1,
        n_samples: int = 1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [400, 400]

        self.n_samples = n_samples

        dims = [in_dim] + hidden_dims + [out_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(
                BayesianLinear(
                    dims[i], dims[i + 1],
                    prior_mu=prior_mu,
                    prior_sigma=prior_sigma,
                )
            )
        self.layers = nn.ModuleList(layers)

    def _forward_once(self, x: torch.Tensor, mode: str = "train"):
        total_kl = 0.0
        for i, layer in enumerate(self.layers):
            is_last = (i == len(self.layers) - 1)
            if mode == "train":
                x, kl = layer(x, mode="train")
                total_kl += kl
                if not is_last:
                    x = F.relu(x)
            else:  # 'map' or 'sample'
                x = layer(x, mode=mode)
                if not is_last:
                    x = F.relu(x)
        return x, total_kl


    def forward(self, x: torch.Tensor):
        return self._forward_once(x, mode="train")

    def predict_map(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self._forward_once(x, mode="map")
        return logits

    def predict_mc(self, x: torch.Tensor, n_samples: int = 10) -> torch.Tensor:
        probs = []
        for _ in range(n_samples):
            logits, _ = self._forward_once(x, mode="sample")
            probs.append(F.softmax(logits, dim=-1))
        return torch.stack(probs).mean(0)

    def elbo_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        n_batches: int,
        n_samples: int = None,
    ) -> tuple:
        if n_samples is None:
            n_samples = self.n_samples

        total_kl = 0.0
        total_nll = 0.0
        for _ in range(n_samples):
            logits, kl = self.forward(x)
            nll = F.cross_entropy(logits, y, reduction="sum")
            total_kl += kl
            total_nll += nll

        avg_kl = total_kl / n_samples
        avg_nll = total_nll / n_samples

        loss = avg_kl / n_batches + avg_nll
        return loss, avg_kl / n_batches, avg_nll

   
    def predictive_entropy(self, x: torch.Tensor, n_samples: int = 10) -> torch.Tensor:
        probs = self.predict_mc(x, n_samples)
        entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1)
        return entropy