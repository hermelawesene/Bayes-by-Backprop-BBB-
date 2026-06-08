import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class BayesianLinear(nn.Module):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_mu: float = 0.0,
        prior_sigma: float = 0.1,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias

        self.weight_mu = nn.Parameter(
            torch.empty(out_features, in_features).normal_(0, 0.1)
        )
        rho_init = math.log(math.expm1(prior_sigma))
        self.weight_rho = nn.Parameter(
            torch.full((out_features, in_features), rho_init)
        )

        if bias:
            self.bias_mu = nn.Parameter(torch.zeros(out_features))
            self.bias_rho = nn.Parameter(torch.full((out_features,), rho_init))
        else:
            self.register_parameter("bias_mu", None)
            self.register_parameter("bias_rho", None)

        self.prior_mu = prior_mu
        self.prior_sigma = prior_sigma
        self.prior_log_sigma = math.log(prior_sigma)

    @staticmethod
    def _sigma(rho: torch.Tensor) -> torch.Tensor:
        return F.softplus(rho)

    def kl_divergence(self) -> torch.Tensor:
        w_sigma = self._sigma(self.weight_rho)
        kl_w = (
            self.prior_log_sigma
            - torch.log(w_sigma)
            + (w_sigma**2 + (self.weight_mu - self.prior_mu) ** 2)
            / (2 * self.prior_sigma**2)
            - 0.5
        ).sum()

        if self.bias_mu is not None:
            b_sigma = self._sigma(self.bias_rho)
            kl_b = (
                self.prior_log_sigma
                - torch.log(b_sigma)
                + (b_sigma**2 + (self.bias_mu - self.prior_mu) ** 2)
                / (2 * self.prior_sigma**2)
                - 0.5
            ).sum()
        else:
            kl_b = 0.0

        return kl_w + kl_b

    def forward(
        self, x: torch.Tensor, mode: str = "train"
    ):
        assert mode in {"train", "sample", "map"}, f"Unknown mode: {mode}"

        if mode == "map":
            out = F.linear(x, self.weight_mu, self.bias_mu)
            return out

        if mode == "sample":
            w_sigma = self._sigma(self.weight_rho)
            w = self.weight_mu + w_sigma * torch.randn_like(w_sigma)
            b = None
            if self.bias_mu is not None:
                b_sigma = self._sigma(self.bias_rho)
                b = self.bias_mu + b_sigma * torch.randn_like(b_sigma)
            return F.linear(x, w, b)

        w_sigma = self._sigma(self.weight_rho)
        z_mu = F.linear(x, self.weight_mu, self.bias_mu)
        z_var = F.linear(x.pow(2), w_sigma.pow(2))
        if self.bias_mu is not None:
            b_sigma = self._sigma(self.bias_rho)
            z_var = z_var + b_sigma.pow(2)

        z = z_mu + torch.sqrt(z_var + 1e-8) * torch.randn_like(z_mu)
        kl = self.kl_divergence()
        return z, kl