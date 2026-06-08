import yaml
from pathlib import Path


DEFAULTS = {
    "data_dir": "./data",
    "batch_size": 128,
    "val_split": 0.0,
    "num_workers": 0,
    "in_dim": 784,
    "hidden_dims": [400, 400],
    "out_dim": 10,
    "prior_mu": 0.0,
    "prior_sigma": 0.1,
    "epochs": 20,
    "lr": 1e-3,
    "n_samples": 1,          
    "mc_samples_eval": 10,   
    "results_dir": "./results/bbb",
    "device": "cpu",
}


def load_config(yaml_path: str = None) -> dict:
    cfg = dict(DEFAULTS)
    if yaml_path is not None:
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")
        with open(path) as f:
            user_cfg = yaml.safe_load(f) or {}
        cfg.update(user_cfg)
    return cfg


def print_config(cfg: dict):
    print("\n── Configuration ──────────────────────────────────────")
    for k, v in cfg.items():
        print(f"  {k:<22} = {v}")
    print("\n")