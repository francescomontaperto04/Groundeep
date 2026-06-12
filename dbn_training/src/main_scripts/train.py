"""
Minimal training entrypoint.
- Reads a YAML config (default: src/configs/training_config.yaml)
- Trains iDBN according to `algorithm`
"""

import argparse
import torch
import os
import yaml
import wandb
import logging
from pathlib import Path
import sys

# === PATH SETUP ===
current_dir = os.getcwd()
project_root = os.path.abspath(os.path.join(current_dir, '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
if current_dir not in sys.path:
    sys.path.append(current_dir)

from src.classes.gdbn_model import iDBN
from src.datasets.uniform_dataset import create_dataloaders_uniform, create_dataloaders_zipfian

# === LOGGING SETUP ===
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [BACKEND] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("groundeep.backend")

def _parse_args():
    ap = argparse.ArgumentParser("Train iDBN from YAML config")
    ap.add_argument("--config", type=Path, default=Path("src/configs/training_config.yaml"))
    return ap.parse_args()


def run_training(config_path: Path | None = None):
    """
    Main training function. Accepts an optional config_path for reuse from wrappers.
    """
    if config_path is None:
        args = _parse_args()
        config_path = args.config

    if not Path(config_path).exists():
        logger.error(f"Config file not found at {config_path}")
        raise FileNotFoundError(f"Config file not found at {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    params = {
        "ALGORITHM": config['algorithm'],
        "LEARNING_RATE": config['learning_rate'],
        "WEIGHT_PENALTY": config['weight_penalty'],
        "INIT_MOMENTUM": config['init_momentum'],
        "FINAL_MOMENTUM": config['final_momentum'],
        "LEARNING_RATE_DYNAMIC": True,
        "CD": config['cd_k'],
        "EPOCHS": config['epochs'],
        "SPARSITY": config['sparsity'],
        "SPARSITY_FACTOR": config['sparsity_factor'],
        "SAVE_PATH": config['save_path'],
        "SAVE_NAME": config['save_name'],
    }
    layer_sizes_list = config['layer_sizes_list']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    distribution = str(config.get("dataset_distribution", "uniform")).lower()
    if distribution == "zipfian":
        logger.info("Using Zipfian-weighted dataloader.")
        train_loader, val_loader, _ = create_dataloaders_zipfian(
            data_path=config['dataset_path'],
            data_name=config['dataset_name'],
            batch_size=config['batch_size'],
            num_workers=config.get('num_workers', 0),
            multimodal_flag=config['multimodal_flag']
        )
    elif distribution == "uniform":
        logger.info("Using uniform dataloader.")
        train_loader, val_loader, _ = create_dataloaders_uniform(
            data_path=config['dataset_path'],
            data_name=config['dataset_name'],
            batch_size=config['batch_size'],
            num_workers=config.get('num_workers', 0),
            multimodal_flag=config['multimodal_flag']
        )
    else:
        logger.error(f"Unknown dataset_distribution '{distribution}'.")
        raise ValueError(f"Unknown dataset_distribution '{distribution}'. Expected 'uniform' or 'zipfian'.")

    # === WANDB SETUP CONDITIONAL ===
    wandb_mode = os.environ.get("WANDB_MODE", "online")
    wandb_run = None
    
    if wandb_mode == "disabled":
        logger.info("WandB is explicitly disabled via environment variables.")
    elif wandb_mode == "offline":
        logger.info("WandB initialized in OFFLINE mode (no cloud sync).")
        wandb_run = wandb.init(project="groundeep-diagnostics", mode="offline")
    else:
        logger.info("WandB initialized in ONLINE mode.")
        wandb_run = wandb.init(project="groundeep-diagnostics")

    for layer_sizes in layer_sizes_list:
        arch_name = '_'.join(map(str, layer_sizes))
        full_arch_name = f"{params['ALGORITHM']}_{params['SAVE_NAME']}_{arch_name}"
        save_path = f"{params['SAVE_PATH']}_{full_arch_name}.pkl"
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        if params["ALGORITHM"] == "i":
            logger.info(f"Starting training for architecture: {full_arch_name}")
            dbn = iDBN(
                layer_sizes=[10000] + layer_sizes,
                params=params,
                dataloader=train_loader,
                val_loader=val_loader,
                device=device,
                wandb_run=wandb_run
            )
            dbn.train(epochs=params["EPOCHS"])
            dbn.save_model(save_path)
        else:
            logger.error(f"Algorithm '{params['ALGORITHM']}' is not supported. Only 'i' (iDBN) is available.")

    logger.info("Training complete for all architectures.")
    
    if wandb_run is not None:
        wandb.finish()

if __name__ == "__main__":
    run_training()