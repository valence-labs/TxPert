import os
import sys
import hydra

from omegaconf import DictConfig, OmegaConf

import torch

import wandb

import traceback
import warnings
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning import Trainer

from gspp.predictor import PertPredictor
from gspp.data.datamodule import PertDataModule
from gspp.data.graphmodule import GSPGraph
from gspp.data.coverage import check_pert_graph_coverage
from gspp.constants import ensure_cache_directories
import gspp.constants as cs
from gspp.public_data import ensure_public_data  # also registers ${public_data:...}

from lightning.pytorch.callbacks import EarlyStopping

from gspp.utils import (
    apply_full_determinism,
    configure_logging,
    set_seed,
    modify_config,
)
from gspp.metrics import reset_metric_caches

# wandb writes run files to $WANDB_DIR (default: ./wandb). Set WANDB_DIR to redirect.


@hydra.main(config_name="config", config_path="configs", version_base="1.3")
def main(cfg: DictConfig):
    OmegaConf.set_struct(cfg, False)
    try:
        train(cfg)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise


def get_checkpoint_dir(cfg, dm):
    """
    Create checkpoint directory path based on config and model parameters

    Args:
        cfg: The config object containing datamodule settings
        model: The TxPert model instance containing pert_model_type
    """
    dataset_id = dm.get_dataset_identifier()

    model_type = cfg.model.pert_model.model_type

    checkpoint_dir = os.path.join(dm.cache_dir, "checkpoints", dataset_id, model_type)

    if wandb.run:
        checkpoint_dir = os.path.join(checkpoint_dir, wandb.run.dir.split("/")[-1])

    return checkpoint_dir


def load_checkpoint(
    cfg: DictConfig, datamodule, graph, device: str, **kwargs
) -> PertPredictor:
    """Load ``cfg.checkpoint_path`` into a PertPredictor built for this data and graph."""
    return PertPredictor.load_from_checkpoint(
        cfg.checkpoint_path,
        input_dim=datamodule.input_dim,
        output_dim=datamodule.output_dim,
        adata_output_dim=datamodule.adata_output_dim,
        graph=graph,
        model_args=OmegaConf.to_container(cfg.model, resolve=True),
        device=device,
        match_cntr_for_eval=cfg.training.get("match_cntr_for_eval", True),
        save_results=(
            OmegaConf.to_container(cfg.training.save_results, resolve=True)
            if "save_results" in cfg.training
            else {}
        ),
        **kwargs,
    ).to(device)


def train(cfg: DictConfig):
    OmegaConf.set_struct(
        cfg, False
    )  # modify_config adds keys; also when called directly
    configure_logging()
    ensure_cache_directories(verbose=True)
    if cfg.get("download_public_data", False):
        ensure_public_data()

    gpu_available = torch.cuda.is_available()
    device = "cuda" if gpu_available else "cpu"

    if cfg.training.get("fully_deterministic", False):
        apply_full_determinism(
            warn_only=cfg.training.get("deterministic_warn_only", True)
        )
    set_seed(cfg.training.seed)
    # The cached control/perturbation means are keyed by cell type alone, so a
    # second train() in the same process -- a sweep driven from Python, or two
    # tests in a row -- would otherwise score its deltas against the first run's
    # baseline, inflating every *_delta metric while the losses look fine.
    reset_metric_caches()

    wandb.init(**cfg.wandb)
    wandb.config.update(OmegaConf.to_container(cfg, resolve=True))

    cfg = modify_config(cfg)

    data_args = OmegaConf.to_container(cfg.datamodule, resolve=True)
    datasource = data_args.get("datasource", "generic")

    datamodule = PertDataModule(**data_args)
    datamodule.prepare_data()

    # Graph(s) the perturbation model reads.
    graph = GSPGraph(
        pert2id=datamodule.pert2id,
        **cfg.graph,
    )

    if datasource == "generic":
        graph_genes = graph.configured_gene_universe()
        if graph_genes is None:
            warnings.warn(
                "Graph gene-symbol coverage not checked: none of the configured "
                "graphs exposes a gene-symbol edge list. Expected for 'dense', "
                "which connects every perturbation and needs no symbols, and "
                "nothing needs doing. For a custom or prebuilt graph it means "
                "the symbols could not be read, so check by hand that its nodes "
                "use the same symbols as obs['gene_name'] -- a mismatch trains "
                "on an effectively empty graph without erroring."
            )
        else:
            coverage = check_pert_graph_coverage(datamodule.pert2id.keys(), graph_genes)
            print(f"graph gene-symbol coverage: {coverage:.1%}")

    GSP_model = PertPredictor(
        input_dim=datamodule.input_dim,
        output_dim=datamodule.output_dim,
        graph=graph,
        model_args=OmegaConf.to_container(cfg.model, resolve=True),
        lr=cfg.training.lr,
        min_lr=cfg.training.get("min_lr", 0.0),
        lr_scheduler_args=cfg.training.get("lr_scheduler", {}),
        run_val_on_train_data=cfg.training.get("run_val_on_train_data", False),
        adata_output_dim=datamodule.adata_output_dim,
        weight_decay=cfg.training.weight_decay,
        device=device,
        match_cntr_for_eval=cfg.training.get("match_cntr_for_eval", True),
        save_results=(
            OmegaConf.to_container(cfg.training.save_results, resolve=True)
            if "save_results" in cfg.training
            else {}
        ),
    ).to(device)

    if cfg.mode == "resume" and cfg.checkpoint_path:
        GSP_model = load_checkpoint(cfg, datamodule, graph, device)

    logger = WandbLogger()

    callbacks = [
        EarlyStopping(monitor="val_pearson_delta", patience=100, mode="max"),
    ]

    if "checkpoint" in cfg.training:
        checkpoint_cfg = OmegaConf.to_container(cfg.training.checkpoint, resolve=True)
        # Use dirpath from config if provided, otherwise use default
        if "dirpath" not in checkpoint_cfg:
            checkpoint_cfg["dirpath"] = os.path.join(
                get_checkpoint_dir(cfg, datamodule), str(cfg.training.seed)
            )
        callbacks.append(
            ModelCheckpoint(
                filename="best-{epoch}-{val_pearson_delta:.2f}",
                monitor="val_pearson_delta",
                mode="max",
                **checkpoint_cfg,
            )
        )

    trainer_kw = dict(
        accelerator="gpu" if gpu_available else "cpu",
        logger=logger,
        max_epochs=cfg.training.epochs,
        check_val_every_n_epoch=cfg.training.check_val_every_n_epoch,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        accumulate_grad_batches=cfg.training.get("accumulate_grad_batches", 1),
        deterministic=cfg.training.get("fully_deterministic", False),
    )
    if cfg.training.get("precision") is not None:
        trainer_kw["precision"] = cfg.training.precision
    trainer = Trainer(**trainer_kw)

    if cfg.mode in ("train", "resume"):
        # "resume" continues an interrupted run from its checkpoint: same data,
        # same model, optimizer and epoch counter restored. Training a released
        # checkpoint on new data is a different thing -- see
        # docs/PRETRAINED_ON_NEW_DATA.md.
        if cfg.mode == "resume" and cfg.checkpoint_path:
            trainer.fit(GSP_model, datamodule, ckpt_path=cfg.checkpoint_path)
        else:
            trainer.fit(GSP_model, datamodule)

        # Save training/validation metrics before test() overwrites them
        train_val_metrics = dict(trainer.callback_metrics)

    elif cfg.mode == "baseline":
        datamodule.setup("fit")
        GSP_model.model.prepare_baseline(
            **GSP_model.model.parse_inputs(datamodule, graph)
        )
        train_val_metrics = {}

    elif cfg.mode == "test":
        GSP_model = load_checkpoint(cfg, datamodule, graph, device)
        train_val_metrics = {}

    elif cfg.mode == "predict":
        GSP_model = load_checkpoint(cfg, datamodule, graph, device)
        datamodule.setup("test")
        save_dir = cfg.get("save_dir") or os.path.join(
            cs.CACHE_DIR, "predictions", datamodule.get_dataset_identifier()
        )
        GSP_model.configure_prediction_export(save_dir, "test", datamodule.adata)
        trainer.predict(GSP_model, dataloaders=datamodule.test_dataloader())
        train_val_metrics = {}

    else:
        raise ValueError(f"Invalid mode: {cfg.mode}")

    # Testing (skip if in predict mode as predict already ran)
    if cfg.mode != "predict":
        trainer.test(GSP_model, datamodule)

    wandb.run.finish()

    # Return metrics for test harness (merge train/val and test metrics)
    # Convert tensors to Python floats for JSON serialization
    all_metrics = {**train_val_metrics, **dict(trainer.callback_metrics)}
    return {k: float(v) if hasattr(v, "item") else v for k, v in all_metrics.items()}


if __name__ == "__main__":
    main()
