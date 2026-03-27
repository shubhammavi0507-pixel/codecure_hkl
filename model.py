"""
GNN Training Pipeline — Graph Isomorphism Network (GIN)
========================================================
Covers:
    • GIN model architecture   (torch_geometric)
    • Train / Val / Test split
    • Training loop            (masked BCE loss)
    • Evaluation               (ROC-AUC, Average Precision per task)

Depends on:
    gnn_toxicity_pipeline.py   (data loading + graph construction)

Dependencies:
    pip install torch torch-geometric rdkit-pypi numpy scikit-learn
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool

# Local pipeline (Batch 1-6 from gnn_toxicity_pipeline.py)
from smile_conver import (
    NODE_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    MolecularToxicityDataset,
    build_graph_list,
    load_data,
)

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 7: GIN MODEL ARCHITECTURE =====
# ═══════════════════════════════════════════════════════════════════════════════

def build_mlp(
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    dropout: float = 0.0,
) -> nn.Sequential:
    """
    Build a two-layer MLP used as the GINEConv message function.

    Architecture:  Linear → BN → ReLU → Dropout → Linear → BN → ReLU

    Args:
        in_dim     : Input feature dimension.
        hidden_dim : Hidden layer width.
        out_dim    : Output feature dimension.
        dropout    : Dropout probability between the two layers.

    Returns:
        An nn.Sequential MLP module.
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_dim, out_dim),
        nn.BatchNorm1d(out_dim),
        nn.ReLU(),
    )


class GINToxicityModel(nn.Module):
    """
    Multi-task toxicity classifier built on top of GINEConv layers.

    Architecture:
        1. Input projection  : node & edge features → hidden_dim
        2. GINEConv layers   : num_layers message-passing rounds
        3. Global mean pool  : graph-level representation
        4. Classification MLP: hidden_dim → num_tasks (sigmoid outputs)

    Args:
        node_in_dim  : Input node feature dimension  (NODE_FEATURE_DIM).
        edge_in_dim  : Input edge feature dimension  (EDGE_FEATURE_DIM).
        hidden_dim   : Width of all hidden layers.
        num_layers   : Number of GINEConv message-passing layers.
        num_tasks    : Number of binary classification targets.
        dropout      : Dropout rate applied in MLP blocks.
    """

    def __init__(
        self,
        node_in_dim: int,
        edge_in_dim: int,
        hidden_dim: int   = 256,
        num_layers: int   = 5,
        num_tasks: int    = 12,
        dropout: float    = 0.3,
    ) -> None:
        super().__init__()

        self.num_layers: int = num_layers
        self.dropout: float  = dropout

        # ── 1. Input projections ──────────────────────────────────────────
        self.node_encoder: nn.Linear = nn.Linear(node_in_dim, hidden_dim)
        self.edge_encoder: nn.Linear = nn.Linear(edge_in_dim, hidden_dim)

        # ── 2. GINEConv stack ─────────────────────────────────────────────
        self.convs: nn.ModuleList = nn.ModuleList()
        self.batch_norms: nn.ModuleList = nn.ModuleList()

        for _ in range(num_layers):
            mlp = build_mlp(hidden_dim, hidden_dim * 2, hidden_dim, dropout)
            self.convs.append(
                GINEConv(nn=mlp, train_eps=True, edge_dim=hidden_dim)
            )
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

        # ── 3. Classifier head ────────────────────────────────────────────
        self.classifier: nn.Sequential = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim // 2, num_tasks),
        )

    def forward(self, data: Data) -> Tensor:
        """
        Forward pass through the GIN model.

        Args:
            data: A PyG Data (or Batch) object with x, edge_index, edge_attr,
                  and batch attributes.

        Returns:
            Logit tensor of shape (num_graphs, num_tasks).
            Apply sigmoid externally for probabilities.
        """
        x: Tensor          = data.x
        edge_index: Tensor = data.edge_index
        edge_attr: Tensor  = data.edge_attr
        batch: Tensor      = data.batch

        # ── Project inputs to hidden_dim ──────────────────────────────────
        x         = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)

        # ── Message passing ───────────────────────────────────────────────
        for conv, bn in zip(self.convs, self.batch_norms):
            x_res: Tensor = x                                    # residual
            x             = conv(x, edge_index, edge_attr)
            x             = bn(x)
            x             = F.relu(x)
            x             = F.dropout(x, p=self.dropout, training=self.training)
            x             = x + x_res                            # skip connection

        # ── Global pooling ────────────────────────────────────────────────
        graph_embed: Tensor = global_mean_pool(x, batch)         # (B, hidden_dim)

        # ── Task prediction ───────────────────────────────────────────────
        logits: Tensor = self.classifier(graph_embed)            # (B, num_tasks)
        return logits


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 8: TRAIN / VAL / TEST SPLIT =====
# ═══════════════════════════════════════════════════════════════════════════════

def split_dataset(
    graph_list: list[Data],
    val_frac: float  = 0.10,
    test_frac: float = 0.10,
    seed: int        = 42,
) -> tuple[list[Data], list[Data], list[Data]]:
    """
    Randomly split a flat list of graphs into train / val / test subsets.

    Args:
        graph_list : Full list of Data objects.
        val_frac   : Fraction reserved for validation (default 0.10).
        test_frac  : Fraction reserved for testing    (default 0.10).
        seed       : Random seed for reproducibility.

    Returns:
        Tuple of (train_graphs, val_graphs, test_graphs).

    Raises:
        ValueError: If fractions are invalid or no training data remains.
    """
    if val_frac + test_frac >= 1.0:
        raise ValueError(
            f"val_frac + test_frac must be < 1.0, got {val_frac + test_frac}"
        )

    rng: np.random.Generator = np.random.default_rng(seed)
    indices: np.ndarray      = rng.permutation(len(graph_list))

    n: int      = len(graph_list)
    n_test: int = int(n * test_frac)
    n_val: int  = int(n * val_frac)
    n_train: int = n - n_val - n_test

    if n_train <= 0:
        raise ValueError(
            f"Not enough data for training after split. n={n}, "
            f"val={n_val}, test={n_test}"
        )

    train_idx: np.ndarray = indices[:n_train]
    val_idx: np.ndarray   = indices[n_train : n_train + n_val]
    test_idx: np.ndarray  = indices[n_train + n_val :]

    train_graphs: list[Data] = [graph_list[i] for i in train_idx]
    val_graphs: list[Data]   = [graph_list[i] for i in val_idx]
    test_graphs: list[Data]  = [graph_list[i] for i in test_idx]

    logger.info(
        f"Split → train: {len(train_graphs)} | "
        f"val: {len(val_graphs)} | test: {len(test_graphs)}"
    )
    return train_graphs, val_graphs, test_graphs


def make_loaders(
    train_graphs: list[Data],
    val_graphs: list[Data],
    test_graphs: list[Data],
    batch_size: int  = 32,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Wrap split graph lists in PyG DataLoaders.

    Args:
        train_graphs : Training graph list.
        val_graphs   : Validation graph list.
        test_graphs  : Test graph list.
        batch_size   : Mini-batch size.
        num_workers  : DataLoader worker processes.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    train_loader = DataLoader(
        MolecularToxicityDataset(train_graphs),
        batch_size=batch_size, shuffle=True,  num_workers=num_workers,
    )
    val_loader = DataLoader(
        MolecularToxicityDataset(val_graphs),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    test_loader = DataLoader(
        MolecularToxicityDataset(test_graphs),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    logger.info(
        f"DataLoaders → train: {len(train_loader)} batches | "
        f"val: {len(val_loader)} batches | test: {len(test_loader)} batches"
    )
    return train_loader, val_loader, test_loader


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 9: TRAINING LOOP (MASKED BCE LOSS) =====
# ═══════════════════════════════════════════════════════════════════════════════

def masked_bce_loss(
    logits: Tensor,
    targets: Tensor,
    mask: Tensor,
) -> Tensor:
    """
    Binary cross-entropy loss computed only over valid (unmasked) entries.

    The mask filters out missing labels common in multi-task toxicity datasets
    (e.g. Tox21). Loss is averaged over all valid label positions in the batch.

    Args:
        logits  : Raw model outputs,  shape (B, T).
        targets : Binary labels,      shape (B, T), dtype float.
        mask    : Valid label flags,  shape (B, T), dtype bool.

    Returns:
        Scalar loss tensor (mean BCE over valid positions).

    Raises:
        RuntimeError: If no valid labels exist in the batch.
    """
    if mask.sum() == 0:
        raise RuntimeError("All labels are masked in this batch — cannot compute loss.")

    # element-wise BCE without reduction, then mask out invalid positions
    loss_matrix: Tensor = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )                                               # (B, T)
    valid_loss: Tensor  = loss_matrix[mask]         # 1-D, only valid entries
    return valid_loss.mean()


def train_one_epoch(
    model: GINToxicityModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Run one full training epoch.

    Args:
        model     : GINToxicityModel instance.
        loader    : Training DataLoader.
        optimizer : PyTorch optimiser.
        device    : Target compute device.

    Returns:
        Mean training loss over all batches in the epoch.
    """
    model.train()
    total_loss: float = 0.0
    num_batches: int  = 0

    for batch in loader:
        batch = batch.to(device)

        targets: Tensor = batch.y.squeeze(1)      # (B, T)
        mask: Tensor    = batch.mask.squeeze(1)   # (B, T)

        optimizer.zero_grad()
        logits: Tensor = model(batch)             # (B, T)
        loss: Tensor   = masked_bce_loss(logits, targets, mask)
        loss.backward()

        # ── Gradient clipping for stability ──────────────────────────────
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss  += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_loss(
    model: GINToxicityModel,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """
    Compute mean masked BCE loss on a validation or test loader.

    Args:
        model  : GINToxicityModel instance (eval mode).
        loader : DataLoader for the target split.
        device : Compute device.

    Returns:
        Mean loss over all batches.
    """
    model.eval()
    total_loss: float = 0.0
    num_batches: int  = 0

    for batch in loader:
        batch   = batch.to(device)
        targets = batch.y.squeeze(1)
        mask    = batch.mask.squeeze(1)
        logits  = model(batch)
        loss    = masked_bce_loss(logits, targets, mask)
        total_loss  += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def train(
    model: GINToxicityModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int    = 100,
    lr: float          = 1e-3,
    weight_decay: float = 1e-5,
    patience: int      = 15,
    checkpoint_path: str = "best_model.pt",
) -> dict[str, list[float]]:
    """
    Full training loop with early stopping on validation loss.

    Args:
        model           : GINToxicityModel to train.
        train_loader    : DataLoader for training split.
        val_loader      : DataLoader for validation split.
        device          : Target compute device.
        num_epochs      : Maximum number of epochs.
        lr              : Adam learning rate.
        weight_decay    : L2 regularisation coefficient.
        patience        : Early stopping patience (epochs).
        checkpoint_path : File path to save the best model weights.

    Returns:
        History dict with keys 'train_loss' and 'val_loss' (lists of floats).
    """
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=7, min_lr=1e-6
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss: float = float("inf")
    patience_counter: int = 0

    logger.info(f"Training on {device} for up to {num_epochs} epochs...")

    for epoch in range(1, num_epochs + 1):
        train_loss: float = train_one_epoch(model, train_loader, optimizer, device)
        val_loss: float   = evaluate_loss(model, val_loader, device)

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        logger.info(
            f"Epoch {epoch:03d}/{num_epochs} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f} | "
            f"lr: {optimizer.param_groups[0]['lr']:.2e}"
        )

        # ── Checkpoint & early stopping ───────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f"  ✓ New best val_loss={best_val_loss:.4f} — saved to {checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(
                    f"Early stopping at epoch {epoch} "
                    f"(no improvement for {patience} epochs)."
                )
                break

    # ── Restore best weights ──────────────────────────────────────────────
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    logger.info(f"Restored best model from {checkpoint_path}")
    return history


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 10: EVALUATION — ROC-AUC + AVERAGE PRECISION =====
# ═══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_predictions(
    model: GINToxicityModel,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Collect model probabilities, ground-truth labels, and masks from a loader.

    Args:
        model  : Trained GINToxicityModel (eval mode enforced internally).
        loader : DataLoader for the target split.
        device : Compute device.

    Returns:
        Tuple of (probs, targets, masks) — each np.ndarray of shape (N, T).
    """
    model.eval()
    all_probs:   list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_masks:   list[np.ndarray] = []

    for batch in loader:
        batch   = batch.to(device)
        logits  = model(batch)                                  # (B, T)
        probs   = torch.sigmoid(logits).cpu().numpy()
        targets = batch.y.squeeze(1).cpu().numpy()
        masks   = batch.mask.squeeze(1).cpu().numpy()

        all_probs.append(probs)
        all_targets.append(targets)
        all_masks.append(masks)

    return (
        np.vstack(all_probs),    # (N, T)
        np.vstack(all_targets),  # (N, T)
        np.vstack(all_masks),    # (N, T)
    )


def compute_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    task_names: Optional[list[str]] = None,
) -> dict[str, dict[str, float]]:
    """
    Compute per-task ROC-AUC and Average Precision, then report macro averages.

    Only samples where mask[i, t] == True are used for task t, matching the
    training objective.

    Args:
        probs      : Predicted probabilities,  shape (N, T).
        targets    : Binary ground-truth,      shape (N, T).
        masks      : Valid label indicators,   shape (N, T), dtype bool.
        task_names : Optional list of T task name strings.

    Returns:
        Dict mapping task name → {"roc_auc": float, "avg_precision": float}.
        Also includes a "macro_avg" entry with mean values across tasks.
    """
    num_tasks: int = probs.shape[1]
    if task_names is None:
        task_names = [f"task_{t}" for t in range(num_tasks)]

    metrics: dict[str, dict[str, float]] = {}
    roc_aucs:    list[float] = []
    avg_precs:   list[float] = []

    for t, name in enumerate(task_names):
        valid: np.ndarray = masks[:, t].astype(bool)
        y_true: np.ndarray = targets[valid, t]
        y_score: np.ndarray = probs[valid, t]

        # ── Skip tasks with only one class present ────────────────────────
        if len(np.unique(y_true)) < 2:
            logger.warning(
                f"Task '{name}': only one class present in eval set — skipping."
            )
            continue

        roc  = roc_auc_score(y_true, y_score)
        ap   = average_precision_score(y_true, y_score)

        metrics[name] = {"roc_auc": roc, "avg_precision": ap}
        roc_aucs.append(roc)
        avg_precs.append(ap)

        logger.info(
            f"  {name:<20s}  ROC-AUC: {roc:.4f}  |  AvgPrecision: {ap:.4f}"
        )

    if roc_aucs:
        macro_roc: float  = float(np.mean(roc_aucs))
        macro_ap: float   = float(np.mean(avg_precs))
        metrics["macro_avg"] = {
            "roc_auc": macro_roc,
            "avg_precision": macro_ap,
        }
        logger.info("─" * 55)
        logger.info(
            f"  {'MACRO AVG':<20s}  ROC-AUC: {macro_roc:.4f}  |  AvgPrecision: {macro_ap:.4f}"
        )

    return metrics


def evaluate(
    model: GINToxicityModel,
    loader: DataLoader,
    device: torch.device,
    split_name: str            = "test",
    task_names: Optional[list[str]] = None,
) -> dict[str, dict[str, float]]:
    """
    Full evaluation wrapper: collect predictions → compute metrics → log.

    Args:
        model      : Trained GINToxicityModel.
        loader     : DataLoader for the target split.
        device     : Compute device.
        split_name : Label used in log output (e.g. 'val', 'test').
        task_names : Optional list of T task name strings.

    Returns:
        Metrics dict (same format as compute_metrics).
    """
    logger.info(f"─" * 55)
    logger.info(f"  Evaluation on [{split_name}] split")
    logger.info(f"─" * 55)
    probs, targets, masks = collect_predictions(model, loader, device)
    return compute_metrics(probs, targets, masks, task_names)


# ═══════════════════════════════════════════════════════════════════════════════
# ===== ENTRY POINT =====
# ═══════════════════════════════════════════════════════════════════════════════

# Tox21 task names (12 assays matching y.npy column order)
TOX21_TASK_NAMES: list[str] = [
    "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
    "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
    "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53",
]


def main() -> None:
    """
    End-to-end orchestrator: load → graph build → split → train → evaluate.
    """
    device: torch.device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    logger.info(f"Using device: {device}")

    # ── Load & build graphs ───────────────────────────────────────────────
    X_smiles, y, mask = load_data()
    graph_list: list[Data] = build_graph_list(X_smiles, y, mask)

    # ── Split ─────────────────────────────────────────────────────────────
    train_graphs, val_graphs, test_graphs = split_dataset(
        graph_list, val_frac=0.10, test_frac=0.10, seed=42
    )
    train_loader, val_loader, test_loader = make_loaders(
        train_graphs, val_graphs, test_graphs, batch_size=32
    )

    # ── Build model ───────────────────────────────────────────────────────
    num_tasks: int = y.shape[1]
    model = GINToxicityModel(
        node_in_dim = NODE_FEATURE_DIM,
        edge_in_dim = EDGE_FEATURE_DIM,
        hidden_dim  = 256,
        num_layers  = 5,
        num_tasks   = num_tasks,
        dropout     = 0.3,
    ).to(device)

    logger.info(
        f"Model parameters: "
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}"
    )

    # ── Train ─────────────────────────────────────────────────────────────
    history = train(
        model          = model,
        train_loader   = train_loader,
        val_loader     = val_loader,
        device         = device,
        num_epochs     = 100,
        lr             = 1e-3,
        weight_decay   = 1e-5,
        patience       = 15,
        checkpoint_path= "best_gin_tox21.pt",
    )

    # ── Evaluate ──────────────────────────────────────────────────────────
    val_metrics  = evaluate(model, val_loader,  device, "val",  TOX21_TASK_NAMES)
    test_metrics = evaluate(model, test_loader, device, "test", TOX21_TASK_NAMES)

    logger.info("Pipeline complete.")
    return history, val_metrics, test_metrics


if __name__ == "__main__":
    main()