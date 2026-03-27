"""
GNN Molecular Toxicity Prediction Pipeline
============================================
Converts SMILES strings into PyTorch Geometric graph data
for training a Graph Isomorphism Network (GIN) model.

Dependencies:
    pip install torch torch-geometric rdkit-pypi numpy
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdchem
from torch import Tensor
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader

# ─────────────────────────────────────────────
# Logging Configuration
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 1: LOAD DATA =====
# ═══════════════════════════════════════════════════════════════════════════════

def load_data(
    smiles_path: str = "X_smiles.npy",
    labels_path: str = "y.npy",
    mask_path: str = "mask.npy",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load preprocessed SMILES strings, labels, and boolean mask from disk.

    Args:
        smiles_path: Path to .npy file containing SMILES strings.
        labels_path: Path to .npy file containing labels (N x 12).
        mask_path:   Path to .npy file containing boolean mask (N x 12).

    Returns:
        Tuple of (X_smiles, y, mask) as numpy arrays.

    Raises:
        FileNotFoundError: If any of the required files are missing.
        ValueError: If array shapes are inconsistent.
    """
    for path in [smiles_path, labels_path, mask_path]:
        if not Path(path).exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    logger.info("Loading data files...")
    X_smiles: np.ndarray = np.load(smiles_path, allow_pickle=True)
    y: np.ndarray        = np.load(labels_path, allow_pickle=True)
    mask: np.ndarray     = np.load(mask_path, allow_pickle=True)

    # ── Print shapes ──────────────────────────────────────────────────────────
    logger.info(f"X_smiles shape : {X_smiles.shape}")
    logger.info(f"y shape        : {y.shape}")
    logger.info(f"mask shape     : {mask.shape}")

    # ── Validate consistency ──────────────────────────────────────────────────
    if X_smiles.ndim != 1:
        raise ValueError(f"X_smiles must be 1-D, got shape {X_smiles.shape}")
    if y.ndim != 2:
        raise ValueError(f"y must be 2-D (N x tasks), got shape {y.shape}")
    if mask.shape != y.shape:
        raise ValueError(
            f"Shape mismatch: y={y.shape} vs mask={mask.shape}"
        )
    if X_smiles.shape[0] != y.shape[0]:
        raise ValueError(
            f"Sample count mismatch: X_smiles has {X_smiles.shape[0]} "
            f"samples but y has {y.shape[0]}"
        )

    logger.info(
        f"Data validation passed — {X_smiles.shape[0]} molecules, "
        f"{y.shape[1]} tasks."
    )
    return X_smiles, y, mask


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 2: NODE FEATURE ENGINEERING =====
# ═══════════════════════════════════════════════════════════════════════════════

# ── Feature Vocabularies ──────────────────────────────────────────────────────
HYBRIDIZATION_VOCAB: list[rdchem.HybridizationType] = [
    rdchem.HybridizationType.SP,
    rdchem.HybridizationType.SP2,
    rdchem.HybridizationType.SP3,
    rdchem.HybridizationType.SP3D,
    rdchem.HybridizationType.SP3D2,
    rdchem.HybridizationType.OTHER,
]

NUM_HYBRIDIZATION_TYPES: int = len(HYBRIDIZATION_VOCAB)  # 6


def one_hot_encode(value: object, vocab: list) -> list[int]:
    """
    One-hot encode a value against a fixed vocabulary.

    Unknown values are mapped to the last 'OTHER/unknown' position.

    Args:
        value: The value to encode.
        vocab: Ordered list of known values.

    Returns:
        A list of ints of length len(vocab), with exactly one 1.
    """
    encoding: list[int] = [0] * len(vocab)
    idx: int = vocab.index(value) if value in vocab else len(vocab) - 1
    encoding[idx] = 1
    return encoding


def get_atom_features(atom: rdchem.Atom) -> list[float]:
    """
    Extract a rich feature vector for a single RDKit atom.

    Feature layout (total 12 features):
        [0]      Atomic number              (int, normalised / 118)
        [1]      Degree                     (int)
        [2]      Formal charge              (int)
        [3–8]    Hybridization one-hot      (6 dims)
        [9]      Aromaticity                (bool → float)
        [10]     Total num. hydrogens       (int)
        [11]     Total valence              (int)

    Args:
        atom: RDKit Atom object.

    Returns:
        Feature vector as a list of floats.
    """
    hybridization_oh: list[int] = one_hot_encode(
        atom.GetHybridization(), HYBRIDIZATION_VOCAB
    )

    features: list[float] = [
        # ── Mandatory ──────────────────────────────────────────────────────
        float(atom.GetAtomicNum()),                # atomic number
        float(atom.GetDegree()),                   # degree (bonds in graph)
        float(atom.GetFormalCharge()),             # formal charge
        *hybridization_oh,                         # hybridisation one-hot (6)
        float(atom.GetIsAromatic()),               # aromaticity
        # ── Optional ───────────────────────────────────────────────────────
        float(atom.GetTotalNumHs()),               # implicit + explicit H's
        float(atom.GetTotalValence()),             # total valence
    ]
    return features


NODE_FEATURE_DIM: int = 12  # atomic_num + degree + charge + 6*hyb + arom + H + valence


def get_node_feature_matrix(mol: rdchem.Mol) -> Tensor:
    """
    Build the node (atom) feature matrix for an RDKit molecule.

    Args:
        mol: A valid RDKit Mol object.

    Returns:
        Float tensor of shape (num_atoms, NODE_FEATURE_DIM).
    """
    atom_features: list[list[float]] = [
        get_atom_features(atom) for atom in mol.GetAtoms()
    ]
    x: Tensor = torch.tensor(atom_features, dtype=torch.float)

    assert x.shape[1] == NODE_FEATURE_DIM, (
        f"Expected {NODE_FEATURE_DIM} node features, got {x.shape[1]}"
    )
    return x


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 3: EDGE FEATURE ENGINEERING =====
# ═══════════════════════════════════════════════════════════════════════════════

BOND_TYPE_VOCAB: list[rdchem.BondType] = [
    rdchem.BondType.SINGLE,
    rdchem.BondType.DOUBLE,
    rdchem.BondType.TRIPLE,
    rdchem.BondType.AROMATIC,
]

NUM_BOND_TYPES: int = len(BOND_TYPE_VOCAB)  # 4
EDGE_FEATURE_DIM: int = NUM_BOND_TYPES       # 4 (bond-type one-hot only)


def get_bond_features(bond: rdchem.Bond) -> list[int]:
    """
    Extract edge features for a single RDKit bond.

    Feature layout (total 4 features):
        [0–3]  Bond type one-hot  (SINGLE | DOUBLE | TRIPLE | AROMATIC)

    Unknown bond types map to SINGLE (index 0) as a safe fallback.

    Args:
        bond: RDKit Bond object.

    Returns:
        Feature vector as a list of ints.
    """
    return one_hot_encode(bond.GetBondType(), BOND_TYPE_VOCAB)


def get_edge_index_and_attr(mol: rdchem.Mol) -> tuple[Tensor, Tensor]:
    """
    Build bidirectional edge index and edge attribute tensors.

    Each bond (u, v) is represented as two directed edges:
        u → v  and  v → u  (both with identical features).

    Args:
        mol: A valid RDKit Mol object.

    Returns:
        edge_index : Long tensor of shape  (2, 2 * num_bonds).
        edge_attr  : Float tensor of shape (2 * num_bonds, EDGE_FEATURE_DIM).
    """
    src_nodes:  list[int]        = []
    dst_nodes:  list[int]        = []
    edge_feats: list[list[int]]  = []

    for bond in mol.GetBonds():
        u: int = bond.GetBeginAtomIdx()
        v: int = bond.GetEndAtomIdx()
        feats: list[int] = get_bond_features(bond)

        # ── Bidirectional ─────────────────────────────────────────────────
        src_nodes.extend([u, v])
        dst_nodes.extend([v, u])
        edge_feats.extend([feats, feats])   # same features for both directions

    edge_index: Tensor = torch.tensor(
        [src_nodes, dst_nodes], dtype=torch.long
    )
    edge_attr: Tensor = torch.tensor(edge_feats, dtype=torch.float)

    # Guard: molecule with no bonds (e.g. single atom)
    if edge_attr.numel() == 0:
        edge_attr = edge_attr.view(0, EDGE_FEATURE_DIM)

    return edge_index, edge_attr


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 4: SMILES → GRAPH FUNCTION =====
# ═══════════════════════════════════════════════════════════════════════════════

def smiles_to_graph(smiles: str) -> Optional[Data]:
    """
    Convert a SMILES string into a PyTorch Geometric Data object.

    Pipeline:
        1. Parse SMILES → RDKit Mol (with hydrogen sanitisation).
        2. Extract node feature matrix  via get_node_feature_matrix().
        3. Extract edge_index + edge_attr via get_edge_index_and_attr().
        4. Assemble and return a torch_geometric.data.Data object.

    Args:
        smiles: A canonical or isomeric SMILES string.

    Returns:
        A Data object with attributes:
            - x          (Tensor): Node features  (num_atoms, NODE_FEATURE_DIM)
            - edge_index (Tensor): COO edge index  (2, num_directed_edges)
            - edge_attr  (Tensor): Edge features   (num_directed_edges, EDGE_FEATURE_DIM)
        Returns None if the SMILES is invalid or the molecule cannot be parsed.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        logger.debug("Received empty or non-string SMILES — skipping.")
        return None

    mol: Optional[rdchem.Mol] = Chem.MolFromSmiles(smiles)
    if mol is None:
        logger.debug(f"RDKit failed to parse SMILES: '{smiles}' — skipping.")
        return None

    try:
        x: Tensor                           = get_node_feature_matrix(mol)
        edge_index: Tensor
        edge_attr: Tensor
        edge_index, edge_attr               = get_edge_index_and_attr(mol)

        graph: Data = Data(
            x          = x,
            edge_index = edge_index,
            edge_attr  = edge_attr,
        )

        # ── Sanity assertions ─────────────────────────────────────────────
        assert graph.x.shape[1]         == NODE_FEATURE_DIM,  "Node feature dim mismatch"
        assert graph.edge_attr.shape[1] == EDGE_FEATURE_DIM,  "Edge feature dim mismatch"
        assert graph.edge_index.shape[0] == 2,                "edge_index must have shape (2, E)"

    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Feature extraction failed for '{smiles}': {exc}")
        return None

    return graph


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 5: BUILD DATASET =====
# ═══════════════════════════════════════════════════════════════════════════════

def build_graph_list(
    X_smiles: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
) -> list[Data]:
    """
    Convert all SMILES strings to graph objects and attach labels + mask.

    Invalid molecules are skipped and a warning is emitted. The resulting
    list only contains successfully parsed molecules.

    Args:
        X_smiles : 1-D array of SMILES strings, shape (N,).
        y        : Float label array,            shape (N, num_tasks).
        mask     : Boolean mask array,           shape (N, num_tasks).

    Returns:
        List of torch_geometric.data.Data objects, each containing:
            - x          : Node feature matrix.
            - edge_index : COO edge connectivity.
            - edge_attr  : Edge feature matrix.
            - y          : Float tensor of shape (1, num_tasks).
            - mask       : Bool  tensor of shape (1, num_tasks).
    """
    graph_list: list[Data] = []
    skipped: int = 0

    logger.info(f"Converting {len(X_smiles)} SMILES to graphs...")

    for i, smiles in enumerate(X_smiles):
        graph: Optional[Data] = smiles_to_graph(str(smiles))

        if graph is None:
            skipped += 1
            continue

        # ── Attach label and mask ─────────────────────────────────────────
        graph.y    = torch.tensor(y[i],    dtype=torch.float).unsqueeze(0)   # (1, T)
        graph.mask = torch.tensor(mask[i], dtype=torch.bool).unsqueeze(0)    # (1, T)

        graph_list.append(graph)

    logger.info(
        f"Built {len(graph_list)} valid graphs. "
        f"Skipped {skipped} invalid molecule(s)."
    )
    return graph_list


# ═══════════════════════════════════════════════════════════════════════════════
# ===== BATCH 6: CREATE PYTORCH GEOMETRIC DATASET + DATALOADER =====
# ═══════════════════════════════════════════════════════════════════════════════

class MolecularToxicityDataset(Dataset):
    """
    In-memory PyTorch Geometric Dataset wrapping a list of molecular graphs.

    Args:
        graph_list: Pre-built list of torch_geometric.data.Data objects.
    """

    def __init__(self, graph_list: list[Data]) -> None:
        super().__init__()
        self._graph_list: list[Data] = graph_list

    def len(self) -> int:
        """Return the number of graphs in the dataset."""
        return len(self._graph_list)

    def get(self, idx: int) -> Data:
        """Fetch the graph at position idx."""
        return self._graph_list[idx]


def create_dataloader(
    graph_list: list[Data],
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """
    Wrap a graph list in a PyTorch Geometric DataLoader.

    Args:
        graph_list  : List of Data objects.
        batch_size  : Mini-batch size.
        shuffle     : Whether to shuffle each epoch.
        num_workers : Subprocesses for data loading.

    Returns:
        A DataLoader ready for GNN training.
    """
    dataset: MolecularToxicityDataset = MolecularToxicityDataset(graph_list)
    loader: DataLoader = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        num_workers = num_workers,
    )
    return loader


def print_dataset_summary(graph_list: list[Data]) -> None:
    """
    Log a summary of the dataset and inspect the first graph.

    Args:
        graph_list: Assembled list of graph Data objects.
    """
    logger.info("─" * 60)
    logger.info(f"  Total graphs          : {len(graph_list)}")
    logger.info(f"  Node feature dim (in) : {NODE_FEATURE_DIM}")
    logger.info(f"  Edge feature dim      : {EDGE_FEATURE_DIM}")

    if graph_list:
        g: Data = graph_list[0]
        logger.info("─" * 60)
        logger.info("  Example graph (index 0):")
        logger.info(f"    x.shape          : {g.x.shape}")
        logger.info(f"    edge_index.shape : {g.edge_index.shape}")
        logger.info(f"    edge_attr.shape  : {g.edge_attr.shape}")
        logger.info(f"    y.shape          : {g.y.shape}")
        logger.info(f"    mask.shape       : {g.mask.shape}")
        logger.info(f"    num_nodes        : {g.num_nodes}")
        logger.info(f"    num_edges        : {g.num_edges}")
        logger.info(f"    y values         : {g.y}")
        logger.info(f"    mask values      : {g.mask}")
    logger.info("─" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# ===== ENTRY POINT =====
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    End-to-end pipeline orchestrator.

    Executes all six batches in sequence:
        1. Load raw numpy data.
        2–3. (Invoked inside smiles_to_graph)
        4. Convert SMILES → graphs.
        5. Attach labels and masks.
        6. Build Dataset and DataLoader, print summary.
    """
    # ── Batch 1: Load ────────────────────────────────────────────────────────
    X_smiles, y, mask = load_data(
        smiles_path = "X_smiles.npy",
        labels_path = "y.npy",
        mask_path   = "mask.npy",
    )

    # ── Batches 2–5: Feature extraction + graph construction ─────────────────
    graph_list: list[Data] = build_graph_list(X_smiles, y, mask)

    # ── Batch 6: Dataset + DataLoader ────────────────────────────────────────
    print_dataset_summary(graph_list)

    loader: DataLoader = create_dataloader(
        graph_list,
        batch_size  = 32,
        shuffle     = True,
        num_workers = 0,
    )
    logger.info(f"DataLoader ready — {len(loader)} mini-batches.")

    # ── Quick batch inspection ────────────────────────────────────────────────
    for batch in loader:
        logger.info(f"First batch: {batch}")
        logger.info(f"  batch.x.shape          : {batch.x.shape}")
        logger.info(f"  batch.edge_index.shape : {batch.edge_index.shape}")
        logger.info(f"  batch.y.shape          : {batch.y.shape}")
        logger.info(f"  batch.mask.shape       : {batch.mask.shape}")
        break  # inspect first batch only


if __name__ == "__main__":
    main()