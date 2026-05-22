from dataclasses import dataclass, field
from typing import List


SHIFT_LEVELS = {
    "light": 0.50,
    "medium": 0.30,
    "heavy": 0.15,
}


SEMANTIC_TASKS = {
    "mnist": {
        "name": "odd_vs_even",
        "positive_classes": [1, 3, 5, 7, 9],
        "negative_classes": [0, 2, 4, 6, 8],
        "prior": 0.5,
        "unlabeled_pos_ratio": 0.5,
    },
    "fmnist": {
        "name": "non_upper_vs_upper",
        "positive_classes": [1, 5, 7, 8, 9],
        "negative_classes": [0, 2, 3, 4, 6],
        "prior": 0.5,
        "unlabeled_pos_ratio": 0.5,
    },
    "fashionmnist": {
        "name": "non_upper_vs_upper",
        "positive_classes": [1, 5, 7, 8, 9],
        "negative_classes": [0, 2, 3, 4, 6],
        "prior": 0.5,
        "unlabeled_pos_ratio": 0.5,
    },
    "cifar10": {
        "name": "vehicles_vs_animals",
        "positive_classes": [0, 1, 8, 9],
        "negative_classes": [2, 3, 4, 5, 6, 7],
        "prior": 0.5,
        "unlabeled_pos_ratio": 0.5,
    },
    "cifar100": {
        "name": "vehicles_superclass_vs_others",
        "positive_classes": [8, 13, 48, 58, 90],
        "negative_classes": [],
        "prior": 0.05,
        "unlabeled_pos_ratio": 0.05,
    },
}

DATASET_POS_CLASSES = {
    key: {tuple(value["positive_classes"]): value["name"]}
    for key, value in SEMANTIC_TASKS.items()
}

PRIOR_BY_DATASET = {
    key: value["prior"] for key, value in SEMANTIC_TASKS.items()
}

UNLABELED_POS_RATIO_BY_DATASET = {
    key: value["unlabeled_pos_ratio"] for key, value in SEMANTIC_TASKS.items()
}

NUM_LABELED_POS_BY_DATASET = {
    "mnist": 500,
    "fmnist": 500,
    "fashionmnist": 500,
    "cifar10": 500,
    "cifar100": 100,
}


def normalize_dataset_name(dataset: str) -> str:
    dataset = dataset.lower()
    if dataset in {"fashion", "fashion_mnist", "fashion-mnist"}:
        return "fmnist"
    return dataset


def semantic_task_for(dataset: str) -> dict:
    dataset = normalize_dataset_name(dataset)
    if dataset not in SEMANTIC_TASKS:
        raise ValueError(f"No semantic PU task is defined for dataset={dataset}")
    return SEMANTIC_TASKS[dataset]


@dataclass
class DataConfig:
    dataset: str = "cifar10"
    data_root: str = "./data"
    task_type: str = "semantic"
    positive_class: int = 0
    positive_classes: List[int] = field(default_factory=list)
    negative_classes: List[int] = field(default_factory=list)
    num_labeled_pos: int = 500
    num_unlabeled: int = 10000
    prior: float = 0.5
    unlabeled_pos_ratio: float = 0.5
    shift_level: str = "heavy"
    shift_fraction: float = 0.15
    shift_confidence_threshold: float = 0.15
    selection_scorer_epochs: int = 3
    num_workers: int = 4
    batch_size: int = 512


@dataclass
class ModelConfig:
    feature_dim: int = 128
    dropout: float = None
    in_channels: int = 3
    temperature: float = 0.7


@dataclass
class RFFConfig:
    rff_dim: int = 512
    kernel_bandwidth: float = 1.0
    trainable: bool = False


@dataclass
class LossConfig:
    prior: float = 0.5
    lambda_align: float = 0.3
    lambda_mmd: float = 0.3
    lambda_self: float = 0.5
    stop_gradient_weight: bool = True
    use_curriculum: bool = True
    tau_start: float = 0.9
    tau_end: float = 0.2
    self_train_tau: float = 0.9
    use_shift_correction: bool = True
    shift_correction_temp: float = 2.0
    use_adaptive_bandwidth: bool = True
    align_ramp_epochs: int = 10
    csca_max_active_ratio: float = None
    kmm_weight_lr: float = 1e-3
    kmm_var_reg: float = 0.01
    kmm_weight_clip: float = 5.0
    kmm_ema_decay: float = 0.99


@dataclass
class TrainConfig:
    epochs: int = 60
    lr: float = 3e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    scheduler: str = "cosine"
    selection_metric: str = "balanced"
    seed: int = 42
    device: str = "auto"
    eval_interval: int = 2
    save_best: bool = True
    output_dir: str = "./outputs"


@dataclass
class ExpConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    rff: RFFConfig = field(default_factory=RFFConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    mode: str = "nnpu_align"
    exp_name: str = "default"
