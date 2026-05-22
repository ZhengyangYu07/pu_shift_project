import random
import numpy as np
import torch


def set_seed(seed: int):
    """
    固定所有随机源。
    fix2: 为 DataLoader worker 显式设置 generator 和 worker_init_fn，
          确保多进程数据加载在相同 seed 下完全可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader_generator(seed: int) -> torch.Generator:
    """为 DataLoader 的 generator 参数创建确定性生成器。"""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def worker_init_fn(worker_id: int):
    """
    DataLoader worker 初始化函数，固定每个 worker 的随机种子。
    需配合 DataLoader(worker_init_fn=worker_init_fn) 使用。
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
