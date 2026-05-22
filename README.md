# PU Shift Project

Experiments for positive-unlabeled learning under semantic and covariate shift.

## Entry Points

- `main_baselines.py`: runs uPU, nnPU, PUc, nnPU+MMD, and nnPU+SelfTrain.
- `main_ours.py`: runs PULSE, PULDA, PU-AUC, and the shift-aware method.

## Example

```bash
python main_ours.py --mode single --dataset mnist --method puauc --epochs 1 --num_unlabeled 1000 --num_workers 0
```

Large datasets, logs, checkpoints, and generated figures are intentionally ignored by git.
