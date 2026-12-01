# Experiment Configurations

Hyperparameters of the experiments, as YAML files. Each key is an option of
`src/training/train.py` (dash -> underscore, e.g. `fixed_tau` = `--fixed-tau`).

| File | Content | Read by |
| :--- | :--- | :--- |
| `final.yaml` | final model: MPNet, H=1024, d=128, dropout 0.3, lr 1e-4, batch 256, fixed tau, `classe` loss | `train.py --config` |
| `grid.yaml` | P4 hyperparameter grid: a list of values per option, 48 combinations | `grid.py` |

```bash
# final model, seeds 0, 1, 2 (command-line options override the file)
python src/training/train.py --config experiments/configs/final.yaml --seed 0
python src/training/train.py --config experiments/configs/final.yaml --seed 1
python src/training/train.py --config experiments/configs/final.yaml --seed 2

# P4 grid (--dry-run only prints the runs)
python src/training/grid.py --dry-run
```

Write floats with a dot (`1.0e-4`, not `1e-4`): PyYAML reads `1e-4` as a string.
