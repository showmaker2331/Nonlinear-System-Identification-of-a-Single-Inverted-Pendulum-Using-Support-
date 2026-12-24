# Nonlinear System Identification of a Single Inverted Pendulum

Machine learning course project: data-driven identification of a single inverted
pendulum, taking the control torque as the input and the pendulum angle as the
output. Two data-mining approaches are used — exploratory data analysis (EDA) and
regression modeling — comparing a linear ARX baseline with two nonlinear models.

## Dataset

The dataset is generated entirely by simulation; no external data file is needed.

- Dynamics: `J·θ'' = m·g·l·sinθ − b·θ' + τ`, discretized with `Ts = 0.01 s`.
- Parameters: `m = 0.1 kg`, `l = 0.5 m`, `g = 9.81 m/s²`, `b = 0.02`, `J = m·l²`.
- Excitation: a PD feedback (`Kp = 2.0`, `Kd = 0.5`) plus a PRBS of `±0.5 N·m`.
- Noise: 20 dB measurement noise; `N = 10000` samples; random seed `42`.
- NARX regression vector: `[θ(k-1), θ(k-2), τ(k-1), τ(k-2)]`, label `θ(k)`.
- Split: chronological, first 70% training / last 30% test (no shuffling).

## Models

| Model | Description |
|---|---|
| Linear LS (ARX) | Least-squares linear baseline on the standardized NARX vector |
| SVR (RBF) | Support vector regression, RBF kernel, `C = 10.0`, `ε = 0.01` |
| GPR | Gaussian process regression, squared-exponential + noise kernel, 1500-sample sub-sample for hyperparameter optimization |

## Results (one-step-ahead prediction, test set)

| Model | MSE | MAE | R² |
|---|---|---|---|
| Linear LS (ARX) | 0.0000 | 0.0053 | 0.9781 |
| SVR (RBF) | 0.0000 | 0.0047 | 0.9818 |
| GPR | 0.0000 | 0.0048 | 0.9808 |

SVR gives the best MAE and R²; GPR matches it while additionally providing a
predictive confidence interval.

## Reproduce

```bash
pip install -r requirements.txt

# Main experiment: simulation, training, metrics and Figures 1–5
python pendulum_id_experiment.py

# EDA figures: distributions, correlation heatmap, scatter plots
python eda_figs.py
```

Generated outputs are written to the same directory as the scripts:

- `pend_fig1_torque.png` … `pend_fig5_gpr.png` (main experiment)
- `eda_fig1_dist.png`, `eda_fig2_corr.png`, `eda_fig3_scatter.png` (EDA)
- `pend_metrics.txt` (MSE / MAE / R² for the three models)

## Directory

```
pendulum-id-code/
├── pendulum_id_experiment.py   # simulation, training, metrics, Figures 1–5
├── eda_figs.py                  # EDA Figures 1–3
├── pend_metrics.txt             # recorded metrics
├── requirements.txt
└── README.md
```

## Scope and limitations

- Only one-step-ahead prediction is evaluated; free-running multi-step recursion
  is not considered because the error on this unstable plant grows with the horizon.
- The dataset comes from a simulated plant; validation on a physical inverted
  pendulum platform is future work.
- Hyperparameters were not tuned through systematic cross-validation.
