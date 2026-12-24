# -*- coding: utf-8 -*-
"""
Exploratory data analysis (EDA) figures for the inverted pendulum
identification dataset: distributions, feature-output correlation
heatmap, and lagged scatter relations.

Uses the same simulated dataset and parameters as pendulum_id_experiment.py.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- Same simulation as the main experiment ----------
m, l, g, b = 0.1, 0.5, 9.81, 0.02
J = m * l ** 2
Kp, Kd = 2.0, 0.5
Ts = 0.01
N = 10000
rng = np.random.default_rng(42)
prbs = np.where(rng.integers(0, 2, N) == 1, 0.5, -0.5)

theta, theta_dot = 0.05, 0.0
y_clean = np.zeros(N)
tau_seq = np.zeros(N)
y_clean[0] = theta
for k in range(1, N):
    tau = -Kp * theta - Kd * theta_dot + prbs[k]
    thddot = (m * g * l * np.sin(theta) - b * theta_dot + tau) / J
    theta_dot += thddot * Ts
    theta += theta_dot * Ts
    y_clean[k] = theta
    tau_seq[k] = tau

signal_power = np.mean(y_clean ** 2)
noise_power = signal_power / (10 ** (20 / 10))
noise = rng.normal(0, np.sqrt(noise_power), size=N)
y = y_clean + noise
u = tau_seq

ny, nu = 2, 2
X_list, Y_list = [], []
for k in range(max(ny, nu), N):
    X_list.append([y[k - 1], y[k - 2], u[k - 1], u[k - 2]])
    Y_list.append(y[k])
X = np.array(X_list)
Y = np.array(Y_list)
feat = ["θ(k-1)", "θ(k-2)", "τ(k-1)", "τ(k-2)"]

# Figure E1: output angle and input torque distributions
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].hist(y, bins=60, color="#1f77b4", alpha=0.8)
ax[0].set_xlabel("θ(k) / rad")
ax[0].set_ylabel("Frequency")
ax[1].hist(u, bins=20, color="#ff7f0e", alpha=0.8)
ax[1].set_xlabel("τ(k) / N·m")
ax[1].set_ylabel("Frequency")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "eda_fig1_dist.png"), dpi=300)
plt.close(fig)

# Figure E2: feature-output correlation heatmap
data = np.column_stack([X, Y])
labels = feat + ["θ(k)"]
corr = np.corrcoef(data.T)
fig, ax = plt.subplots(figsize=(6.2, 5.4))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                color="black", fontsize=9)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "eda_fig2_corr.png"), dpi=300)
plt.close(fig)

# Figure E3: lagged angle / torque vs current angle scatter
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].scatter(X[:, 0], Y, s=6, alpha=0.4, color="#2ca02c")
ax[0].set_xlabel("θ(k-1)")
ax[0].set_ylabel("θ(k)")
ax[1].scatter(X[:, 2], Y, s=6, alpha=0.4, color="#9467bd")
ax[1].set_xlabel("τ(k-1)")
ax[1].set_ylabel("θ(k)")
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "eda_fig3_scatter.png"), dpi=300)
plt.close(fig)

print("EDA figures saved to:", OUT_DIR)
