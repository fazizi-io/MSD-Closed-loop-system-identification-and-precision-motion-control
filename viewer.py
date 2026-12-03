# %% Load data (run once!)
import numpy as np
import scipy.io
import matplotlib.pyplot as plt

data = scipy.io.loadmat("MSD2026_Signals_for_CLSysID.mat", squeeze_me=True)
r, y, u, e = data["r"], data["y"], data["u"], data["e"]

# Basic signal properties for optimal plotting and preventing aliasing/leakage etc
Ts = 30e-6
fs = 1.0 / Ts
t = np.arange(len(y)) * Ts

# %% Plot (re-run just this cell in milliseconds)
fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True)

ax[0].plot(t, r, color="tab:blue")
ax[0].set_ylabel("r [V]")
ax[0].grid(True)

ax[1].plot(t, y, color="tab:orange")
ax[1].set_ylabel("y [V]")
ax[1].grid(True)

ax[2].plot(t, u, color="tab:green")
ax[2].set_ylabel("u [V]")
ax[2].grid(True)

ax[3].plot(t, e, color="tab:red")
ax[3].set_ylabel("e [V]")
ax[3].set_xlabel("Time [s]")
ax[3].grid(True)

plt.tight_layout()
plt.show()