import scipy.io
import numpy as np
import polars as pl
import control as ct
import matplotlib.pyplot as plt
from scipy import signal

# --- 1. Load Part 2 design plant ---
df = pl.read_csv("MSD2026_Plant_Coefficients.csv").sort("s_power", descending=True)
scale = df["denominator"][0]
num = df["numerator"].to_numpy() / scale
den = df["denominator"].to_numpy() / scale
delay = df["input_delay_s"][0]
dt = df["sample_time_s"][0]

P_nodelay = ct.tf(num, den, dt)
print("Design Plant (no delay):\n", P_nodelay)
print(f"Delay: {delay} s | DC gain: {np.real(ct.dcgain(P_nodelay)):.4f}")
print("Poles [Hz]:", np.abs(ct.poles(P_nodelay)) / (2 * np.pi))

# --- 2. Load Part 1 closed-loop signals ---
signals = scipy.io.loadmat("MSD2026_Signals_for_CLSysID.mat", squeeze_me=True)
fs = 1 / 30e-6
Ts = 1.0 / fs

r, y, u, e = signals["r"], signals["y"], signals["u"], signals["e"]
t = np.arange(len(y)) * Ts

print(f"\nMax |e - (r - y)|: {np.max(np.abs(e - (r - y))):.4e}")
print(f"u min/max: [{np.min(u):.2f}, {np.max(u):.2f}] V")

# --- 3. Time-domain overview (downsampled) ---
step = 10
sigs = [r, y, u, e]
labels = [r"$r$ [V]", r"$y$ [V]", r"$u$ [V]", r"$e$ [V]"]
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
for i in range(4):
    ax[i].plot(t[::step], sigs[i][::step], lw=0.8, color=colors[i])
    ax[i].set_ylabel(labels[i])
    ax[i].grid(True, alpha=0.3)
ax[-1].set_xlabel("Time [s]")
fig.suptitle("Part 1: Time-Domain Signals")
plt.tight_layout()

# --- 4. Part 1: PSD, Empirical Plant FRF & Coherence ---
nperseg = 2**13  # 8192 samples (~4.07 Hz resolution, cleaner averaging)
f, P_rr = signal.welch(r, fs=fs, nperseg=nperseg)
_, P_uu = signal.welch(u, fs=fs, nperseg=nperseg)
_, P_yy = signal.welch(y, fs=fs, nperseg=nperseg)

_, S_yr = signal.csd(y, r, fs=fs, nperseg=nperseg)
_, S_ur = signal.csd(u, r, fs=fs, nperseg=nperseg)
_, coh_yr = signal.coherence(y, r, fs=fs, nperseg=nperseg)
_, coh_ur = signal.coherence(u, r, fs=fs, nperseg=nperseg)

P_hat = S_yr / S_ur
valid = f > 0

fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].loglog(f[valid], P_rr[valid], color="tab:blue", label=r"$S_{rr}$")
ax[0].loglog(f[valid], P_uu[valid], color="tab:green", label=r"$S_{uu}$")
ax[0].loglog(f[valid], P_yy[valid], color="tab:orange", label=r"$S_{yy}$")
ax[0].set_ylabel(r"PSD [$\mathrm{V}^2$/Hz]")
ax[0].legend(loc="best")

ax[1].semilogx(f[valid], 20 * np.log10(np.abs(P_hat[valid])), color="tab:purple")
ax[1].set_ylabel(r"$|\hat{P}(j\omega)|$ [dB]")

ax[2].semilogx(f[valid], coh_yr[valid], color="tab:orange", label=r"$\gamma^2_{yr}$")
ax[2].semilogx(f[valid], coh_ur[valid], color="tab:green", label=r"$\gamma^2_{ur}$")
ax[2].set_ylabel(r"Coherence $\gamma^2$")
ax[2].set_xlabel("Frequency [Hz]")
ax[2].set_ylim([0, 1.05])
ax[2].legend(loc="best")

for a in ax:
    a.grid(True, which="both", alpha=0.3)
fig.suptitle("Part 1: Empirical Plant Estimate")
plt.tight_layout()

# --- 5. Part 2: Design Plant Bode (with exact delay) ---
omega = 2 * np.pi * f[valid]
P_des_jw = ct.frequency_response(P_nodelay, omega).fresp[0, 0, :] * np.exp(-1j * omega * delay)

fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
ax[0].semilogx(f[valid], 20 * np.log10(np.abs(P_des_jw)), color="tab:blue")
ax[0].set_ylabel(r"$|P(j\omega)|$ [dB]")
ax[1].semilogx(f[valid], np.unwrap(np.angle(P_des_jw)) * 180 / np.pi, color="tab:blue")
ax[1].set_ylabel(r"$\angle P(j\omega)$ [deg]")
ax[1].set_xlabel("Frequency [Hz]")
for a in ax:
    a.grid(True, which="both", alpha=0.3)
fig.suptitle("Part 2: Design Plant Frequency Response")
plt.tight_layout()

plt.show()