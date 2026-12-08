"""
run_belt.py: inputs, the three checks, then the feeder run.
Writes belt_run.npz (next to this file) for the Blender import script.
Run:  python run_belt.py
"""
import os
import time
import numpy as np
from physics import run, pair_moduli, beta_from_e, g

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- inputs
FPS = 30                          # Blender frame rate
STEPS_PER_FRAME = 334
DT = 1 / (FPS * STEPS_PER_FRAME)  # time step, ~0.1 ms

V = 0.3                           # belt speed, m/s (ASSUMED)
X0, X1 = 0.0, 1.2                 # belt start and end, m
X_REMOVE = 1.6                    # fruit removed past this x, m
X_FEED = 0.15                     # feeder position, m
H_DROP = 0.15                     # drop height, fruit bottom to belt, m
N_FRUIT = 20
T_END = 11.0                      # simulated time, s
SEED = 2

E_fruit, nu_fruit = 0.584e6, 0.24     # orange (Namdari Gharaghani 2018)
E_belt, nu_belt = 5e6, 0.49           # rubber belt (ASSUMED)
rho = 900.0                           # fruit density, kg/m^3 (ASSUMED)
e = 0.5                               # restitution (ASSUMED)
mu_b = np.tan(np.radians(15))         # fruit-belt sliding friction
mur_b = np.tan(np.radians(13))        # fruit-belt rolling resistance
mu_f, mur_f = 0.3, 0.05               # fruit-fruit friction, rolling resistance (ASSUMED)

Eb, Gb = pair_moduli(E_fruit, nu_fruit, E_belt, nu_belt)
Ef, Gf = pair_moduli(E_fruit, nu_fruit, E_fruit, nu_fruit)


def make_prm(V=V, dt=DT, mur_b=mur_b):
    """Flat parameter array (see physics.compute_forces for the order)."""
    return np.array([V, X0, X1, dt, Eb, Gb, beta_from_e(e), mu_b, mur_b,
                     Ef, Gf, beta_from_e(e), mu_f, mur_f])


def one(R, z0, vz0, prm, T, save_every=1):
    """Run a single fruit released at x = 0.5 m. Returns (t, x, z, peak)."""
    m = rho * 4 / 3 * np.pi * R**3
    n = int(round(T / prm[3]))
    x, z, th, a, pk = run(n, save_every, np.array([R]), np.array([m]), np.zeros(1),
                          np.array([0.5]), np.array([z0]), np.zeros(1), np.array([vz0]),
                          prm, 10.0)
    t = np.arange(len(x)) * prm[3] * save_every
    return t, x[:, 0], z[:, 0], pk[:, 0]


# ---------------------------------------------------------------- check 1: drop contact
R0 = 0.036
dt_fine = 1e-6
t, x, z, pk = one(R0, R0 + H_DROP, 0.0, make_prm(V=0.0, dt=dt_fine), 0.3)
inside = z < R0
i0 = np.argmax(inside)
i1 = i0 + np.argmax(~inside[i0:])
print(f"check 1  drop from {H_DROP*1e3:.0f} mm: contact {(i1 - i0)*dt_fine*1e3:.1f} ms "
      f"(expect ~13.9), peak force {pk[-1]:.1f} N (expect ~69)")

# ---------------------------------------------------------------- check 2: placed on belt
m0 = rho * 4 / 3 * np.pi * R0**3
d_s = (m0 * g / (4 / 3 * Eb * np.sqrt(R0)))**(2 / 3)       # static overlap under its weight
dt_c = 1e-5
for mr in (0.0, mur_b):
    t, x, z, pk = one(R0, R0 - d_s, 0.0, make_prm(dt=dt_c, mur_b=mr), 0.4)
    v = np.gradient(x, dt_c)
    if mr == 0.0:
        print(f"check 2a placed on belt, mu_r = 0: final speed {v[-5]:.4f} m/s "
              f"(expect 2V/7 = {2*V/7:.4f})")
    else:
        t99 = t[np.argmax(v > 0.99 * V)]
        print(f"check 2b placed on belt, mu_r = {mr:.2f}: belt speed after {t99:.3f} s "
              f"(expect V/(mu_r g) = {V/(mr*g):.3f})")

# ---------------------------------------------------------------- feeder run
rng = np.random.default_rng(SEED)
R = np.clip(rng.normal(0.036, 0.002, N_FRUIT), 0.032, 0.040)
m = rho * 4 / 3 * np.pi * R**3
spawn_t = np.cumsum(rng.uniform(0.3, 0.6, N_FRUIT))       # uneven feed
spawn_x = X_FEED + rng.uniform(-0.005, 0.005, N_FRUIT)
spawn_z = R + H_DROP
spawn_vx = rng.uniform(0.0, 0.05, N_FRUIT)
spawn_vz = np.zeros(N_FRUIT)

t0 = time.time()
x, z, theta, active, peak = run(int(round(T_END / DT)), STEPS_PER_FRAME, R, m, spawn_t,
                                spawn_x, spawn_z, spawn_vx, spawn_vz, make_prm(), X_REMOVE)
print(f"check 3  feeder run: {x.shape[0]} frames x {N_FRUIT} fruit in {time.time()-t0:.1f} s, "
      f"peak forces {peak[-1].min():.0f}-{peak[-1].max():.0f} N (expect ~55-85)")

out = os.path.join(HERE, "belt_run.npz")
np.savez(out, x=x, z=z, theta=theta, active=active, R=R, peak=peak,
         t=np.arange(x.shape[0]) / FPS)
print("saved", out)