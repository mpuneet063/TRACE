import numpy as np
from numba import njit

g = 9.81  # acceleration due to gravity (m/s^2)


# helpers
def pair_moduli(E1, nu1, E2, nu2):
    Estar = 1 / ((1 - nu1**2) / E1 + (1 - nu2**2) / E2)
    G1, G2 = E1 / (2 * (1 + nu1)), E2 / (2 * (1 + nu2))     # shear moduli
    Gstar = 1 / ((2 - nu1) / G1 + (2 - nu2) / G2)
    return Estar, Gstar


def beta_from_e(e):
    return np.log(e) / np.sqrt(np.log(e)**2 + np.pi**2)


# one contact
@njit
def contact_force(delta, ddelta, vt, xi, Rstar, mstar, Estar, Gstar, beta, mu, dt):
    """
    Hertz-Mindlin force for one contact.

    delta  : overlap (m), > 0 in contact
    ddelta : rate of change of overlap (m/s), > 0 while approaching
    vt     : tangential slip speed at the contact point (m/s)
    xi     : tangential spring stretch from the previous step (m)
    Rstar, mstar, Estar, Gstar : effective radius, mass, Young's and shear modulus of the pair
    beta   : damping factor from restitution (negative)
    mu     : sliding friction coefficient
    dt     : time step (s)

    Returns Fn (normal force, N), Ft (tangential force, N), xi (updated stretch, m)
    """
    # normal force
    k = np.sqrt(Rstar * delta)
    Sn = 2 * Estar * k                                   # normal stiffness
    Fn = (4 / 3) * Estar * k * delta - 2 * np.sqrt(5 / 6) * beta * np.sqrt(Sn * mstar) * ddelta

    # tangential force
    St = 8 * Gstar * k                                   # tangential stiffness
    xi += vt * dt                                        # stretch the tangential spring
    Fs = -St * xi                                        # spring part
    Fd = 2 * np.sqrt(5 / 6) * beta * np.sqrt(St * mstar) * vt   # damper part
    Fmax = mu * max(Fn, 0.0)                             # Coulomb limit
    if abs(Fs) > Fmax:                                   # sliding
        xi *= Fmax / abs(Fs)                             # shrink spring to the limit
        Ft = -St * xi
    else:
        Ft = Fs + Fd
        if abs(Ft) > Fmax:
            Ft = np.sign(Ft) * Fmax

    return Fn, Ft, xi


# all forces together
@njit
def compute_forces(pos, vel, om, R, m, active, xi_pp, xi_pb, prm, F, T, Fpeak):
    """
    Net force F (N, 2), torque T (N,) and this step's largest normal force Fpeak (N,)
    on every fruit. pos and vel columns: 0 = x (along belt), 1 = z (up).

    prm (flat array): 0 V, 1 x0, 2 x1, 3 dt, 4 Eb, 5 Gb, 6 beta_b, 7 mu_b, 8 mur_b,
                      9 Ef, 10 Gf, 11 beta_f, 12 mu_f, 13 mur_f
    """
    n = len(R)
    dt = prm[3]
    for i in range(n):
        F[i, 0] = 0.0
        F[i, 1] = -m[i] * g if active[i] else 0.0
        T[i] = 0.0
        Fpeak[i] = 0.0

    for i in range(n):
        if not active[i]:
            continue

        # fruit on the belt
        delta = R[i] - pos[i, 1]
        if delta > 0 and prm[1] <= pos[i, 0] <= prm[2]:
            vt = vel[i, 0] + om[i] * R[i] - prm[0]       # bottom point relative to belt
            ddelta = -vel[i, 1]
            Fn, Ft, xi_pb[i] = contact_force(delta, ddelta, vt, xi_pb[i],
                                             R[i], m[i], prm[4], prm[5],
                                             prm[6], prm[7], dt)
            F[i, 0] += Ft
            F[i, 1] += Fn
            T[i] += Ft * R[i]
            T[i] -= prm[8] * max(Fn, 0.0) * R[i] * om[i] / max(abs(om[i]), 0.05)   # rolling resistance
            Fpeak[i] = max(Fpeak[i], Fn)
        else:
            xi_pb[i] = 0.0

        # fruit-fruit contacts
        for j in range(i + 1, n):
            if not active[j]:
                continue
            dx = pos[i, 0] - pos[j, 0]
            dz = pos[i, 1] - pos[j, 1]
            d = np.sqrt(dx * dx + dz * dz)
            delta = R[i] + R[j] - d
            if delta <= 0 or d == 0.0:
                xi_pp[i, j] = 0.0
                continue
            nx, nz = dx / d, dz / d                      # unit normal, j -> i
            tx, tz = -nz, nx                             # unit tangent
            rix, riz = -R[i] * nx, -R[i] * nz            # contact point from centre i
            rjx, rjz = R[j] * nx, R[j] * nz              # contact point from centre j
            vpix = vel[i, 0] - om[i] * riz               # contact-point velocities
            vpiz = vel[i, 1] + om[i] * rix
            vpjx = vel[j, 0] - om[j] * rjz
            vpjz = vel[j, 1] + om[j] * rjx
            dvx, dvz = vpix - vpjx, vpiz - vpjz
            ddelta = -(dvx * nx + dvz * nz)
            vt = dvx * tx + dvz * tz
            Rstar = R[i] * R[j] / (R[i] + R[j])
            mstar = m[i] * m[j] / (m[i] + m[j])
            Fn, Ft, xi_pp[i, j] = contact_force(delta, ddelta, vt, xi_pp[i, j],
                                                Rstar, mstar, prm[9], prm[10],
                                                prm[11], prm[12], dt)
            fx = Fn * nx + Ft * tx
            fz = Fn * nz + Ft * tz
            F[i, 0] += fx
            F[i, 1] += fz
            F[j, 0] -= fx
            F[j, 1] -= fz
            T[i] += rix * fz - riz * fx
            T[j] += rjx * (-fz) - rjz * (-fx)
            Mr = prm[13] * max(Fn, 0.0)                  # rolling resistance
            w = om[i] - om[j]
            s = w / max(abs(w), 0.05)
            T[i] -= Mr * R[i] * s
            T[j] += Mr * R[j] * s
            Fpeak[i] = max(Fpeak[i], Fn)
            Fpeak[j] = max(Fpeak[j], Fn)


# time loop
@njit
def run(n_steps, save_every, R, m, spawn_t, spawn_x, spawn_z, spawn_vx, spawn_vz, prm, x_remove):
    """
    Step the system with velocity Verlet (dt = prm[3]). Fruit appear at spawn_t (the feeder)
    and are removed past x_remove or below z = -0.5 m.
    Returns arrays of shape (frames, fruit): x, z, theta, active, peak contact force so far.
    """
    n = len(R)
    dt = prm[3]
    I = 0.4 * m * R**2                                   # moment of inertia, solid sphere

    pos = np.zeros((n, 2))
    vel = np.zeros((n, 2))
    om = np.zeros(n)
    theta = np.zeros(n)
    active = np.zeros(n, dtype=np.bool_)
    state = np.zeros(n, dtype=np.int64)                  # 0 waiting, 1 active, 2 removed
    xi_pp = np.zeros((n, n))
    xi_pb = np.zeros(n)
    F = np.zeros((n, 2))
    T = np.zeros(n)
    Fpeak = np.zeros(n)
    peak = np.zeros(n)                                   # running peak force per fruit

    n_save = n_steps // save_every + 1
    x_save = np.zeros((n_save, n))
    z_save = np.zeros((n_save, n))
    theta_save = np.zeros((n_save, n))
    active_save = np.zeros((n_save, n), dtype=np.bool_)
    peak_save = np.zeros((n_save, n))

    compute_forces(pos, vel, om, R, m, active, xi_pp, xi_pb, prm, F, T, Fpeak)

    k = 0
    for step in range(n_steps + 1):
        t = step * dt

        # feeder: release fruit
        for i in range(n):
            if state[i] == 0 and t >= spawn_t[i]:
                state[i] = 1
                active[i] = True
                pos[i, 0] = spawn_x[i]
                pos[i, 1] = spawn_z[i]
                vel[i, 0] = spawn_vx[i]
                vel[i, 1] = spawn_vz[i]
                om[i] = 0.0
                F[i, 0] = 0.0
                F[i, 1] = -m[i] * g
                T[i] = 0.0

        # save a frame
        if step % save_every == 0:
            for i in range(n):
                x_save[k, i] = pos[i, 0]
                z_save[k, i] = pos[i, 1]
                theta_save[k, i] = theta[i]
                active_save[k, i] = active[i]
                peak_save[k, i] = peak[i]
            k += 1

        if step == n_steps:
            break

        # half kick + drift
        for i in range(n):
            if not active[i]:
                continue
            vel[i, 0] += 0.5 * dt * F[i, 0] / m[i]
            vel[i, 1] += 0.5 * dt * F[i, 1] / m[i]
            om[i] += 0.5 * dt * T[i] / I[i]
            pos[i, 0] += dt * vel[i, 0]
            pos[i, 1] += dt * vel[i, 1]
            theta[i] += dt * om[i]

        compute_forces(pos, vel, om, R, m, active, xi_pp, xi_pb, prm, F, T, Fpeak)

        # second half kick, peak force, removal
        for i in range(n):
            if not active[i]:
                continue
            vel[i, 0] += 0.5 * dt * F[i, 0] / m[i]
            vel[i, 1] += 0.5 * dt * F[i, 1] / m[i]
            om[i] += 0.5 * dt * T[i] / I[i]
            peak[i] = max(peak[i], Fpeak[i])
            if pos[i, 0] > x_remove or pos[i, 1] < -0.5:
                active[i] = False
                state[i] = 2

    return x_save[:k], z_save[:k], theta_save[:k], active_save[:k], peak_save[:k]