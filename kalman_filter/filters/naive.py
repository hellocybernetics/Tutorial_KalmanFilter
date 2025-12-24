"""Naive filter without delay correction (baseline)."""

from functools import partial

import jax.numpy as jnp
from jax import Array, jit, lax

from kalman_filter.models import BicycleParams, normalize_angle, bicycle_dynamics, bicycle_jacobians


@partial(jit, static_argnums=(5,))
def _ekf_predict(
    mu: Array,
    P: Array,
    u: Array,
    Q: Array,
    Sigma_u: Array,
    params_tuple: tuple,
) -> tuple[Array, Array]:
    """EKF predict step."""
    L, m, c, dt = params_tuple
    params = BicycleParams(L=L, m=m, c=c)
    
    F, G = bicycle_jacobians(mu, u, params, dt)
    mu_next = bicycle_dynamics(mu, u, params, dt)
    mu_next = mu_next.at[2].set(normalize_angle(mu_next[2]))
    P_next = F @ P @ F.T + G @ Sigma_u @ G.T + Q
    
    return mu_next, P_next


@jit
def _ekf_update(
    mu: Array,
    P: Array,
    z: Array,
    R: Array,
) -> tuple[Array, Array]:
    """EKF update step for GNSS."""
    H = jnp.array([[1.0, 0.0, 0.0, 0.0],
                   [0.0, 1.0, 0.0, 0.0]])
    
    z_pred = H @ mu
    y = z - z_pred
    S = H @ P @ H.T + R
    K = P @ H.T @ jnp.linalg.inv(S)
    
    mu_upd = mu + K @ y
    mu_upd = mu_upd.at[2].set(normalize_angle(mu_upd[2]))
    
    eye4 = jnp.eye(4)
    IKH = eye4 - K @ H
    P_upd = IKH @ P @ IKH.T + K @ R @ K.T
    
    return mu_upd, P_upd


@partial(jit, static_argnums=(8,))
def naive_step(
    mu: Array,
    P: Array,
    u: Array,
    z: Array,
    has_gnss: Array,
    Q: Array,
    Sigma_u: Array,
    R: Array,
    params_tuple: tuple,  # static: index 8 (0-indexed, 9 args total)
) -> tuple[Array, Array]:
    """
    Single step of naive filter.
    
    Treats delayed GNSS observations as if they were current.
    This is WRONG but serves as a baseline to show why delay correction matters.
    """
    # Predict
    mu, P = _ekf_predict(mu, P, u, Q, Sigma_u, params_tuple)
    
    # Update (ignoring delay - treats observation as current)
    mu, P = lax.cond(
        has_gnss,
        lambda args: _ekf_update(args[0], args[1], z, R),
        lambda args: (args[0], args[1]),
        (mu, P),
    )
    
    return mu, P


def run_naive_filter(
    mu0: Array,
    P0: Array,
    u_all: Array,          # (T, 2)
    z_all: Array,          # (T, 2)
    has_gnss: Array,       # (T,) bool - when GNSS arrives
    Q: Array,
    Sigma_u: Array,
    R: Array,
    params_tuple: tuple,
) -> tuple[Array, Array]:
    """
    Run naive filter over all timesteps using lax.scan.
    
    This filter ignores delay and treats delayed observations as current.
    
    Returns:
        mu_all: (T+1, 4) - state estimates
        P_all: (T+1, 4, 4) - covariances
    """
    def scan_fn(carry, inputs):
        mu, P = carry
        u, z, hg = inputs
        mu_new, P_new = naive_step(mu, P, u, z, hg, Q, Sigma_u, R, params_tuple)
        return (mu_new, P_new), (mu_new, P_new)
    
    _, (mu_traj, P_traj) = lax.scan(
        scan_fn,
        (mu0, P0),
        (u_all, z_all, has_gnss),
    )
    
    mu_all = jnp.concatenate([mu0[None, :], mu_traj], axis=0)
    P_all = jnp.concatenate([P0[None, :, :], P_traj], axis=0)
    
    return mu_all, P_all
