"""Stochastic cloning filter for delayed GNSS observations."""

from functools import partial
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, jit, lax

from kalman_filter.models import BicycleParams, normalize_angle, bicycle_dynamics, bicycle_jacobians


class CloningState(NamedTuple):
    """State for cloning filter (JIT-compatible)."""
    mu: Array           # (4,)
    P: Array            # (4, 4)
    mu_clone: Array     # (4,)
    P_clone: Array      # (4, 4)
    P_cross: Array      # (4, 4)
    clone_valid: Array  # scalar bool


@partial(jit, static_argnums=(5,))
def _ekf_predict_jit(
    mu: Array,
    P: Array,
    u: Array,
    Q: Array,
    Sigma_u: Array,
    params_tuple: tuple,  # (L, m, c, dt)
) -> tuple[Array, Array, Array]:
    """JIT-compiled EKF predict."""
    L, m, c, dt = params_tuple
    params = BicycleParams(L=L, m=m, c=c)
    
    F, G = bicycle_jacobians(mu, u, params, dt)
    mu_next = bicycle_dynamics(mu, u, params, dt)
    mu_next = mu_next.at[2].set(normalize_angle(mu_next[2]))
    P_next = F @ P @ F.T + G @ Sigma_u @ G.T + Q
    
    return mu_next, P_next, F


@jit
def _ekf_update_jit(
    mu: Array,
    P: Array,
    z: Array,
    R: Array,
) -> tuple[Array, Array]:
    """JIT-compiled EKF update for GNSS."""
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
def cloning_step(
    state: CloningState,
    u: Array,
    z: Array,
    has_gnss: Array,      # scalar bool
    should_clone: Array,  # scalar bool
    Q: Array,
    Sigma_u: Array,
    R: Array,
    params_tuple: tuple,  # static: (L, m, c, dt)
) -> CloningState:
    """Single step of cloning filter (fully JIT-compiled)."""
    
    # Create clone if requested
    state = lax.cond(
        should_clone,
        lambda s: CloningState(
            mu=s.mu, P=s.P,
            mu_clone=s.mu, P_clone=s.P, P_cross=s.P,
            clone_valid=jnp.array(True),
        ),
        lambda s: s,
        state,
    )
    
    # Predict
    mu_next, P_next, F = _ekf_predict_jit(state.mu, state.P, u, Q, Sigma_u, params_tuple)
    P_cross_next = F @ state.P_cross
    
    state = CloningState(
        mu=mu_next, P=P_next,
        mu_clone=state.mu_clone, P_clone=state.P_clone,
        P_cross=P_cross_next, clone_valid=state.clone_valid,
    )
    
    # GNSS update via cloning (Joseph form for numerical stability)
    def do_update(s):
        H = jnp.array([[1.0, 0.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0, 0.0]])
        z_pred = H @ s.mu_clone
        y = z - z_pred
        S = H @ s.P_clone @ H.T + R
        S_inv = jnp.linalg.inv(S)
        
        K_current = s.P_cross @ H.T @ S_inv
        K_clone = s.P_clone @ H.T @ S_inv
        
        mu_upd = s.mu + K_current @ y
        mu_upd = mu_upd.at[2].set(normalize_angle(mu_upd[2]))
        
        # Joseph form for P_upd: (I - K_current @ H_eff) @ P @ (I - K_current @ H_eff).T + K_current @ R @ K_current.T
        # Note: For cloning, H_eff maps clone state to observation, but K_current corrects current state.
        # The standard Joseph form applies to the clone's P update.
        # For current state P, we use the equivalent formulation.
        eye4 = jnp.eye(4)
        
        # Clone covariance update (Joseph form)
        IKH_clone = eye4 - K_clone @ H
        P_clone_upd = IKH_clone @ s.P_clone @ IKH_clone.T + K_clone @ R @ K_clone.T
        
        # Current covariance update (Joseph form equivalent)
        # P_upd = P - K_current @ S @ K_current.T is equivalent to Joseph when K is optimal
        # But for consistency and numerical stability, use explicit form:
        IKH_current = eye4 - K_current @ H
        P_upd = IKH_current @ s.P @ IKH_current.T + K_current @ R @ K_current.T
        
        # Cross covariance update
        P_cross_upd = s.P_cross - K_current @ S @ K_clone.T
        
        return CloningState(
            mu=mu_upd, P=P_upd,
            mu_clone=s.mu_clone + K_clone @ y,
            P_clone=P_clone_upd,
            P_cross=P_cross_upd,
            clone_valid=jnp.array(False),
        )
    
    state = lax.cond(
        has_gnss & state.clone_valid,
        do_update,
        lambda s: s,
        state,
    )
    
    return state


def run_cloning_filter(
    mu0: Array,
    P0: Array,
    u_all: Array,          # (T, 2)
    z_all: Array,          # (T, 2) - dummy where no GNSS
    has_gnss: Array,       # (T,) bool
    should_clone: Array,   # (T,) bool
    Q: Array,
    Sigma_u: Array,
    R: Array,
    params_tuple: tuple,
) -> tuple[Array, Array]:
    """
    Run cloning filter over all timesteps using lax.scan.
    
    Returns:
        mu_all: (T+1, 4) - state estimates
        P_all: (T+1, 4, 4) - covariances
    """
    init_state = CloningState(
        mu=mu0, P=P0,
        mu_clone=mu0, P_clone=P0, P_cross=P0,
        clone_valid=jnp.array(False),
    )
    
    def scan_fn(state, inputs):
        u, z, hg, sc = inputs
        new_state = cloning_step(state, u, z, hg, sc, Q, Sigma_u, R, params_tuple)
        return new_state, (new_state.mu, new_state.P)
    
    _, (mu_traj, P_traj) = lax.scan(
        scan_fn,
        init_state,
        (u_all, z_all, has_gnss, should_clone),
    )
    
    # Prepend initial state
    mu_all = jnp.concatenate([mu0[None, :], mu_traj], axis=0)
    P_all = jnp.concatenate([P0[None, :, :], P_traj], axis=0)
    
    return mu_all, P_all
