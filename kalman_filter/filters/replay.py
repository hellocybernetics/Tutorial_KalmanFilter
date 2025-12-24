"""Replay filter for delayed GNSS observations."""

from functools import partial
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, jit, lax

from kalman_filter.models import BicycleParams, normalize_angle, bicycle_dynamics, bicycle_jacobians


class ReplayState(NamedTuple):
    """State for replay filter (JIT-compatible)."""
    mu: Array           # (4,)
    P: Array            # (4, 4)
    mu_hist: Array      # (buffer_size, 4)
    P_hist: Array       # (buffer_size, 4, 4)
    u_hist: Array       # (buffer_size, 2)
    step: Array         # scalar int


@partial(jit, static_argnums=(5,))
def _ekf_predict_jit(
    mu: Array,
    P: Array,
    u: Array,
    Q: Array,
    Sigma_u: Array,
    params_tuple: tuple,
) -> tuple[Array, Array]:
    """JIT-compiled EKF predict (no F return for speed)."""
    L, m, c, dt = params_tuple
    params = BicycleParams(L=L, m=m, c=c)
    
    F, G = bicycle_jacobians(mu, u, params, dt)
    mu_next = bicycle_dynamics(mu, u, params, dt)
    mu_next = mu_next.at[2].set(normalize_angle(mu_next[2]))
    P_next = F @ P @ F.T + G @ Sigma_u @ G.T + Q
    
    return mu_next, P_next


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


@partial(jit, static_argnums=(4, 5))
def replay_step_predict_only(
    state: ReplayState,
    u: Array,
    Q: Array,
    Sigma_u: Array,
    params_tuple: tuple,
    buffer_size: int,
) -> ReplayState:
    """Prediction step only (no GNSS)."""
    mu_next, P_next = _ekf_predict_jit(state.mu, state.P, u, Q, Sigma_u, params_tuple)
    
    next_step = state.step + 1
    idx = next_step % buffer_size
    prev_idx = state.step % buffer_size
    
    mu_hist = state.mu_hist.at[idx].set(mu_next)
    P_hist = state.P_hist.at[idx].set(P_next)
    u_hist = state.u_hist.at[prev_idx].set(u)
    
    return ReplayState(
        mu=mu_next, P=P_next,
        mu_hist=mu_hist, P_hist=P_hist, u_hist=u_hist,
        step=next_step,
    )


@partial(jit, static_argnums=(5, 6, 7))
def replay_gnss_update(
    state: ReplayState,
    z: Array,
    Q: Array,
    Sigma_u: Array,
    R: Array,
    params_tuple: tuple,
    delay_steps: int,
    buffer_size: int,
) -> ReplayState:
    """
    GNSS update with history replay.
    Re-propagates from obs_step to current step.
    """
    current_step = state.step
    obs_step = current_step - delay_steps
    obs_idx = obs_step % buffer_size
    
    # Get state at observation time and update
    mu_obs = state.mu_hist[obs_idx]
    P_obs = state.P_hist[obs_idx]
    mu_upd, P_upd = _ekf_update_jit(mu_obs, P_obs, z, R)
    
    # Re-propagate from obs_step to current_step using stored inputs
    def scan_reprop(carry, offset):
        mu_c, P_c = carry
        u_idx = (obs_step + offset) % buffer_size
        u_c = state.u_hist[u_idx]
        mu_next, P_next = _ekf_predict_jit(mu_c, P_c, u_c, Q, Sigma_u, params_tuple)
        return (mu_next, P_next), (mu_next, P_next)
    
    offsets = jnp.arange(delay_steps)
    (mu_final, P_final), (mu_traj, P_traj) = lax.scan(
        scan_reprop, (mu_upd, P_upd), offsets
    )
    
    # Update history with re-propagated values
    mu_hist = state.mu_hist.at[obs_idx].set(mu_upd)
    P_hist = state.P_hist.at[obs_idx].set(P_upd)
    
    def update_hist_entry(i, hp):
        mh, ph = hp
        write_idx = (obs_step + 1 + i) % buffer_size
        mh = mh.at[write_idx].set(mu_traj[i])
        ph = ph.at[write_idx].set(P_traj[i])
        return (mh, ph)
    
    mu_hist, P_hist = lax.fori_loop(0, delay_steps, update_hist_entry, (mu_hist, P_hist))
    
    return ReplayState(
        mu=mu_final, P=P_final,
        mu_hist=mu_hist, P_hist=P_hist, u_hist=state.u_hist,
        step=state.step,
    )


def run_replay_filter(
    mu0: Array,
    P0: Array,
    u_all: Array,          # (T, 2)
    z_all: Array,          # (T, 2)
    gnss_arrival_mask: Array,  # (T,) bool - when GNSS arrives
    Q: Array,
    Sigma_u: Array,
    R: Array,
    params_tuple: tuple,
    delay_steps: int,
    buffer_size: int,
) -> tuple[Array, Array]:
    """
    Run replay filter over all timesteps.
    
    Note: Uses Python loop but with JIT-compiled steps.
    Full lax.scan is complex due to variable GNSS timing.
    """
    mu_hist = jnp.zeros((buffer_size, 4))
    mu_hist = mu_hist.at[0].set(mu0)
    P_hist = jnp.zeros((buffer_size, 4, 4))
    P_hist = P_hist.at[0].set(P0)
    u_hist = jnp.zeros((buffer_size, 2))
    
    state = ReplayState(
        mu=mu0, P=P0,
        mu_hist=mu_hist, P_hist=P_hist, u_hist=u_hist,
        step=jnp.array(0),
    )
    
    T = u_all.shape[0]
    mu_list = [mu0]
    P_list = [P0]
    
    # Pre-compile the functions
    _predict = partial(replay_step_predict_only, 
                       Q=Q, Sigma_u=Sigma_u, params_tuple=params_tuple, 
                       buffer_size=buffer_size)
    _update = partial(replay_gnss_update,
                      Q=Q, Sigma_u=Sigma_u, R=R, params_tuple=params_tuple,
                      delay_steps=delay_steps, buffer_size=buffer_size)
    
    for t in range(T):
        # GNSS update BEFORE predict to ensure correct timing:
        # When gnss_arrival_mask[t] is true, state.step == t (arrival_step),
        # so obs_step = t - delay_steps matches the observation generation.
        if gnss_arrival_mask[t] and state.step >= delay_steps:
            state = _update(state, z_all[t])
        
        state = _predict(state, u_all[t])
        
        mu_list.append(state.mu)
        P_list.append(state.P)
    
    return jnp.stack(mu_list), jnp.stack(P_list)


def run_replay_filter_scan(
    mu0: Array,
    P0: Array,
    u_all: Array,          # (T, 2)
    z_all: Array,          # (T, 2)
    gnss_arrival_steps: Array,  # (N,) int - steps when GNSS arrives
    Q: Array,
    Sigma_u: Array,
    R: Array,
    params_tuple: tuple,
    delay_steps: int,
    buffer_size: int,
) -> tuple[Array, Array]:
    """
    Run replay filter using lax.scan for prediction, 
    with separate GNSS updates.
    
    More efficient than Python loop version.
    """
    mu_hist = jnp.zeros((buffer_size, 4))
    mu_hist = mu_hist.at[0].set(mu0)
    P_hist = jnp.zeros((buffer_size, 4, 4))
    P_hist = P_hist.at[0].set(P0)
    u_hist = jnp.zeros((buffer_size, 2))
    
    init_state = ReplayState(
        mu=mu0, P=P0,
        mu_hist=mu_hist, P_hist=P_hist, u_hist=u_hist,
        step=jnp.array(0),
    )
    
    # Run predictions in segments between GNSS updates
    T = u_all.shape[0]
    gnss_steps = jnp.concatenate([jnp.array([-1]), gnss_arrival_steps, jnp.array([T])])
    
    state = init_state
    all_mu = [mu0]
    all_P = [P0]
    
    @partial(jit, static_argnums=(4, 5))
    def run_segment(state, u_segment, Q, Sigma_u, params_tuple, buffer_size):
        def scan_pred(s, u):
            s_new = replay_step_predict_only(s, u, Q, Sigma_u, params_tuple, buffer_size)
            return s_new, (s_new.mu, s_new.P)
        final_state, (mus, Ps) = lax.scan(scan_pred, state, u_segment)
        return final_state, mus, Ps
    
    for i in range(len(gnss_steps) - 1):
        # For first segment, start at 0. For subsequent segments, start at GNSS step
        # (not +1) because we need to process the input at GNSS arrival step.
        if i == 0:
            start = int(gnss_steps[i]) + 1  # -1 + 1 = 0
        else:
            start = int(gnss_steps[i])  # Continue from GNSS arrival step
        end = int(gnss_steps[i + 1])
        
        if end > start:
            u_seg = u_all[start:end]
            state, mus, Ps = run_segment(state, u_seg, Q, Sigma_u, params_tuple, buffer_size)
            all_mu.append(mus)
            all_P.append(Ps)
        
        # GNSS update at end step (if not final)
        if i < len(gnss_steps) - 2 and end < T:
            if state.step >= delay_steps:
                state = replay_gnss_update(
                    state, z_all[end], Q, Sigma_u, R, 
                    params_tuple, delay_steps, buffer_size
                )
    
    mu_all = jnp.concatenate([a if a.ndim == 2 else a[None] for a in all_mu], axis=0)
    P_all = jnp.concatenate([a if a.ndim == 3 else a[None] for a in all_P], axis=0)
    
    return mu_all, P_all
