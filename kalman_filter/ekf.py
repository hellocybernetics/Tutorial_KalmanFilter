"""Extended Kalman Filter core functions."""

import jax.numpy as jnp
from jax import Array

from kalman_filter.models import (
    BicycleParams,
    bicycle_dynamics,
    bicycle_jacobians,
    normalize_angle,
)


def ekf_predict(
    mu: Array,
    P: Array,
    u: Array,
    params: BicycleParams,
    Q: Array,
    Sigma_u: Array,
    dt: float,
) -> tuple[Array, Array, Array]:
    """
    EKF prediction step with input noise (slip).
    
    Args:
        mu: state mean (4,)
        P: state covariance (4, 4)
        u: control input (2,)
        params: bicycle model parameters
        Q: process noise covariance (4, 4) - for model uncertainty
        Sigma_u: input noise covariance (2, 2) - for slip
        dt: time step
    
    Returns:
        mu_next: predicted mean (4,)
        P_next: predicted covariance (4, 4)
        F: state Jacobian (4, 4)
    """
    F, G = bicycle_jacobians(mu, u, params, dt)
    
    mu_next = bicycle_dynamics(mu, u, params, dt)
    mu_next = mu_next.at[2].set(normalize_angle(mu_next[2]))
    
    # P_next = F P F^T + G Sigma_u G^T + Q
    P_next = F @ P @ F.T + G @ Sigma_u @ G.T + Q
    
    return mu_next, P_next, F


def ekf_update(
    mu: Array,
    P: Array,
    z: Array,
    R: Array,
) -> tuple[Array, Array]:
    """
    EKF update step for GNSS observation (x, y position).
    Uses Joseph form for numerical stability.
    
    Args:
        mu: state mean (4,)
        P: state covariance (4, 4)
        z: observation (2,) - [px, py]
        R: observation noise covariance (2, 2)
    
    Returns:
        mu_upd: updated mean (4,)
        P_upd: updated covariance (4, 4)
    """
    # H = [[1, 0, 0, 0], [0, 1, 0, 0]]
    H = jnp.array([[1.0, 0.0, 0.0, 0.0],
                   [0.0, 1.0, 0.0, 0.0]])
    
    # Innovation
    z_pred = H @ mu
    y = z - z_pred
    
    # Innovation covariance
    S = H @ P @ H.T + R
    
    # Kalman gain
    K = P @ H.T @ jnp.linalg.inv(S)
    
    # State update
    mu_upd = mu + K @ y
    mu_upd = mu_upd.at[2].set(normalize_angle(mu_upd[2]))
    
    # Covariance update (Joseph form)
    eye4 = jnp.eye(4)
    IKH = eye4 - K @ H
    P_upd = IKH @ P @ IKH.T + K @ R @ K.T
    
    return mu_upd, P_upd
