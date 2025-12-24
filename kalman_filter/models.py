"""Kinematic Bicycle Model with parameters."""

from typing import NamedTuple
import jax.numpy as jnp
from jax import Array


class BicycleParams(NamedTuple):
    """Parameters for kinematic bicycle model."""
    L: float      # wheelbase [m]
    m: float      # mass [kg]
    c: float      # drag coefficient [1/s]


def bicycle_dynamics(
    x: Array,
    u: Array,
    params: BicycleParams,
    dt: float,
) -> Array:
    """
    Discrete-time kinematic bicycle model (Euler integration).
    
    State: x = [px, py, psi, v]
        px, py: position [m]
        psi: heading [rad]
        v: velocity [m/s]
    
    Input: u = [f, delta]
        f: driving force [N]
        delta: steering angle [rad]
    
    Returns: x_next
    """
    px, py, psi, v = x[0], x[1], x[2], x[3]
    f, delta = u[0], u[1]
    
    L, m, c = params.L, params.m, params.c
    
    px_next = px + dt * v * jnp.cos(psi)
    py_next = py + dt * v * jnp.sin(psi)
    psi_next = psi + dt * v / L * jnp.tan(delta)
    v_next = v + dt * (f / m - c * v)
    
    return jnp.array([px_next, py_next, psi_next, v_next])


def bicycle_jacobians(
    x: Array,
    u: Array,
    params: BicycleParams,
    dt: float,
) -> tuple[Array, Array]:
    """
    Compute Jacobians of bicycle dynamics.
    
    Returns:
        F: Jacobian w.r.t. state (4x4)
        G: Jacobian w.r.t. input (4x2)
    """
    psi, v = x[2], x[3]
    delta = u[1]
    L, m, c = params.L, params.m, params.c
    
    # F = df/dx
    F = jnp.array([
        [1.0, 0.0, -dt * v * jnp.sin(psi), dt * jnp.cos(psi)],
        [0.0, 1.0,  dt * v * jnp.cos(psi), dt * jnp.sin(psi)],
        [0.0, 0.0,  1.0,                   dt / L * jnp.tan(delta)],
        [0.0, 0.0,  0.0,                   1.0 - dt * c],
    ])
    
    # G = df/du
    G = jnp.array([
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, dt * v / L / (jnp.cos(delta) ** 2)],
        [dt / m, 0.0],
    ])
    
    return F, G


def normalize_angle(angle: Array) -> Array:
    """Normalize angle to [-pi, pi]."""
    return jnp.arctan2(jnp.sin(angle), jnp.cos(angle))
