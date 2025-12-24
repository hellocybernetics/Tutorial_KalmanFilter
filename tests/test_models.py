"""Tests for bicycle model."""

import jax.numpy as jnp
import pytest
from jax import jacfwd

from kalman_filter.models import (
    BicycleParams,
    bicycle_dynamics,
    bicycle_jacobians,
    normalize_angle,
)


class TestBicycleParams:
    def test_params_creation(self):
        params = BicycleParams(L=2.5, m=1500.0, c=0.1)
        assert params.L == 2.5
        assert params.m == 1500.0
        assert params.c == 0.1


class TestBicycleDynamics:
    @pytest.fixture
    def params(self):
        return BicycleParams(L=2.5, m=1500.0, c=0.1)
    
    @pytest.fixture
    def dt(self):
        return 1.0 / 500.0
    
    def test_stationary(self, params, dt):
        """Stationary vehicle with no input stays stationary."""
        x = jnp.array([0.0, 0.0, 0.0, 0.0])
        u = jnp.array([0.0, 0.0])
        x_next = bicycle_dynamics(x, u, params, dt)
        assert jnp.allclose(x_next, x, atol=1e-10)
    
    def test_straight_motion(self, params, dt):
        """Moving straight with constant velocity."""
        x = jnp.array([0.0, 0.0, 0.0, 10.0])  # v=10 m/s, heading=0
        u = jnp.array([0.0, 0.0])  # no force, no steering
        x_next = bicycle_dynamics(x, u, params, dt)
        
        # Position should increase in x direction
        assert x_next[0] > x[0]
        assert jnp.isclose(x_next[1], 0.0, atol=1e-10)
        # Velocity should decrease due to drag
        assert x_next[3] < x[3]
    
    def test_acceleration(self, params, dt):
        """Force causes acceleration."""
        x = jnp.array([0.0, 0.0, 0.0, 0.0])
        u = jnp.array([1500.0, 0.0])  # F = m => a = 1 m/s^2
        x_next = bicycle_dynamics(x, u, params, dt)
        
        expected_v = dt * 1.0  # v = dt * a
        assert jnp.isclose(x_next[3], expected_v, rtol=1e-5)
    
    def test_turning(self, params, dt):
        """Steering causes heading change."""
        x = jnp.array([0.0, 0.0, 0.0, 10.0])
        u = jnp.array([0.0, 0.3])  # steering angle
        x_next = bicycle_dynamics(x, u, params, dt)
        
        # Heading should change
        assert x_next[2] != 0.0


class TestBicycleJacobians:
    @pytest.fixture
    def params(self):
        return BicycleParams(L=2.5, m=1500.0, c=0.1)
    
    @pytest.fixture
    def dt(self):
        return 1.0 / 500.0
    
    def test_jacobian_shapes(self, params, dt):
        """Jacobians have correct shapes."""
        x = jnp.array([1.0, 2.0, 0.5, 10.0])
        u = jnp.array([100.0, 0.1])
        F, G = bicycle_jacobians(x, u, params, dt)
        
        assert F.shape == (4, 4)
        assert G.shape == (4, 2)
    
    def test_jacobian_autodiff(self, params, dt):
        """Compare analytical Jacobian with JAX autodiff."""
        x = jnp.array([1.0, 2.0, 0.5, 10.0])
        u = jnp.array([100.0, 0.1])
        
        F_analytical, G_analytical = bicycle_jacobians(x, u, params, dt)
        
        # Use JAX autodiff for F (Jacobian w.r.t. x)
        def f_x(x_):
            return bicycle_dynamics(x_, u, params, dt)
        F_autodiff = jacfwd(f_x)(x)
        
        assert jnp.allclose(F_analytical, F_autodiff, atol=1e-5)
        
        # Use JAX autodiff for G (Jacobian w.r.t. u)
        def f_u(u_):
            return bicycle_dynamics(x, u_, params, dt)
        G_autodiff = jacfwd(f_u)(u)
        
        assert jnp.allclose(G_analytical, G_autodiff, atol=1e-5)


class TestNormalizeAngle:
    def test_within_range(self):
        """Angles within [-pi, pi] are unchanged."""
        assert jnp.isclose(normalize_angle(jnp.array(0.0)), 0.0)
        assert jnp.isclose(normalize_angle(jnp.array(1.0)), 1.0)
        assert jnp.isclose(normalize_angle(jnp.array(-1.0)), -1.0)
    
    def test_wrap_positive(self):
        """Angles > pi are wrapped."""
        result = normalize_angle(jnp.array(4.0))
        assert -jnp.pi <= result <= jnp.pi
    
    def test_wrap_negative(self):
        """Angles < -pi are wrapped."""
        result = normalize_angle(jnp.array(-4.0))
        assert -jnp.pi <= result <= jnp.pi
    
    def test_wrap_large(self):
        """Large angles are wrapped correctly."""
        result = normalize_angle(jnp.array(10 * jnp.pi + 0.5))
        assert jnp.isclose(result, 0.5, atol=1e-5)
