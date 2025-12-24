"""Tests for EKF core functions."""

import jax.numpy as jnp
import pytest

from kalman_filter.models import BicycleParams
from kalman_filter.ekf import ekf_predict, ekf_update


class TestEKFPredict:
    @pytest.fixture
    def params(self):
        return BicycleParams(L=2.5, m=1500.0, c=0.1)
    
    @pytest.fixture
    def dt(self):
        return 1.0 / 500.0
    
    @pytest.fixture
    def Q(self):
        return jnp.diag(jnp.array([0.01, 0.01, 0.001, 0.01]))
    
    @pytest.fixture
    def Sigma_u(self):
        return jnp.diag(jnp.array([10.0, 0.01]))
    
    def test_predict_shapes(self, params, dt, Q, Sigma_u):
        """Predict returns correct shapes."""
        mu = jnp.array([0.0, 0.0, 0.0, 10.0])
        P = jnp.eye(4) * 0.1
        u = jnp.array([0.0, 0.0])
        
        mu_next, P_next, F = ekf_predict(mu, P, u, params, Q, Sigma_u, dt)
        
        assert mu_next.shape == (4,)
        assert P_next.shape == (4, 4)
        assert F.shape == (4, 4)
    
    def test_covariance_growth(self, params, dt, Q, Sigma_u):
        """Covariance grows with prediction (no update)."""
        mu = jnp.array([0.0, 0.0, 0.0, 10.0])
        P = jnp.eye(4) * 0.1
        u = jnp.array([0.0, 0.0])
        
        _, P_next, _ = ekf_predict(mu, P, u, params, Q, Sigma_u, dt)
        
        # Trace should increase due to Q and Sigma_u
        assert jnp.trace(P_next) >= jnp.trace(P)
    
    def test_covariance_symmetric(self, params, dt, Q, Sigma_u):
        """Predicted covariance is symmetric."""
        mu = jnp.array([1.0, 2.0, 0.5, 10.0])
        P = jnp.eye(4) * 0.1
        u = jnp.array([100.0, 0.1])
        
        _, P_next, _ = ekf_predict(mu, P, u, params, Q, Sigma_u, dt)
        
        assert jnp.allclose(P_next, P_next.T, atol=1e-10)
    
    def test_covariance_positive_definite(self, params, dt, Q, Sigma_u):
        """Predicted covariance is positive definite."""
        mu = jnp.array([1.0, 2.0, 0.5, 10.0])
        P = jnp.eye(4) * 0.1
        u = jnp.array([100.0, 0.1])
        
        _, P_next, _ = ekf_predict(mu, P, u, params, Q, Sigma_u, dt)
        
        eigenvalues = jnp.linalg.eigvalsh(P_next)
        assert jnp.all(eigenvalues > 0)


class TestEKFUpdate:
    @pytest.fixture
    def R(self):
        return jnp.diag(jnp.array([1.0, 1.0]))
    
    def test_update_shapes(self, R):
        """Update returns correct shapes."""
        mu = jnp.array([0.0, 0.0, 0.0, 10.0])
        P = jnp.eye(4) * 10.0
        z = jnp.array([0.5, 0.5])
        
        mu_upd, P_upd = ekf_update(mu, P, z, R)
        
        assert mu_upd.shape == (4,)
        assert P_upd.shape == (4, 4)
    
    def test_covariance_reduction(self, R):
        """Update reduces covariance (in observed states)."""
        mu = jnp.array([0.0, 0.0, 0.0, 10.0])
        P = jnp.eye(4) * 10.0
        z = jnp.array([0.0, 0.0])  # Perfect observation
        
        _, P_upd = ekf_update(mu, P, z, R)
        
        # Position covariance should decrease
        assert P_upd[0, 0] < P[0, 0]
        assert P_upd[1, 1] < P[1, 1]
    
    def test_perfect_observation(self, R):
        """Mean moves toward observation."""
        mu = jnp.array([0.0, 0.0, 0.0, 10.0])
        P = jnp.eye(4) * 10.0
        z = jnp.array([5.0, 5.0])
        
        mu_upd, _ = ekf_update(mu, P, z, R)
        
        # Mean should move toward observation
        assert mu_upd[0] > mu[0]
        assert mu_upd[1] > mu[1]
    
    def test_covariance_symmetric(self, R):
        """Updated covariance is symmetric."""
        mu = jnp.array([1.0, 2.0, 0.5, 10.0])
        P = jnp.eye(4) * 10.0 + jnp.ones((4, 4)) * 0.1
        P = (P + P.T) / 2  # Ensure symmetric
        z = jnp.array([1.5, 2.5])
        
        _, P_upd = ekf_update(mu, P, z, R)
        
        assert jnp.allclose(P_upd, P_upd.T, atol=1e-10)
    
    def test_joseph_form_stability(self, R):
        """Joseph form maintains positive definiteness."""
        mu = jnp.array([1.0, 2.0, 0.5, 10.0])
        # Small initial covariance
        P = jnp.eye(4) * 0.01
        z = jnp.array([1.0, 2.0])
        
        _, P_upd = ekf_update(mu, P, z, R)
        
        eigenvalues = jnp.linalg.eigvalsh(P_upd)
        assert jnp.all(eigenvalues > -1e-10)  # Allow small numerical errors
