"""Tests for replay and cloning filters."""

import jax.numpy as jnp
import pytest

from kalman_filter.filters.replay import run_replay_filter
from kalman_filter.filters.cloning import run_cloning_filter


class TestReplayFilter:
    @pytest.fixture
    def dt(self):
        return 1.0 / 500.0
    
    @pytest.fixture
    def Q(self):
        return jnp.diag(jnp.array([0.01, 0.01, 0.001, 0.01]))
    
    @pytest.fixture
    def Sigma_u(self):
        return jnp.diag(jnp.array([10.0, 0.01]))
    
    @pytest.fixture
    def R(self):
        return jnp.diag(jnp.array([1.0, 1.0]))
    
    @pytest.fixture
    def params_tuple(self, dt):
        return (2.5, 1500.0, 0.1, dt)  # L, m, c, dt
    
    def test_output_shapes(self, Q, Sigma_u, R, params_tuple):
        """Filter returns correct shapes."""
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])
        P0 = jnp.eye(4)
        
        n_steps = 100
        u_all = jnp.zeros((n_steps, 2))
        z_all = jnp.zeros((n_steps, 2))
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        
        mu_out, P_out = run_replay_filter(
            mu0, P0, u_all, z_all, has_gnss,
            Q, Sigma_u, R, params_tuple,
            delay_steps=50, buffer_size=100
        )
        
        assert mu_out.shape == (n_steps + 1, 4)
        assert P_out.shape == (n_steps + 1, 4, 4)
    
    def test_motion_prediction(self, Q, Sigma_u, R, params_tuple):
        """Filter correctly predicts motion."""
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])  # Moving at 10 m/s
        P0 = jnp.eye(4) * 0.1
        
        n_steps = 500  # 1 second
        u_all = jnp.zeros((n_steps, 2))  # No force, no steering
        z_all = jnp.zeros((n_steps, 2))
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        
        mu_out, _ = run_replay_filter(
            mu0, P0, u_all, z_all, has_gnss,
            Q, Sigma_u, R, params_tuple,
            delay_steps=50, buffer_size=100
        )
        
        # After 1 second at ~10 m/s, x should have increased significantly
        assert mu_out[-1, 0] > 5.0
    
    def test_gnss_reduces_uncertainty(self, Q, Sigma_u, R, params_tuple):
        """GNSS update reduces position uncertainty."""
        mu0 = jnp.array([0.0, 0.0, 0.0, 0.0])
        P0 = jnp.eye(4) * 10.0
        
        delay_steps = 50
        n_steps = 100
        u_all = jnp.zeros((n_steps, 2))
        z_all = jnp.zeros((n_steps, 2))
        
        # GNSS arrives at step 60 (observed at step 10)
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        has_gnss = has_gnss.at[delay_steps + 10].set(True)
        
        _, P_out = run_replay_filter(
            mu0, P0, u_all, z_all, has_gnss,
            Q, Sigma_u, R, params_tuple,
            delay_steps=delay_steps, buffer_size=100
        )
        
        # Uncertainty should decrease after GNSS update
        assert P_out[-1, 0, 0] < P0[0, 0]


class TestCloningFilter:
    @pytest.fixture
    def dt(self):
        return 1.0 / 500.0
    
    @pytest.fixture
    def Q(self):
        return jnp.diag(jnp.array([0.01, 0.01, 0.001, 0.01]))
    
    @pytest.fixture
    def Sigma_u(self):
        return jnp.diag(jnp.array([10.0, 0.01]))
    
    @pytest.fixture
    def R(self):
        return jnp.diag(jnp.array([1.0, 1.0]))
    
    @pytest.fixture
    def params_tuple(self, dt):
        return (2.5, 1500.0, 0.1, dt)
    
    def test_output_shapes(self, Q, Sigma_u, R, params_tuple):
        """Filter returns correct shapes."""
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])
        P0 = jnp.eye(4)
        
        n_steps = 100
        u_all = jnp.zeros((n_steps, 2))
        z_all = jnp.zeros((n_steps, 2))
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        should_clone = jnp.zeros(n_steps, dtype=bool)
        
        mu_out, P_out = run_cloning_filter(
            mu0, P0, u_all, z_all, has_gnss, should_clone,
            Q, Sigma_u, R, params_tuple
        )
        
        assert mu_out.shape == (n_steps + 1, 4)
        assert P_out.shape == (n_steps + 1, 4, 4)
    
    def test_motion_prediction(self, Q, Sigma_u, R, params_tuple):
        """Filter correctly predicts motion."""
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])
        P0 = jnp.eye(4) * 0.1
        
        n_steps = 500
        u_all = jnp.zeros((n_steps, 2))
        z_all = jnp.zeros((n_steps, 2))
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        should_clone = jnp.zeros(n_steps, dtype=bool)
        
        mu_out, _ = run_cloning_filter(
            mu0, P0, u_all, z_all, has_gnss, should_clone,
            Q, Sigma_u, R, params_tuple
        )
        
        assert mu_out[-1, 0] > 5.0
    
    def test_gnss_reduces_uncertainty(self, Q, Sigma_u, R, params_tuple):
        """GNSS update reduces position uncertainty."""
        mu0 = jnp.array([0.0, 0.0, 0.0, 0.0])
        P0 = jnp.eye(4) * 10.0
        
        delay_steps = 50
        n_steps = 100
        u_all = jnp.zeros((n_steps, 2))
        z_all = jnp.zeros((n_steps, 2))
        
        # Clone at step 10, GNSS arrives at step 60
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        has_gnss = has_gnss.at[delay_steps + 10].set(True)
        should_clone = jnp.zeros(n_steps, dtype=bool)
        should_clone = should_clone.at[10].set(True)
        
        _, P_out = run_cloning_filter(
            mu0, P0, u_all, z_all, has_gnss, should_clone,
            Q, Sigma_u, R, params_tuple
        )
        
        assert P_out[-1, 0, 0] < P0[0, 0]


class TestFilterConsistency:
    """Test that both filters produce similar results."""
    
    @pytest.fixture
    def dt(self):
        return 1.0 / 500.0
    
    @pytest.fixture
    def Q(self):
        return jnp.diag(jnp.array([0.001, 0.001, 0.0001, 0.001]))
    
    @pytest.fixture
    def Sigma_u(self):
        return jnp.diag(jnp.array([1.0, 0.001]))
    
    @pytest.fixture
    def R(self):
        return jnp.diag(jnp.array([0.5, 0.5]))
    
    @pytest.fixture
    def params_tuple(self, dt):
        return (2.5, 1500.0, 0.1, dt)
    
    def test_prediction_only_equivalent(self, Q, Sigma_u, R, params_tuple):
        """Without GNSS, both filters should give same prediction."""
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])
        P0 = jnp.eye(4) * 1.0
        
        n_steps = 100
        u_all = jnp.tile(jnp.array([100.0, 0.05]), (n_steps, 1))
        z_all = jnp.zeros((n_steps, 2))
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        should_clone = jnp.zeros(n_steps, dtype=bool)
        
        replay_mu, _ = run_replay_filter(
            mu0, P0, u_all, z_all, has_gnss,
            Q, Sigma_u, R, params_tuple,
            delay_steps=50, buffer_size=100
        )
        
        cloning_mu, _ = run_cloning_filter(
            mu0, P0, u_all, z_all, has_gnss, should_clone,
            Q, Sigma_u, R, params_tuple
        )
        
        assert jnp.allclose(replay_mu, cloning_mu, atol=1e-5)
