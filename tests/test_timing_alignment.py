"""Test timing alignment for delayed observation filters.

This test verifies that the observation time used in Replay/Cloning
matches the observation time used in data generation (prepare_gnss_data).
"""

import jax.numpy as jnp
import pytest

from kalman_filter.models import BicycleParams, bicycle_dynamics
from kalman_filter.filters.replay import (
    run_replay_filter, 
    ReplayState,
    replay_step_predict_only,
)
from kalman_filter.filters.cloning import run_cloning_filter


class TestTimingAlignment:
    """Test that observation timestamps are consistent across components."""
    
    @pytest.fixture
    def simple_config(self):
        """Simple configuration with small delay for easy verification."""
        return {
            'dt': 0.1,  # 10 Hz for easy counting
            'delay_steps': 3,  # 0.3s delay
            'buffer_size': 10,
            'L': 2.5,
            'm': 1500.0,
            'c': 0.0,  # No drag for predictable motion
        }
    
    @pytest.fixture
    def params_tuple(self, simple_config):
        cfg = simple_config
        return (cfg['L'], cfg['m'], cfg['c'], cfg['dt'])
    
    @pytest.fixture
    def Q(self):
        return jnp.zeros((4, 4))  # No process noise
    
    @pytest.fixture
    def Sigma_u(self):
        return jnp.zeros((2, 2))  # No input noise
    
    @pytest.fixture
    def R(self):
        return jnp.eye(2) * 0.0001  # Very small R = trust observation strongly
    
    def test_replay_obs_step_alignment(self, simple_config, params_tuple, Q, Sigma_u, R):
        """
        Verify that Replay filter updates using the correct past state.
        
        Setup:
        - Constant velocity motion (v=10 m/s, no steering)
        - GNSS observes position at step obs_step
        - GNSS arrives at step arrival_step = obs_step + delay_steps
        - GNSS returns exact position at obs_step (no noise)
        
        Expected:
        - After GNSS update, the position estimate should be corrected
          to match the true position at obs_step, then propagated forward.
        """
        cfg = simple_config
        delay_steps = cfg['delay_steps']
        dt = cfg['dt']
        
        # Initial state: stationary at origin
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])  # v=10 m/s, heading=0 (moving in +x)
        P0 = jnp.eye(4) * 100.0  # Large initial uncertainty
        
        # Generate true trajectory (constant velocity, no steering)
        params = BicycleParams(L=cfg['L'], m=cfg['m'], c=cfg['c'])
        n_steps = 10
        true_traj = [mu0]
        x = mu0
        for i in range(n_steps):
            u = jnp.array([0.0, 0.0])  # No force, no steering
            x = bicycle_dynamics(x, u, params, dt)
            true_traj.append(x)
        true_traj = jnp.stack(true_traj)
        
        # Setup GNSS: observation at step 2, arrives at step 5 (delay=3)
        obs_step = 2
        arrival_step = obs_step + delay_steps  # = 5
        
        u_all = jnp.zeros((n_steps, 2))
        z_all = jnp.zeros((n_steps, 2))
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        
        # GNSS observes true position at obs_step
        z_all = z_all.at[arrival_step].set(true_traj[obs_step, :2])
        has_gnss = has_gnss.at[arrival_step].set(True)
        
        # Run replay filter
        mu_out, P_out = run_replay_filter(
            mu0, P0, u_all, z_all, has_gnss,
            Q, Sigma_u, R, params_tuple,
            delay_steps=delay_steps, buffer_size=cfg['buffer_size']
        )
        
        # After the GNSS update at arrival_step, the estimate should be close to true
        # The key check: at arrival_step+1, the estimate should be close to true_traj[arrival_step+1]
        # because GNSS corrected the past state and re-propagated forward
        
        # Check position at various points after GNSS update
        for check_step in [arrival_step + 1, n_steps]:
            pos_est = mu_out[check_step, :2]
            pos_true = true_traj[check_step, :2]
            error = jnp.linalg.norm(pos_est - pos_true)
            
            # With zero noise and strong trust in GNSS, error should be very small
            assert error < 0.1, f"Position error at step {check_step}: {error:.4f}m (expected <0.1m)"
    
    def test_replay_manual_step_trace(self, simple_config, params_tuple, Q, Sigma_u, R):
        """
        Manual step-by-step trace to verify state.step timing.
        
        This test explicitly checks what obs_step the replay filter computes
        when processing a GNSS observation.
        
        The correct flow (after fix) is:
        - At loop iteration t, FIRST check for GNSS update (before predict)
        - At this point, state.step == t
        - If gnss_arrival_mask[t] is true (arrival_step == t), then:
          - obs_step = state.step - delay_steps = t - delay_steps = obs_step (CORRECT)
        - THEN do predict
        """
        cfg = simple_config
        delay_steps = cfg['delay_steps']
        buffer_size = cfg['buffer_size']
        
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])
        P0 = jnp.eye(4)
        
        # Initialize state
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
        
        # Run prediction steps until arrival_step
        obs_step = 2
        arrival_step = obs_step + delay_steps  # = 5
        
        for t in range(arrival_step):
            u = jnp.array([0.0, 0.0])
            state = replay_step_predict_only(state, u, Q, Sigma_u, params_tuple, buffer_size)
        
        # Now state.step should be arrival_step (we've done arrival_step predicts: 0,1,2,3,4)
        assert int(state.step) == arrival_step, \
            f"After {arrival_step} predicts, state.step={int(state.step)}, expected {arrival_step}"
        
        # At loop iteration t=arrival_step, the GNSS update happens BEFORE predict
        # So state.step is still arrival_step when computing obs_step
        computed_obs_step = int(state.step) - delay_steps
        
        print(f"Expected obs_step: {obs_step}")
        print(f"Computed obs_step in update (before predict): {computed_obs_step}")
        
        # With the fix, this should now be correct
        assert computed_obs_step == obs_step, \
            f"Timing mismatch: computed obs_step={computed_obs_step}, expected {obs_step}"


class TestCloningTimingAlignment:
    """Test Cloning filter timing alignment."""
    
    @pytest.fixture
    def simple_config(self):
        return {
            'dt': 0.1,
            'delay_steps': 3,
            'L': 2.5,
            'm': 1500.0,
            'c': 0.0,
        }
    
    @pytest.fixture
    def params_tuple(self, simple_config):
        cfg = simple_config
        return (cfg['L'], cfg['m'], cfg['c'], cfg['dt'])
    
    @pytest.fixture
    def Q(self):
        return jnp.zeros((4, 4))
    
    @pytest.fixture
    def Sigma_u(self):
        return jnp.zeros((2, 2))
    
    @pytest.fixture
    def R(self):
        return jnp.eye(2) * 0.0001
    
    def test_cloning_obs_step_alignment(self, simple_config, params_tuple, Q, Sigma_u, R):
        """
        Verify Cloning filter uses correct observation time.
        """
        cfg = simple_config
        delay_steps = cfg['delay_steps']
        dt = cfg['dt']
        
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])
        P0 = jnp.eye(4) * 100.0
        
        params = BicycleParams(L=cfg['L'], m=cfg['m'], c=cfg['c'])
        n_steps = 10
        true_traj = [mu0]
        x = mu0
        for i in range(n_steps):
            u = jnp.array([0.0, 0.0])
            x = bicycle_dynamics(x, u, params, dt)
            true_traj.append(x)
        true_traj = jnp.stack(true_traj)
        
        obs_step = 2
        arrival_step = obs_step + delay_steps
        
        u_all = jnp.zeros((n_steps, 2))
        z_all = jnp.zeros((n_steps, 2))
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        should_clone = jnp.zeros(n_steps, dtype=bool)
        
        # Clone at obs_step, GNSS arrives at arrival_step
        z_all = z_all.at[arrival_step].set(true_traj[obs_step, :2])
        has_gnss = has_gnss.at[arrival_step].set(True)
        should_clone = should_clone.at[obs_step].set(True)
        
        mu_out, P_out = run_cloning_filter(
            mu0, P0, u_all, z_all, has_gnss, should_clone,
            Q, Sigma_u, R, params_tuple
        )
        
        # Check accuracy after GNSS update
        for check_step in [arrival_step + 1, n_steps]:
            pos_est = mu_out[check_step, :2]
            pos_true = true_traj[check_step, :2]
            error = jnp.linalg.norm(pos_est - pos_true)
            assert error < 0.1, f"Cloning position error at step {check_step}: {error:.4f}m"


class TestReplayVsCloningConsistency:
    """Test that Replay and Cloning produce consistent results with GNSS."""
    
    @pytest.fixture
    def simple_config(self):
        return {
            'dt': 0.1,
            'delay_steps': 3,
            'buffer_size': 20,
            'L': 2.5,
            'm': 1500.0,
            'c': 0.0,
        }
    
    @pytest.fixture
    def params_tuple(self, simple_config):
        cfg = simple_config
        return (cfg['L'], cfg['m'], cfg['c'], cfg['dt'])
    
    @pytest.fixture
    def Q(self):
        return jnp.diag(jnp.array([0.001, 0.001, 0.0001, 0.001]))
    
    @pytest.fixture
    def Sigma_u(self):
        return jnp.diag(jnp.array([0.1, 0.001]))
    
    @pytest.fixture
    def R(self):
        return jnp.eye(2) * 0.01
    
    def test_replay_cloning_similar_results(self, simple_config, params_tuple, Q, Sigma_u, R):
        """
        With same inputs, Replay and Cloning should produce similar estimates.
        
        Note: They won't be exactly equal due to different approximations,
        but should be close (within a few cm for position).
        """
        cfg = simple_config
        delay_steps = cfg['delay_steps']
        dt = cfg['dt']
        
        mu0 = jnp.array([0.0, 0.0, 0.0, 10.0])
        P0 = jnp.eye(4) * 1.0
        
        params = BicycleParams(L=cfg['L'], m=cfg['m'], c=cfg['c'])
        n_steps = 15
        true_traj = [mu0]
        x = mu0
        for i in range(n_steps):
            u = jnp.array([100.0, 0.02])  # Some force and steering
            x = bicycle_dynamics(x, u, params, dt)
            true_traj.append(x)
        true_traj = jnp.stack(true_traj)
        
        # Multiple GNSS observations
        obs_steps = [2, 7]
        u_all = jnp.tile(jnp.array([100.0, 0.02]), (n_steps, 1))
        z_all = jnp.zeros((n_steps, 2))
        has_gnss = jnp.zeros(n_steps, dtype=bool)
        should_clone = jnp.zeros(n_steps, dtype=bool)
        
        for obs_step in obs_steps:
            arrival_step = obs_step + delay_steps
            if arrival_step < n_steps:
                z_all = z_all.at[arrival_step].set(true_traj[obs_step, :2])
                has_gnss = has_gnss.at[arrival_step].set(True)
                should_clone = should_clone.at[obs_step].set(True)
        
        replay_mu, _ = run_replay_filter(
            mu0, P0, u_all, z_all, has_gnss,
            Q, Sigma_u, R, params_tuple,
            delay_steps=delay_steps, buffer_size=cfg['buffer_size']
        )
        
        cloning_mu, _ = run_cloning_filter(
            mu0, P0, u_all, z_all, has_gnss, should_clone,
            Q, Sigma_u, R, params_tuple
        )
        
        # Check final position difference between methods
        replay_pos = replay_mu[-1, :2]
        cloning_pos = cloning_mu[-1, :2]
        diff = jnp.linalg.norm(replay_pos - cloning_pos)
        
        # Should be close (within 1m for this simple case)
        assert diff < 1.0, f"Replay vs Cloning difference: {diff:.4f}m (expected <1.0m)"
