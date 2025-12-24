"""Comparison experiment: Naive vs Cloning vs Replay for delayed GNSS.

This experiment demonstrates:
1. Why delay correction matters (Naive vs corrected methods)
2. Computation time comparison (Cloning vs Replay)
3. Nonlinearity handling (Cloning vs Replay under strong turns)
"""

import time
from dataclasses import dataclass

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

import jax.numpy as jnp
from jax import random, block_until_ready

from kalman_filter.models import BicycleParams, bicycle_dynamics, normalize_angle
from kalman_filter.filters.naive import run_naive_filter
from kalman_filter.filters.cloning import run_cloning_filter
from kalman_filter.filters.replay import run_replay_filter_scan


@dataclass
class SimConfig:
    """Simulation configuration."""
    dt: float = 1.0 / 500.0
    duration: float = 30.0
    gnss_period: float = 1.0
    gnss_delay: float = 0.5
    
    L_true: float = 2.5
    m_true: float = 1500.0
    c_true: float = 0.1
    
    # Model parameter errors (estimation uses wrong values)
    L_est: float = 2.3
    m_est: float = 1400.0
    c_est: float = 0.2
    
    # Process noise (for model uncertainty)
    q_pos: float = 0.01
    q_psi: float = 0.001
    q_v: float = 0.01
    
    # Input noise (odometry slip - LARGE = noisy odometry)
    sigma_f: float = 10.0
    sigma_delta: float = 0.05
    
    # GNSS noise (VERY SMALL = trusted, nearly true observation)
    sigma_gnss: float = 0.001  # Nearly perfect observation
    
    # Observation covariance for filter (can be different from actual noise)
    # Set small so filter trusts GNSS strongly
    r_gnss: float = 0.01


def generate_input_trajectory(config: SimConfig):
    """Generate serpentine trajectory on a circular path.
    
    Creates a trajectory that follows a circle while weaving left and right.
    """
    n_steps = int(config.duration / config.dt)
    t = jnp.arange(n_steps) * config.dt
    T = config.duration
    
    # Constant moderate force (accelerate then maintain)
    f_base = jnp.where(t < 3.0, 1500.0, 400.0)
    
    # Base circular motion: constant steering to complete ~1 loop
    delta_circle = 0.06
    
    # Aggressive serpentine oscillation (bosozoku style!)
    n_waves = 6  # longer period weaving
    omega = n_waves * 2.0 * jnp.pi / T
    delta_serpentine = 0.35 * jnp.sin(omega * t)  # very large amplitude
    
    # Combined steering: circle + aggressive serpentine
    delta_base = delta_circle + delta_serpentine
    
    return jnp.stack([f_base, delta_base], axis=1)


def simulate_true_trajectory(config: SimConfig, u_base: jnp.ndarray, key):
    """Simulate true trajectory."""
    params_true = BicycleParams(L=config.L_true, m=config.m_true, c=config.c_true)
    n_steps = u_base.shape[0]
    
    key, k1, k2 = random.split(key, 3)
    noise_f = random.normal(k1, (n_steps,)) * config.sigma_f
    noise_delta = random.normal(k2, (n_steps,)) * config.sigma_delta
    u_noisy = u_base + jnp.stack([noise_f, noise_delta], axis=1)
    
    x = jnp.array([0.0, 0.0, 0.0, 0.0])
    trajectory = [x]
    
    for i in range(n_steps):
        x = bicycle_dynamics(x, u_noisy[i], params_true, config.dt)
        x = x.at[2].set(normalize_angle(x[2]))
        trajectory.append(x)
    
    return jnp.stack(trajectory), u_noisy


def prepare_gnss_data(config: SimConfig, true_trajectory: jnp.ndarray, key):
    """Prepare GNSS observation arrays."""
    n_steps = true_trajectory.shape[0] - 1
    gnss_period_steps = int(config.gnss_period / config.dt)
    delay_steps = int(config.gnss_delay / config.dt)
    
    # Create masks
    has_gnss = jnp.zeros(n_steps, dtype=bool)
    should_clone = jnp.zeros(n_steps, dtype=bool)
    z_all = jnp.zeros((n_steps, 2))
    
    key, subkey = random.split(key)
    
    obs_steps = []
    arrival_steps = []
    
    for obs_step in range(0, n_steps, gnss_period_steps):
        arrival_step = obs_step + delay_steps
        if arrival_step < n_steps:
            obs_steps.append(obs_step)
            arrival_steps.append(arrival_step)
    
    n_obs = len(obs_steps)
    noise = random.normal(subkey, (n_obs, 2)) * config.sigma_gnss
    
    for i, (obs_step, arrival_step) in enumerate(zip(obs_steps, arrival_steps)):
        true_pos = true_trajectory[obs_step, :2]
        z = true_pos + noise[i]
        z_all = z_all.at[arrival_step].set(z)
        has_gnss = has_gnss.at[arrival_step].set(True)
        should_clone = should_clone.at[obs_step].set(True)
    
    return z_all, has_gnss, should_clone, jnp.array(arrival_steps), delay_steps


def compute_rmse(estimates: jnp.ndarray, true_trajectory: jnp.ndarray):
    """Compute RMSE."""
    errors = estimates - true_trajectory
    errors = errors.at[:, 2].set(
        jnp.arctan2(jnp.sin(errors[:, 2]), jnp.cos(errors[:, 2]))
    )
    return jnp.sqrt(jnp.mean(errors**2, axis=0))


def plot_results(config, true_traj, naive_est, cloning_est, replay_est,
                 u_all, z_all, has_gnss):
    """Plot comparison results as two separate figures for README."""
    n_states = true_traj.shape[0]
    n_inputs = u_all.shape[0]
    t_states = jnp.arange(n_states) * config.dt
    t_inputs = jnp.arange(n_inputs) * config.dt
    
    # Get GNSS observation times and values
    gnss_arrival_times = t_inputs[has_gnss]
    gnss_obs = z_all[has_gnss]
    
    # ========== Figure 1: XY Trajectory ==========
    fig1, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    ax.plot(true_traj[:, 0], true_traj[:, 1], 'k-', label='True', linewidth=2.5)
    ax.plot(naive_est[:, 0], naive_est[:, 1], 'g-', label='Naive (no delay corr.)', 
            alpha=0.7, linewidth=1.5)
    ax.plot(cloning_est[:, 0], cloning_est[:, 1], 'b-', label='Cloning', 
            alpha=0.8, linewidth=1.5)
    ax.plot(replay_est[:, 0], replay_est[:, 1], 'r--', label='Replay', 
            alpha=0.8, linewidth=1.5)
    
    # GNSS observations
    ax.scatter(gnss_obs[:, 0], gnss_obs[:, 1], c='m', marker='o', s=80, 
               label='GNSS obs', zorder=5, edgecolors='white', linewidths=1)
    
    # Mark start and end
    ax.scatter([0], [0], c='lime', marker='s', s=150, label='Start', zorder=6, edgecolors='black')
    ax.scatter([true_traj[-1, 0]], [true_traj[-1, 1]], c='red', marker='*', s=200, 
               label='End', zorder=6, edgecolors='black')
    
    ax.set_xlabel('X [m]', fontsize=12)
    ax.set_ylabel('Y [m]', fontsize=12)
    ax.set_title('Trajectory Comparison (XY Plane)', fontsize=14)
    ax.legend(loc='upper left', fontsize=10)
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('trajectory_xy.png', dpi=150)
    plt.close()
    
    # ========== Figure 2: Time Series ==========
    fig2, axes = plt.subplots(6, 1, figsize=(14, 14), sharex=True)
    
    # Row 0: X position vs time
    ax = axes[0]
    ax.plot(t_states, true_traj[:, 0], 'k-', label='True', linewidth=2)
    ax.plot(t_states, naive_est[:, 0], 'g-', label='Naive', alpha=0.7, linewidth=1)
    ax.plot(t_states, cloning_est[:, 0], 'b-', label='Cloning', alpha=0.8, linewidth=1)
    ax.plot(t_states, replay_est[:, 0], 'r--', label='Replay', alpha=0.8, linewidth=1)
    ax.scatter(gnss_arrival_times, gnss_obs[:, 0], c='m', marker='x', s=40, 
               label='GNSS', zorder=5)
    ax.set_ylabel('X [m]')
    ax.set_title('State Estimates vs True Values (Time Series)')
    ax.legend(loc='upper right', ncol=5, fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Row 1: Y position vs time
    ax = axes[1]
    ax.plot(t_states, true_traj[:, 1], 'k-', label='True', linewidth=2)
    ax.plot(t_states, naive_est[:, 1], 'g-', label='Naive', alpha=0.7, linewidth=1)
    ax.plot(t_states, cloning_est[:, 1], 'b-', label='Cloning', alpha=0.8, linewidth=1)
    ax.plot(t_states, replay_est[:, 1], 'r--', label='Replay', alpha=0.8, linewidth=1)
    ax.scatter(gnss_arrival_times, gnss_obs[:, 1], c='m', marker='x', s=40, zorder=5)
    ax.set_ylabel('Y [m]')
    ax.grid(True, alpha=0.3)
    
    # Row 2: Heading (psi) vs time
    ax = axes[2]
    ax.plot(t_states, jnp.rad2deg(true_traj[:, 2]), 'k-', label='True', linewidth=2)
    ax.plot(t_states, jnp.rad2deg(naive_est[:, 2]), 'g-', label='Naive', alpha=0.7, linewidth=1)
    ax.plot(t_states, jnp.rad2deg(cloning_est[:, 2]), 'b-', label='Cloning', alpha=0.8, linewidth=1)
    ax.plot(t_states, jnp.rad2deg(replay_est[:, 2]), 'r--', label='Replay', alpha=0.8, linewidth=1)
    ax.set_ylabel('Heading [deg]')
    ax.grid(True, alpha=0.3)
    
    # Row 3: Velocity vs time
    ax = axes[3]
    ax.plot(t_states, true_traj[:, 3], 'k-', label='True', linewidth=2)
    ax.plot(t_states, naive_est[:, 3], 'g-', label='Naive', alpha=0.7, linewidth=1)
    ax.plot(t_states, cloning_est[:, 3], 'b-', label='Cloning', alpha=0.8, linewidth=1)
    ax.plot(t_states, replay_est[:, 3], 'r--', label='Replay', alpha=0.8, linewidth=1)
    ax.set_ylabel('Velocity [m/s]')
    ax.grid(True, alpha=0.3)
    
    # Row 4: Control input - Force
    ax = axes[4]
    ax.plot(t_inputs, u_all[:, 0], 'c-', linewidth=1)
    ax.set_ylabel('Force [N]')
    ax.grid(True, alpha=0.3)
    for gt in gnss_arrival_times:
        ax.axvline(x=float(gt), color='m', linestyle=':', alpha=0.3)
    
    # Row 5: Control input - Steering angle
    ax = axes[5]
    ax.plot(t_inputs, jnp.rad2deg(u_all[:, 1]), 'c-', linewidth=1)
    ax.set_ylabel('Steering [deg]')
    ax.set_xlabel('Time [s]')
    ax.grid(True, alpha=0.3)
    for gt in gnss_arrival_times:
        ax.axvline(x=float(gt), color='m', linestyle=':', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('timeseries.png', dpi=150)
    plt.close()
    
    print("  Saved: trajectory_xy.png, timeseries.png")


def main():
    """Run comparison experiment."""
    print("=" * 70)
    print("Delayed GNSS Filter Comparison: Naive vs Cloning vs Replay")
    print("=" * 70)
    
    config = SimConfig()
    key = random.PRNGKey(42)
    
    n_steps = int(config.duration / config.dt)
    delay_steps = int(config.gnss_delay / config.dt)
    buffer_size = delay_steps + 100
    
    print("\nConfiguration:")
    print(f"  Duration: {config.duration}s at {1/config.dt:.0f}Hz = {n_steps} steps")
    print(f"  GNSS: {1/config.gnss_period:.0f}Hz with {config.gnss_delay}s delay = {delay_steps} steps")
    print(f"  GNSS actual noise: σ = {config.sigma_gnss}m (very small = nearly true)")
    print(f"  GNSS filter R: σ = {config.r_gnss}m (small = filter trusts GNSS)")
    print(f"  Odometry noise: σ_f = {config.sigma_f}N, σ_δ = {config.sigma_delta}rad (LARGE = noisy)")
    print(f"  Model error: L={100*(config.L_est/config.L_true-1):+.1f}%, "
          f"m={100*(config.m_est/config.m_true-1):+.1f}%, "
          f"c={100*(config.c_est/config.c_true-1):+.1f}%")
    
    # Generate data
    print("\nGenerating trajectory...")
    u_base = generate_input_trajectory(config)
    
    key, subkey = random.split(key)
    true_traj, _ = simulate_true_trajectory(config, u_base, subkey)
    
    key, subkey = random.split(key)
    z_all, has_gnss, should_clone, gnss_arrival_steps, _ = prepare_gnss_data(
        config, true_traj, subkey
    )
    
    n_gnss = int(jnp.sum(has_gnss))
    print(f"  {n_steps} steps, {n_gnss} GNSS observations")
    
    # Setup filter parameters
    mu0 = jnp.array([0.0, 0.0, 0.0, 0.0])
    P0 = jnp.diag(jnp.array([1.0, 1.0, 0.1, 1.0]))
    Q = jnp.diag(jnp.array([config.q_pos, config.q_pos, config.q_psi, config.q_v]))
    Sigma_u = jnp.diag(jnp.array([config.sigma_f**2, config.sigma_delta**2]))
    R = jnp.diag(jnp.array([config.r_gnss**2, config.r_gnss**2]))  # Small = trust GNSS
    params_tuple = (config.L_est, config.m_est, config.c_est, config.dt)
    
    # ========== NAIVE FILTER (no delay correction) ==========
    print("\n" + "-" * 40)
    print("Running Naive filter (no delay correction)...")
    
    # Warmup JIT with SAME SHAPE as actual run (to exclude JIT compilation time)
    print("  Warming up JIT (same shape as actual run)...")
    warmup_mu, _ = run_naive_filter(
        mu0, P0, u_base, z_all, has_gnss,
        Q, Sigma_u, R, params_tuple
    )
    block_until_ready(warmup_mu)
    
    print("  Running timed simulation (JIT pre-compiled)...")
    start_time = time.perf_counter()
    naive_mu, naive_P = run_naive_filter(
        mu0, P0, u_base, z_all, has_gnss,
        Q, Sigma_u, R, params_tuple
    )
    block_until_ready(naive_mu)
    naive_time = time.perf_counter() - start_time
    
    naive_rmse = compute_rmse(naive_mu, true_traj)
    print(f"  Time: {naive_time:.3f}s")
    print(f"  RMSE pos: {float(jnp.sqrt(naive_rmse[0]**2 + naive_rmse[1]**2)):.4f}m")
    
    # ========== CLONING FILTER ==========
    print("\n" + "-" * 40)
    print("Running Cloning filter (delay corrected)...")
    
    # Warmup JIT with SAME SHAPE
    print("  Warming up JIT (same shape as actual run)...")
    warmup_mu, _ = run_cloning_filter(
        mu0, P0, u_base, z_all, has_gnss, should_clone,
        Q, Sigma_u, R, params_tuple
    )
    block_until_ready(warmup_mu)
    
    print("  Running timed simulation (JIT pre-compiled)...")
    start_time = time.perf_counter()
    cloning_mu, cloning_P = run_cloning_filter(
        mu0, P0, u_base, z_all, has_gnss, should_clone,
        Q, Sigma_u, R, params_tuple
    )
    block_until_ready(cloning_mu)
    cloning_time = time.perf_counter() - start_time
    
    cloning_rmse = compute_rmse(cloning_mu, true_traj)
    print(f"  Time: {cloning_time:.3f}s")
    print(f"  RMSE pos: {float(jnp.sqrt(cloning_rmse[0]**2 + cloning_rmse[1]**2)):.4f}m")
    
    # ========== REPLAY FILTER ==========
    # Uses lax.scan for prediction segments between GNSS updates.
    # This is the optimized implementation for fair algorithm comparison.
    print("\n" + "-" * 40)
    print("Running Replay filter (delay corrected)...")
    print("  Note: Uses lax.scan for prediction segments (optimized)")
    
    # Warmup JIT with SAME SHAPE
    print("  Warming up JIT (same shape as actual run)...")
    warmup_mu, _ = run_replay_filter_scan(
        mu0, P0, u_base, z_all, gnss_arrival_steps,
        Q, Sigma_u, R, params_tuple, delay_steps, buffer_size
    )
    block_until_ready(warmup_mu)
    
    print("  Running timed simulation (JIT pre-compiled)...")
    start_time = time.perf_counter()
    replay_mu, replay_P = run_replay_filter_scan(
        mu0, P0, u_base, z_all, gnss_arrival_steps,
        Q, Sigma_u, R, params_tuple, delay_steps, buffer_size
    )
    block_until_ready(replay_mu)
    replay_time = time.perf_counter() - start_time
    
    replay_rmse = compute_rmse(replay_mu, true_traj)
    print(f"  Time: {replay_time:.3f}s")
    print(f"  RMSE pos: {float(jnp.sqrt(replay_rmse[0]**2 + replay_rmse[1]**2)):.4f}m")
    
    # ========== RESULTS ==========
    print("\n" + "=" * 70)
    print("Results Summary")
    print("=" * 70)
    print(f"\n{'Metric':<25} {'Naive':>12} {'Cloning':>12} {'Replay':>12}")
    print("-" * 65)
    
    naive_pos = float(jnp.sqrt(naive_rmse[0]**2 + naive_rmse[1]**2))
    cloning_pos = float(jnp.sqrt(cloning_rmse[0]**2 + cloning_rmse[1]**2))
    replay_pos = float(jnp.sqrt(replay_rmse[0]**2 + replay_rmse[1]**2))
    
    print(f"{'RMSE Position [m]':<25} {naive_pos:>12.4f} {cloning_pos:>12.4f} {replay_pos:>12.4f}")
    print(f"{'RMSE Heading [deg]':<25} "
          f"{float(jnp.rad2deg(naive_rmse[2])):>12.4f} "
          f"{float(jnp.rad2deg(cloning_rmse[2])):>12.4f} "
          f"{float(jnp.rad2deg(replay_rmse[2])):>12.4f}")
    print(f"{'RMSE Velocity [m/s]':<25} "
          f"{float(naive_rmse[3]):>12.4f} "
          f"{float(cloning_rmse[3]):>12.4f} "
          f"{float(replay_rmse[3]):>12.4f}")
    print(f"{'Computation Time [s]':<25} "
          f"{naive_time:>12.4f} "
          f"{cloning_time:>12.4f} "
          f"{replay_time:>12.4f}")
    
    print("\n" + "-" * 65)
    print("Key Observations:")
    print(f"  1. Delay correction improves position RMSE by {100*(1-cloning_pos/naive_pos):.1f}% (Naive→Cloning)")
    print(f"  2. Cloning is {replay_time/cloning_time:.1f}x faster than Replay")
    print(f"  3. Replay vs Cloning position diff: {abs(replay_pos-cloning_pos)*100:.2f}cm (nonlinearity effect)")
    
    # Plot
    print("\nGenerating plots...")
    plot_results(config, true_traj, naive_mu, cloning_mu, replay_mu,
                 u_base, z_all, has_gnss)
    
    print("\nDone! Results saved to comparison_results.png")


if __name__ == "__main__":
    main()
