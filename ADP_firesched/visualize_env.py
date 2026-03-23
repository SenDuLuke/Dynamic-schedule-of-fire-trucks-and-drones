"""
visualize_env.py
----------------
Standalone visualization and testing script for FireEnvironment.

Tests:
  1. Random fire seeding and spread dynamics (animated heatmap)
  2. Patrol drone coverage over time
  3. Resource movement traces

Run:
    python visualize_env.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.gridspec as gridspec

from environment import FireEnvironment, FireSpreadModel, CellTerrain, FireStatus
from agents import FireTruck, FireDrone, PatrolDrone
from task_queue import GlobalTaskQueue, Task, ResourceType, compute_priority
from patrol_map import PatrolMap
from patrol_strategy import PatrolStrategy
from simulation import build_exog


# ── Scenario parameters ───────────────────────────────────────────

GRID_ROWS  = 15
GRID_COLS  = 15
DEPOT_POS  = (7, 7)
T_MAX      = 60
SEED_FIRES = [(2, 3), (13, 10), (5, 9)]   # three fires at corners


# ── Build terrain grid ────────────────────────────────────────────

def build_terrains(rows, cols, seed=42):
    rng      = np.random.default_rng(seed)
    terrains = np.empty((rows, cols), dtype=object)
    for r in range(rows):
        for c in range(cols):
            terrains[r, c] = CellTerrain(
                fuel_type   = int(rng.integers(1, 4)),
                slope_deg   = 35.0 if r > 12 else float(rng.uniform(0, 20)),
                temperature = float(rng.uniform(20, 35)),
                wind_speed  = float(rng.uniform(1.5, 2.5)),
                wind_force  = float(rng.uniform(1.5, 2.5)),
            )
    return terrains


def build_env():
    terrains     = build_terrains(GRID_ROWS, GRID_COLS)
    spread_model = FireSpreadModel()
    env = FireEnvironment(
        grid_size     = (GRID_ROWS, GRID_COLS),
        terrains      = terrains,
        depot_pos     = DEPOT_POS,
        spread_model  = spread_model,
        phi_threshold = 1.0,
        dt            = 1.0,
        gamma         = 0.97,
        cost_weights  = {"C1": 1.0, "C2": 0.5, "C4": 0.1, "C5": 0.05},
    )
    return env


# ── Status color map ──────────────────────────────────────────────
# UNKNOWN=0, CLEAR=1, ACTIVE=2, SUPPRESSING=3, EXTINGUISHED=4
STATUS_COLORS = ListedColormap([
    '#2d2d2d',   # UNKNOWN    — dark grey
    '#4caf50',   # CLEAR      — green
    '#ff5722',   # ACTIVE     — deep orange
    '#ff9800',   # SUPPRESSING— amber
    '#607d8b',   # EXTINGUISHED—blue grey
])

STATUS_LABELS = ['Unknown', 'Clear', 'Active', 'Suppressing', 'Extinguished']


def status_to_int(status_array):
    mapping = {
        FireStatus.UNKNOWN     : 0,
        FireStatus.CLEAR       : 1,
        FireStatus.ACTIVE      : 2,
        FireStatus.SUPPRESSING : 3,
        FireStatus.EXTINGUISHED: 4,
    }
    out = np.zeros(status_array.shape, dtype=int)
    for r in range(status_array.shape[0]):
        for c in range(status_array.shape[1]):
            out[r, c] = mapping[status_array[r, c]]
    return out


# ═══════════════════════════════════════════════════════════════════
# Test 1: Fire spread dynamics (no agents, pure environment)
# ═══════════════════════════════════════════════════════════════════

def test_fire_spread():
    """
    Animate fire spread from seeded cells with no suppression.
    Shows: fire status map + fire area heatmap + spread rate map.
    """
    print("=" * 60)
    print("Test 1: Fire Spread Dynamics")
    print("  No agents — pure fire spread from seed cells")
    print("=" * 60)

    env = build_env()
    env.reset()
    env.seed_fires(SEED_FIRES, init_area=2.0)

    rng          = np.random.default_rng(0)
    episode_wind = rng.uniform(1.5, 2.5,
                               size=(GRID_ROWS, GRID_COLS)).astype(np.float32)

    # collect frames
    frames_status = []
    frames_area   = []
    frames_spread = []
    times         = []

    dummy_trucks   = []
    dummy_fd       = []
    dummy_pd       = []
    dummy_tq       = GlobalTaskQueue()

    for step in range(T_MAX):
        frames_status.append(status_to_int(env.fire_status).copy())
        frames_area.append(env.fire_area.copy())
        frames_spread.append(env.spread_rate.copy())
        times.append(env.current_time)

        exog = build_exog(env, rng, episode_wind)
        env.transition(dummy_trucks, dummy_fd, dummy_pd, dummy_tq, exog)

    # ── plot ─────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 5))
    fig.suptitle('Fire Spread Dynamics (No Suppression)', fontsize=13)
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # static risk map background
    im1 = ax1.imshow(frames_status[0], vmin=0, vmax=4,
                     cmap=STATUS_COLORS, origin='upper', animated=True)
    ax1.set_title('Fire Status')
    legend_patches = [Patch(color=STATUS_COLORS(i/4), label=STATUS_LABELS[i])
                      for i in range(5)]
    ax1.legend(handles=legend_patches, loc='upper right',
               fontsize=6, framealpha=0.7)

    im2 = ax2.imshow(frames_area[0], vmin=0,
                     vmax=max(f.max() for f in frames_area) + 1,
                     cmap='YlOrRd', origin='upper', animated=True)
    ax2.set_title('Burned Area (m²)')
    plt.colorbar(im2, ax=ax2, fraction=0.046)

    im3 = ax3.imshow(frames_spread[0], vmin=0,
                     vmax=max(f.max() for f in frames_spread) + 0.1,
                     cmap='Blues', origin='upper', animated=True)
    ax3.set_title('Spread Rate (m²/step)')
    plt.colorbar(im3, ax=ax3, fraction=0.046)

    # mark seed fires and depot
    for ax in [ax1, ax2, ax3]:
        for cell in SEED_FIRES:
            ax.plot(cell[1], cell[0], 'w*', markersize=10)
        ax.plot(DEPOT_POS[1], DEPOT_POS[0], 'ws', markersize=8)

    time_text = ax1.set_title('Fire Status  |  t=0')

    def update(frame):
        im1.set_data(frames_status[frame])
        im2.set_data(frames_area[frame])
        im3.set_data(frames_spread[frame])
        ax1.set_title(f'Fire Status  |  t={times[frame]:.0f}')
        return im1, im2, im3

    ani = animation.FuncAnimation(
        fig, update, frames=len(frames_status),
        interval=150, blit=False, repeat=True
    )
    plt.tight_layout()
    plt.show()
    return ani


# ═══════════════════════════════════════════════════════════════════
# Test 2: Full system — agents + fire dynamics
# ═══════════════════════════════════════════════════════════════════

def test_full_system():
    """
    Animate the full system: fire spread + patrol drones + trucks/drones.
    Shows agent positions, task queue length, and reward over time.
    """
    print("=" * 60)
    print("Test 2: Full System with Agents")
    print("  Fire spread + patrol detection + suppression")
    print("=" * 60)

    from main import build_scenario, N_TRAIN_EPS
    from value_function import LinearVFA

    env, trucks, fd, pd, tq, pm, ps, vfa, disp = build_scenario()

    # try to load trained theta; fall back to zero if not found
    try:
        vfa.load("vfa_theta.npy")
        print("  Loaded trained VFA weights.")
    except FileNotFoundError:
        print("  No trained weights found — using untrained VFA.")

    env.reset()
    env.seed_fires(SEED_FIRES, init_area=2.0)
    tq._heap.clear(); tq._cells.clear()

    # pre-insert known fires
    for cell in SEED_FIRES:
        r, c = cell
        task = Task(
            cell=cell, resource_type=ResourceType.BOTH,
            discovery_time=0.0,
            priority=compute_priority(env.fire_area[r,c],
                                      env.spread_rate[r,c], 0.0, 0.0),
            fire_area=float(env.fire_area[r,c]),
            spread_rate=float(env.spread_rate[r,c]),
        )
        tq.insert_or_update(task)
    for cell in SEED_FIRES:
        pm.fire_prob[cell[0], cell[1]] = 1.0
        pm.t_last[cell[0], cell[1]]    = 0.0

    rng          = np.random.default_rng(1)
    episode_wind = rng.uniform(1.5, 2.5,
                               size=(GRID_ROWS, GRID_COLS)).astype(np.float32)

    # ── run episode and collect frames ────────────────────────────
    frames_status  = []
    frames_area    = []
    truck_pos      = []
    fd_pos         = []
    pd_pos         = []
    queue_sizes    = []
    rewards        = []
    step_times     = []

    cumulative_reward = 0.0

    for step in range(T_MAX):
        if env.is_terminal(T_MAX):
            break

        frames_status.append(status_to_int(env.fire_status).copy())
        frames_area.append(env.fire_area.copy())
        truck_pos.append([t.position for t in trucks])
        fd_pos.append([d.position for d in fd])
        pd_pos.append([p.position for p in pd])
        queue_sizes.append(len(tq))
        step_times.append(env.current_time)

        prev_pt = [t.position for t in trucks]
        prev_pd = [d.position for d in fd]
        prev_pp = [p.position for p in pd]

        ps.select_targets(pd, env.current_time,
                          trucks=trucks, fire_drones=fd)
        exog   = build_exog(env, rng, episode_wind)
        events = ps.step_and_detect(pd, tq, env.current_time,
                                    exog.visibility)

        action = disp.dispatch(trucks, fd, pd, tq)
        disp.execute(action, trucks, fd)

        for t in trucks: t.step()
        for d in fd:     d.step()

        env.transition(trucks, fd, pd, tq, exog)

        r = env.compute_reward(trucks, fd, pd, prev_pt, prev_pd, prev_pp)
        cumulative_reward += r
        rewards.append(cumulative_reward)

    n_frames = len(frames_status)
    print(f"  Episode ran for {n_frames} steps")
    print(f"  Cumulative reward: {cumulative_reward:.3f}")
    ext = int((env.fire_status == FireStatus.EXTINGUISHED).sum())
    print(f"  Cells extinguished: {ext}")

    # ── animate ───────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 9))
    fig.suptitle('Full System: Fire + Agents', fontsize=13)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ax_status = fig.add_subplot(gs[0, 0])
    ax_area   = fig.add_subplot(gs[0, 1])
    ax_prob   = fig.add_subplot(gs[0, 2])
    ax_queue  = fig.add_subplot(gs[1, 0])
    ax_reward = fig.add_subplot(gs[1, 1])
    ax_legend = fig.add_subplot(gs[1, 2])

    # ── fire status panel ─────────────────────────────────────────
    im_status = ax_status.imshow(
        frames_status[0], vmin=0, vmax=4,
        cmap=STATUS_COLORS, origin='upper', animated=True
    )
    ax_status.set_title('Fire Status')
    ax_status.plot(DEPOT_POS[1], DEPOT_POS[0], 'ws', markersize=8,
                   label='Depot')

    # agent scatter plots (updated each frame)
    scat_trucks = ax_status.scatter(
        [p[1] for p in truck_pos[0]],
        [p[0] for p in truck_pos[0]],
        c='cyan', s=80, marker='^', zorder=5, label='Truck'
    )
    scat_fd = ax_status.scatter(
        [p[1] for p in fd_pos[0]],
        [p[0] for p in fd_pos[0]],
        c='yellow', s=80, marker='D', zorder=5, label='FireDrone'
    )
    scat_pd = ax_status.scatter(
        [p[1] for p in pd_pos[0]],
        [p[0] for p in pd_pos[0]],
        c='white', s=60, marker='o', zorder=5, label='PatrolDrone'
    )

    # ── area panel ────────────────────────────────────────────────
    area_max = max(f.max() for f in frames_area) + 1
    im_area  = ax_area.imshow(
        frames_area[0], vmin=0, vmax=area_max,
        cmap='YlOrRd', origin='upper', animated=True
    )
    ax_area.set_title('Burned Area (m²)')
    plt.colorbar(im_area, ax=ax_area, fraction=0.046)

    # ── fire probability panel ────────────────────────────────────
    im_prob = ax_prob.imshow(
        pm.fire_prob, vmin=0, vmax=1,
        cmap='hot', origin='upper', animated=True
    )
    ax_prob.set_title('Fire Probability (patrol map)')
    plt.colorbar(im_prob, ax=ax_prob, fraction=0.046)

    # ── queue size over time ──────────────────────────────────────
    ax_queue.set_xlim(0, n_frames)
    ax_queue.set_ylim(0, max(queue_sizes) + 1)
    ax_queue.set_title('Task Queue Size')
    ax_queue.set_xlabel('Step')
    line_queue, = ax_queue.plot([], [], 'b-', lw=2)
    ax_queue.axhline(0, color='grey', lw=0.5)

    # ── cumulative reward ─────────────────────────────────────────
    ax_reward.set_xlim(0, n_frames)
    rmin = min(rewards) - 1
    ax_reward.set_ylim(rmin, 1)
    ax_reward.set_title('Cumulative Reward')
    ax_reward.set_xlabel('Step')
    line_reward, = ax_reward.plot([], [], 'r-', lw=2)
    ax_reward.axhline(0, color='grey', lw=0.5)

    # ── legend panel ──────────────────────────────────────────────
    ax_legend.axis('off')
    legend_items = [
        Patch(color=STATUS_COLORS(0/4), label='Unknown'),
        Patch(color=STATUS_COLORS(1/4), label='Clear'),
        Patch(color=STATUS_COLORS(2/4), label='Active fire'),
        Patch(color=STATUS_COLORS(3/4), label='Suppressing'),
        Patch(color=STATUS_COLORS(4/4), label='Extinguished'),
        plt.Line2D([0],[0], marker='^', color='w', markerfacecolor='cyan',
                   markersize=10, label='Fire truck'),
        plt.Line2D([0],[0], marker='D', color='w', markerfacecolor='yellow',
                   markersize=9,  label='Fire-fighting drone'),
        plt.Line2D([0],[0], marker='o', color='w', markerfacecolor='white',
                   markersize=9,  label='Patrol drone'),
        plt.Line2D([0],[0], marker='s', color='w', markerfacecolor='white',
                   markersize=9,  label='Depot'),
        plt.Line2D([0],[0], marker='*', color='w', markerfacecolor='white',
                   markersize=12, label='Seed fire'),
    ]
    ax_legend.legend(handles=legend_items, loc='center', fontsize=9,
                     frameon=False)

    # mark seed fires
    for ax in [ax_status, ax_area, ax_prob]:
        for cell in SEED_FIRES:
            ax.plot(cell[1], cell[0], 'w*', markersize=8)
        ax.plot(DEPOT_POS[1], DEPOT_POS[0], 'ws', markersize=7)

    time_text = ax_status.set_title('Fire Status  |  t=0')

    def update(frame):
        im_status.set_data(frames_status[frame])
        im_area.set_data(frames_area[frame])
        ax_status.set_title(f'Fire Status  |  t={step_times[frame]:.0f}')

        # update agent positions
        scat_trucks.set_offsets(
            [[p[1], p[0]] for p in truck_pos[frame]]
        )
        scat_fd.set_offsets(
            [[p[1], p[0]] for p in fd_pos[frame]]
        )
        scat_pd.set_offsets(
            [[p[1], p[0]] for p in pd_pos[frame]]
        )

        # update time-series
        line_queue.set_data(
            range(frame + 1), queue_sizes[:frame + 1]
        )
        line_reward.set_data(
            range(frame + 1), rewards[:frame + 1]
        )
        return im_status, im_area, scat_trucks, scat_fd, scat_pd, \
               line_queue, line_reward

    ani = animation.FuncAnimation(
        fig, update, frames=n_frames,
        interval=200, blit=False, repeat=True
    )
    plt.tight_layout()
    plt.show()
    return ani


# ═══════════════════════════════════════════════════════════════════
# Test 3: Static overview — risk map + terrain
# ═══════════════════════════════════════════════════════════════════

def test_static_overview():
    """
    Static plots: terrain properties and precomputed risk map.
    """
    print("=" * 60)
    print("Test 3: Static Terrain and Risk Map")
    print("=" * 60)

    env = build_env()

    # extract terrain properties
    slope  = np.array([[env.terrains[r,c].slope_deg
                        for c in range(GRID_COLS)]
                       for r in range(GRID_ROWS)])
    temp   = np.array([[env.terrains[r,c].temperature
                        for c in range(GRID_COLS)]
                       for r in range(GRID_ROWS)])
    fuel   = np.array([[env.terrains[r,c].fuel_type
                        for c in range(GRID_COLS)]
                       for r in range(GRID_ROWS)])

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle('Terrain Properties and Risk Map', fontsize=13)

    plots = [
        (slope,        'Slope (°)',       'terrain'),
        (temp,         'Temperature (°C)','hot'),
        (fuel,         'Fuel Type',       'Set1'),
        (env.risk_map, 'Risk Index [0,1]','OrRd'),
    ]
    for ax, (data, title, cmap) in zip(axes, plots):
        im = ax.imshow(data, cmap=cmap, origin='upper')
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046)
        for cell in SEED_FIRES:
            ax.plot(cell[1], cell[0], 'w*', markersize=10)
        ax.plot(DEPOT_POS[1], DEPOT_POS[0], 'ws', markersize=8)

    plt.tight_layout()
    plt.show()


# ── Entry point ───────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nSelect test:")
    print("  1 — Fire spread dynamics (animated, no agents)")
    print("  2 — Full system with agents (animated)")
    print("  3 — Static terrain + risk map")
    print("  all — Run all three\n")

    choice = input("Enter choice [1/2/3/all]: ").strip().lower()

    if choice in ("1", "all"):
        ani1 = test_fire_spread()

    if choice in ("3", "all"):
        test_static_overview()

    if choice in ("2", "all"):
        ani2 = test_full_system()
