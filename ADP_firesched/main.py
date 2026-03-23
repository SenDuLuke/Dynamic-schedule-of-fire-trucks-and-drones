"""
main.py
-------
Entry point: builds a 10×10 grid scenario, runs offline training,
then evaluates the trained policy online.

Usage
-----
    python main.py
"""

import numpy as np

from environment import (
    FireEnvironment, FireSpreadModel, CellTerrain, ExogenousInfo
)
from agents import FireTruck, FireDrone, PatrolDrone
from task_queue import GlobalTaskQueue
from patrol_map import PatrolMap
from patrol_strategy import PatrolStrategy
from dispatcher import CentralDispatcher
from value_function import LinearVFA, ReplayBuffer
from simulation import train_offline, run_online


# ── Scenario configuration ────────────────────────────────────────

GRID_ROWS    = 15        # 更大的地图
GRID_COLS    = 15
DEPOT_POS    = (7, 7)    # depot 在中心
N_TRUCKS     = 2
N_FIREDRONES = 2
N_PATROL     = 1         # 3架巡护无人机
N_FEATURES   = 12    # matches FireEnvironment.extract_features()
T_MAX        = 150.0
SEED_FIRES   = [(9, 9), (8, 8), (6, 6)]  # 三个火点，离depot远，资源不够全覆盖
N_TRAIN_EPS  = 300

# ── Build terrain grid ────────────────────────────────────────────

def build_terrains(rows: int, cols: int) -> np.ndarray:
    """
    Create a grid of CellTerrain objects with varied properties.
    Cells with row > 7 have steep slope (drone-only accessible).
    """
    rng      = np.random.default_rng(seed=0)
    terrains = np.empty((rows, cols), dtype=object)
    for r in range(rows):
        for c in range(cols):
            terrains[r, c] = CellTerrain(
                fuel_type   = int(rng.integers(1, 4)),
                slope_deg   = 35.0 if r > 7 else float(rng.uniform(0, 20)),
                temperature = float(rng.uniform(20, 35)),
                wind_speed  = float(rng.uniform(1, 4)),
                wind_force  = float(rng.uniform(1, 3)),
            )
    return terrains


# ── Assemble all components ───────────────────────────────────────

def build_scenario():
    grid_size    = (GRID_ROWS, GRID_COLS)
    terrains     = build_terrains(GRID_ROWS, GRID_COLS)
    spread_model = FireSpreadModel()

    env = FireEnvironment(
        grid_size     = grid_size,
        terrains      = terrains,
        depot_pos     = DEPOT_POS,
        spread_model  = spread_model,
        phi_threshold = 1.0,
        dt            = 1.0,
        gamma         = 0.97,
        cost_weights  = {"C1": 1.0, "C2": 0.5, "C4": 0.1, "C5": 0.05},
    )

    trucks = [
        FireTruck(
            agent_id=m,
            init_pos=DEPOT_POS,
            water_max=300.0,
            water_min=20.0,
            water_dep=50.0,
            suppress_rate=150.0,  # 压低到与蔓延同量级
        )
        for m in range(N_TRUCKS)
    ]

    fire_drones = [
        FireDrone(
            agent_id=k,
            init_pos=DEPOT_POS,
            battery_max=100.0,
            battery_safe=15.0,
            battery_dep=40.0,
            payload=150.0,  # 压低，一次投弹不能解决问题
            fly_cost=1.0,
        )
        for k in range(N_FIREDRONES)
    ]

    patrol_drones = [
        PatrolDrone(
            agent_id         = l,
            init_pos         = DEPOT_POS,
            battery_max      = 100.0,
            battery_safe     = 15.0,
            fly_cost         = 0.8,
            detect_base_prob = 0.95,
        )
        for l in range(N_PATROL)
    ]

    task_queue = GlobalTaskQueue()

    patrol_map = PatrolMap(
        grid_size = grid_size,
        risk_map  = env.risk_map,
        fire_prob = env.fire_prob,
    )

    patrol_strategy = PatrolStrategy(
        patrol_map    = patrol_map,
        env           = env,
        depot_pos     = DEPOT_POS,
        score_weights = {
            "alpha": 1.0, "beta": 0.8,
            "gamma": 0.5, "delta": 0.3, "eps": 1.0,
        },
    )

    vfa = LinearVFA(
        n_features    = N_FEATURES,
        gamma         = 0.97,
        alpha         = 0.1,
        stepsize_rule = "harmonic",
    )

    dispatcher = CentralDispatcher(
        env       = env,
        vfa       = vfa,
        depot_pos = DEPOT_POS,
        gamma     = 0.97,
    )

    return (env, trucks, fire_drones, patrol_drones,
            task_queue, patrol_map, patrol_strategy,
            vfa, dispatcher)


# ── Main ──────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Wildfire Suppression ADP — Linear VFA")
    print(f"  Grid: {GRID_ROWS}×{GRID_COLS} | "
          f"Trucks: {N_TRUCKS} | "
          f"Fire drones: {N_FIREDRONES} | "
          f"Patrol drones: {N_PATROL}")
    print("=" * 60)

    (env, trucks, fire_drones, patrol_drones,
     task_queue, patrol_map, patrol_strategy,
     vfa, dispatcher) = build_scenario()

    # ── Offline training ──────────────────────────────────────────
    print(f"\n[Phase 1] Offline training for {N_TRAIN_EPS} episodes...")
    history = train_offline(
        env             = env,
        trucks          = trucks,
        fire_drones     = fire_drones,
        patrol_drones   = patrol_drones,
        task_queue      = task_queue,
        patrol_map      = patrol_map,
        patrol_strategy = patrol_strategy,
        dispatcher      = dispatcher,
        vfa             = vfa,
        n_episodes      = N_TRAIN_EPS,
        buffer_capacity = 10_000,
        batch_size      = 64,
        n_td_steps      = 4,
        t_max           = T_MAX,
        seed_cells      = SEED_FIRES,
        verbose         = True,
        save_path       = "vfa_theta.npy",
    )

    rewards = [h["total_reward"] for h in history]
    print(f"\n[Train] Mean reward (last 20 eps): "
          f"{float(np.mean(rewards[-20:])):.2f}")
    print(f"[Train] Learned θ norm: {float(np.linalg.norm(vfa.theta)):.4f}")

    # ── Online evaluation ─────────────────────────────────────────
    print("\n[Phase 2] Online evaluation (VFA frozen)...")

    # rebuild fresh agents for a clean eval episode
    (env2, trucks2, fire_drones2, patrol_drones2,
     task_queue2, patrol_map2, patrol_strategy2,
     vfa2, dispatcher2) = build_scenario()

    info = run_online(
        env             = env2,
        trucks          = trucks2,
        fire_drones     = fire_drones2,
        patrol_drones   = patrol_drones2,
        task_queue      = task_queue2,
        patrol_map      = patrol_map2,
        patrol_strategy = patrol_strategy2,
        dispatcher      = dispatcher2,
        vfa             = vfa2,
        t_max           = T_MAX,
        seed_cells      = SEED_FIRES,
        load_path       = "vfa_theta.npy",
    )

    print("\n[Online] Episode results:")
    for k, v in info.items():
        print(f"  {k:<28s}: {v}")


if __name__ == "__main__":
    main()
