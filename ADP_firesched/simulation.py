"""
simulation.py
-------------
Offline training loop and online episode runner.

Offline phase:
  Run N_train episodes. At each decision epoch:
    - Patrol layer: select targets, step drones, detect fires.
    - ADP layer: dispatch trucks and fire drones.
    - Transition: advance environment.
    - Store experience in ReplayBuffer.
    - Batch TD update on VFA.

Online phase:
  Same loop but VFA parameters are frozen.
"""

from __future__ import annotations
import copy
import numpy as np
from typing import List, Optional, Tuple

from agents import FireTruck, FireDrone, PatrolDrone
from environment import FireEnvironment, ExogenousInfo, CellTerrain
from task_queue import GlobalTaskQueue
from patrol_map import PatrolMap
from patrol_strategy import PatrolStrategy
from dispatcher import CentralDispatcher
from value_function import LinearVFA, ReplayBuffer, Experience


# ── Scenario builder (used by both phases) ───────────────────────

def build_exog(env: FireEnvironment, rng: np.random.Generator,
               episode_wind: Optional[np.ndarray] = None) -> ExogenousInfo:
    """Generate exogenous information for one step.
    If episode_wind is provided, use it (wind fixed within episode).
    """
    wind = episode_wind if episode_wind is not None else \
           rng.uniform(1.0, 3.0, size=(env.rows, env.cols)).astype(np.float32)
    vis  = float(rng.uniform(0.85, 1.0))
    return ExogenousInfo(
        wind_speed  = wind,
        visibility  = vis,
        refill_rate = 1.0,
        charge_rate = 1.0,
    )


# ── Single episode ────────────────────────────────────────────────

def run_episode(
    env            : FireEnvironment,
    trucks         : List[FireTruck],
    fire_drones    : List[FireDrone],
    patrol_drones  : List[PatrolDrone],
    task_queue     : GlobalTaskQueue,
    patrol_map     : PatrolMap,
    patrol_strategy: PatrolStrategy,
    dispatcher     : CentralDispatcher,
    vfa            : LinearVFA,
    replay_buffer  : ReplayBuffer,
    t_max          : float = 200.0,
    rng            : Optional[np.random.Generator] = None,
    train          : bool = True,
    batch_size     : int  = 64,
    n_td_steps     : int  = 4,
    seed_cells     : Optional[List[Tuple[int,int]]] = None,
) -> dict:
    """
    Run one episode (train=True applies TD updates; train=False is online).

    Returns
    -------
    info : dict with keys 'total_reward', 'n_steps', 'n_fires_detected',
           'n_fires_extinguished', 'mean_td_error'
    """
    if rng is None:
        rng = np.random.default_rng()

    # ── reset environment and agents ──────────────────────────────
    env.reset()
    # properly reinitialise the task queue
    task_queue._heap.clear()
    task_queue._cells.clear()

    if seed_cells:
        env.seed_fires(seed_cells)
        # pre-insert seeded fires into task queue so trucks
        # dispatch immediately without waiting for patrol detection
        from task_queue import Task, ResourceType, compute_priority
        for cell in seed_cells:
            r, c = cell
            task = Task(
                cell=cell,
                resource_type=ResourceType.BOTH,
                discovery_time=0.0,
                priority=compute_priority(
                    env.fire_area[r, c],
                    env.spread_rate[r, c],
                    0.0, 0.0,
                ),
                fire_area=float(env.fire_area[r, c]),
                spread_rate=float(env.spread_rate[r, c]),
            )
            task_queue.insert_or_update(task)
            # mark seeded cells as known in patrol map so patrol drones
            # do not waste time re-visiting already-confirmed fire cells
        for cell in seed_cells:
            patrol_map.fire_prob[cell[0], cell[1]] = 1.0
            patrol_map.t_last[cell[0], cell[1]] = 0.0

    for t in trucks:
        t.water    = t.water_max
        t.status   = t.status.__class__.IDLE
        t.target   = None
        t.position = env.depot_pos

    for d in fire_drones:
        d.battery  = d.battery_max
        d.status   = d.status.__class__.IDLE
        d.target   = None
        d.position = env.depot_pos

    for p in patrol_drones:
        p.battery  = p.battery_max
        p.status   = p.status.__class__.IDLE
        p.target   = None
        p.position = env.depot_pos

    total_reward      = 0.0
    n_steps           = 0
    n_fires_detected  = 0
    n_fires_extingui  = 0
    td_errors: List[float] = []

    # ── episode loop ──────────────────────────────────────────────
    while not env.is_terminal(t_max):

        # record positions before actions (for travel cost C5)
        prev_pos_trucks  = [t.position for t in trucks]
        prev_pos_drones  = [d.position for d in fire_drones]
        prev_pos_patrol  = [p.position for p in patrol_drones]

        # ── feature vector of current state ───────────────────────
        phi_s = env.extract_features(
            trucks, fire_drones, patrol_drones, task_queue
        )

        # ── Step 1: patrol layer ──────────────────────────────────
        patrol_strategy.select_targets(patrol_drones, env.current_time)

        exog = build_exog(env, rng)

        events = patrol_strategy.step_and_detect(
            patrol_drones, task_queue,
            env.current_time, visibility=exog.visibility
        )
        n_fires_detected += len(events)

        # ── Step 2: ADP dispatch ──────────────────────────────────
        action = dispatcher.dispatch(
            trucks, fire_drones, patrol_drones, task_queue
        )
        dispatcher.execute(action, trucks, fire_drones)

        # ── Step 3: step trucks and fire drones ───────────────────
        for truck in trucks:
            truck.step(dt=env.dt)

        for drone in fire_drones:
            drone.step(dt=env.dt)

        # ── Step 4: environment transition ────────────────────────
        env.transition(
            trucks, fire_drones, patrol_drones, task_queue, exog
        )

        # ── Step 5: reward ────────────────────────────────────────
        reward = env.compute_reward(
            trucks, fire_drones, patrol_drones,
            prev_pos_trucks, prev_pos_drones, prev_pos_patrol,
        )
        total_reward += reward
        n_steps      += 1

        # count newly extinguished cells this step
        from environment import FireStatus
        current_ext = int(
            (env.fire_status == FireStatus.EXTINGUISHED).sum()
        )
        n_fires_extingui = current_ext  # track total extinguished

        # ── Step 6: VFA update (training only) ────────────────────
        if train:
            phi_s2 = env.extract_features(
                trucks, fire_drones, patrol_drones, task_queue
            )
            done = env.is_terminal(t_max)
            exp  = Experience(
                phi      = phi_s,
                reward   = reward,
                phi_next = phi_s2,
                done     = done,
            )
            replay_buffer.add(exp)

            if replay_buffer.is_ready(batch_size):
                err = vfa.batch_update(
                    replay_buffer, batch_size, n_td_steps
                )
                td_errors.append(err)

    return {
        "total_reward"        : total_reward,
        "n_steps"             : n_steps,
        "n_fires_detected"    : n_fires_detected,
        "n_fires_extinguished": n_fires_extingui,
        "mean_td_error"       : float(np.mean(td_errors)) if td_errors
                                else 0.0,
    }


# ── Offline training ──────────────────────────────────────────────

def train_offline(
    env            : FireEnvironment,
    trucks         : List[FireTruck],
    fire_drones    : List[FireDrone],
    patrol_drones  : List[PatrolDrone],
    task_queue     : GlobalTaskQueue,
    patrol_map     : PatrolMap,
    patrol_strategy: PatrolStrategy,
    dispatcher     : CentralDispatcher,
    vfa            : LinearVFA,
    n_episodes     : int  = 200,
    buffer_capacity: int  = 10_000,
    batch_size     : int  = 64,
    n_td_steps     : int  = 4,
    t_max          : float = 200.0,
    seed_cells     : Optional[List[Tuple[int,int]]] = None,
    verbose        : bool = True,
    save_path      : Optional[str] = None,
) -> List[dict]:
    """
    Offline training phase: run n_episodes and update VFA.

    Returns list of per-episode info dicts.
    """
    replay_buffer = ReplayBuffer(capacity=buffer_capacity)
    rng           = np.random.default_rng(seed=42)
    history       = []

    for ep in range(n_episodes):
        info = run_episode(
            env             = env,
            trucks          = trucks,
            fire_drones     = fire_drones,
            patrol_drones   = patrol_drones,
            task_queue      = task_queue,
            patrol_map      = patrol_map,
            patrol_strategy = patrol_strategy,
            dispatcher      = dispatcher,
            vfa             = vfa,
            replay_buffer   = replay_buffer,
            t_max           = t_max,
            rng             = rng,
            train           = True,
            batch_size      = batch_size,
            n_td_steps      = n_td_steps,
            seed_cells      = seed_cells,
        )
        history.append(info)

        if verbose and (ep + 1) % 10 == 0:
            print(
                f"[Train] Episode {ep+1:4d}/{n_episodes} | "
                f"reward={info['total_reward']:8.1f} | "
                f"fires detected={info['n_fires_detected']:3d} | "
                f"TD err={info['mean_td_error']:.4f}"
            )

    if save_path:
        vfa.save(save_path)
        print(f"[Train] VFA saved to {save_path}")

    return history


# ── Online execution ──────────────────────────────────────────────

def run_online(
    env            : FireEnvironment,
    trucks         : List[FireTruck],
    fire_drones    : List[FireDrone],
    patrol_drones  : List[PatrolDrone],
    task_queue     : GlobalTaskQueue,
    patrol_map     : PatrolMap,
    patrol_strategy: PatrolStrategy,
    dispatcher     : CentralDispatcher,
    vfa            : LinearVFA,
    t_max          : float = 200.0,
    seed_cells     : Optional[List[Tuple[int,int]]] = None,
    load_path      : Optional[str] = None,
) -> dict:
    """
    Online execution phase: VFA parameters are frozen.
    """
    if load_path:
        vfa.load(load_path)
        print(f"[Online] VFA loaded from {load_path}")

    dummy_buffer = ReplayBuffer(capacity=1)   # not used in online mode
    rng          = np.random.default_rng()

    info = run_episode(
        env             = env,
        trucks          = trucks,
        fire_drones     = fire_drones,
        patrol_drones   = patrol_drones,
        task_queue      = task_queue,
        patrol_map      = patrol_map,
        patrol_strategy = patrol_strategy,
        dispatcher      = dispatcher,
        vfa             = vfa,
        replay_buffer   = dummy_buffer,
        t_max           = t_max,
        rng             = rng,
        train           = False,   # ← VFA frozen
        seed_cells      = seed_cells,
    )
    return info
