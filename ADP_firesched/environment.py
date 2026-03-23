"""
environment.py
--------------
FireSpreadModel : physics-based spread rate per cell (Tian et al. 2016)
FireEnvironment : grid world, fire dynamics, state transitions, reward
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple

from agents import FireTruck, FireDrone, PatrolDrone
from task_queue import GlobalTaskQueue, Task, ResourceType, compute_priority


# ── Fire cell status ───────────────────────────────────────────────

class FireStatus(Enum):
    UNKNOWN      = auto()
    CLEAR        = auto()
    ACTIVE       = auto()
    SUPPRESSING  = auto()
    EXTINGUISHED = auto()


# ── Fire Spread Model (Tian et al. 2016) ──────────────────────────

@dataclass
class CellTerrain:
    """Static terrain properties of a grid cell."""
    fuel_type   : int   = 1       # index into k_s table
    slope_deg   : float = 0.0     # terrain slope in degrees
    temperature : float = 25.0    # ambient temperature (°C)
    wind_speed  : float = 2.0     # wind speed (m/s), updated each step
    wind_force  : float = 2.0     # wind force level (Beaufort scale)


# Correction factor tables (simplified from Tian et al. 2016)
_KS_TABLE  = {1: 1.0, 2: 1.5, 3: 0.8, 4: 2.0}   # fuel type → k_s
_KPHI_TABLE = {                                     # slope (deg) → k_phi
    0: 1.0, 5: 1.1, 10: 1.3, 15: 1.6,
    20: 2.0, 25: 2.5, 30: 3.2,
}


def k_phi(slope_deg: float) -> float:
    """Piecewise-linear interpolation of terrain slope correction."""
    breakpoints = sorted(_KPHI_TABLE.keys())
    for i in range(len(breakpoints) - 1):
        lo, hi = breakpoints[i], breakpoints[i + 1]
        if lo <= slope_deg <= hi:
            t = (slope_deg - lo) / (hi - lo)
            return _KPHI_TABLE[lo] + t * (_KPHI_TABLE[hi] - _KPHI_TABLE[lo])
    return _KPHI_TABLE[breakpoints[-1]]


class FireSpreadModel:
    """
    Computes the spread rate v_S(g) for each grid cell.

        v_S = v_0 * k_s * k_phi * exp(0.1783 * v_w)
        v_0 = a*T + b*omega + c
    """

    def __init__(self, a: float = 0.053, b: float = 0.048,
                 c: float = 0.275) -> None:
        self.a = a
        self.b = b
        self.c = c

    def spread_rate(self, terrain: CellTerrain) -> float:
        """Return fire spread rate (m^2/min) for a single cell."""
        v0  = self.a * terrain.temperature \
            + self.b * terrain.wind_force \
            + self.c
        ks  = _KS_TABLE.get(terrain.fuel_type, 1.0)
        kp  = k_phi(terrain.slope_deg)
        kw  = np.exp(0.1783 * terrain.wind_speed)
        return max(0.0, v0 * ks * kp * kw)

    def risk_map(
        self,
        terrains: np.ndarray,   # shape (rows, cols), dtype=object (CellTerrain)
    ) -> np.ndarray:
        """
        Precompute normalised risk index Risk_g ∈ [0,1] for all cells.
        """
        rows, cols = terrains.shape
        rates = np.zeros((rows, cols))
        for r in range(rows):
            for c in range(cols):
                rates[r, c] = self.spread_rate(terrains[r, c])
        max_rate = rates.max()
        return rates / max_rate if max_rate > 0 else rates


# ── Exogenous information ─────────────────────────────────────────

@dataclass
class ExogenousInfo:
    wind_speed    : np.ndarray   # (rows, cols) updated wind speed
    visibility    : float = 1.0  # [0,1] affects patrol detection accuracy
    refill_rate   : float = 1.0  # water refill speed at depot
    charge_rate   : float = 1.0  # battery charge speed at depot
    emerg         : Optional[np.ndarray] = None  # urgency hints (unused in base)


# ── Fire Environment ──────────────────────────────────────────────

class FireEnvironment:
    """
    Grid-world wildfire environment.

    Manages:
      - fire state (status, area, probability) per cell
      - state transition F(S_k, x_k, W_{k+1})
      - immediate reward R(S_k, x_k)
      - episode termination condition

    Parameters
    ----------
    grid_size : tuple[int,int]
    terrains  : np.ndarray of CellTerrain, shape grid_size
    depot_pos : Position of rescue center
    spread_model : FireSpreadModel
    phi_threshold : float   Burned area below which fire is extinguished
    dt : float              Time step length
    gamma : float           Discount factor
    cost_weights : dict     Weights for C1, C2, C4, C5
    """

    def __init__(
        self,
        grid_size     : Tuple[int, int],
        terrains      : np.ndarray,
        depot_pos     : Tuple[int, int],
        spread_model  : FireSpreadModel,
        phi_threshold : float = 1.0,
        dt            : float = 1.0,
        gamma         : float = 0.97,
        cost_weights  : Optional[Dict[str, float]] = None,
    ) -> None:
        self.rows, self.cols = grid_size
        self.terrains        = terrains
        self.depot_pos       = depot_pos
        self.spread_model    = spread_model
        self.phi_threshold   = phi_threshold
        self.dt              = dt
        self.gamma           = gamma
        self.cost_weights    = cost_weights or {
            "C1": 1.0, "C2": 0.5, "C4": 0.1, "C5": 0.05
        }

        # ── fire state arrays ──────────────────────────────────────
        self.fire_status : np.ndarray = np.full(
            grid_size, FireStatus.UNKNOWN, dtype=object
        )
        self.fire_area   : np.ndarray = np.zeros(grid_size)
        self.fire_prob   : np.ndarray = np.full(grid_size, 0.1)  # prior
        self.spread_rate : np.ndarray = np.zeros(grid_size)
        self.discovery_time: np.ndarray = np.full(grid_size, np.inf)

        # ── precompute static risk map ─────────────────────────────
        self.risk_map = spread_model.risk_map(terrains)

        # ── time tracking ──────────────────────────────────────────
        self.current_time = 0.0
        self.step_count   = 0

        # ── initialise spread rates ────────────────────────────────
        self._update_spread_rates()

    # ── fire initialisation (call before each episode) ────────────

    def seed_fires(
        self,
        fire_cells : List[Tuple[int, int]],
        init_area  : float = 2.0,
    ) -> None:
        """Place initial fires at given cells (known at t=0)."""
        for cell in fire_cells:
            r, c = cell
            self.fire_status[r, c]       = FireStatus.ACTIVE
            self.fire_area[r, c]         = init_area
            self.fire_prob[r, c]         = 1.0
            self.discovery_time[r, c]    = 0.0

    def reset(self) -> None:
        """Reset all fire state (call between episodes)."""
        self.fire_status[:]      = FireStatus.UNKNOWN
        self.fire_area[:]        = 0.0
        self.fire_prob[:]        = 0.1
        self.discovery_time[:]   = np.inf
        self.current_time        = 0.0
        self.step_count          = 0
        self._update_spread_rates()

    # ── state transition ──────────────────────────────────────────

    def transition(
        self,
        trucks        : List[FireTruck],
        fire_drones   : List[FireDrone],
        patrol_drones : List[PatrolDrone],
        task_queue    : GlobalTaskQueue,
        exog          : ExogenousInfo,
    ) -> None:
        """
        Apply F(S_k, x_k, W_{k+1}):
          1. Update exogenous wind → spread rates
          2. Fire spread
          3. Suppression by trucks and drones
          4. Update fire status
          5. Update task queue priorities
          6. Advance clock
        """
        # 1. update spread rates from new wind
        for r in range(self.rows):
            for c in range(self.cols):
                self.terrains[r, c].wind_speed = \
                    float(exog.wind_speed[r, c])
        self._update_spread_rates()

        # 2. fire spread (only active / suppressing cells grow)
        spread_delta = np.zeros((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                st = self.fire_status[r, c]
                if st in (FireStatus.ACTIVE, FireStatus.SUPPRESSING):
                    phi  = self.fire_area[r, c]
                    delt = self.spread_rate[r, c]
                    spread_delta[r, c] = min(delt * self.dt * 2.0 * np.sqrt(
                        np.pi * max(phi, 0.0)), phi * 0.3
                    )

        # 3. suppression by trucks
        suppress_delta = np.zeros((self.rows, self.cols))
        for truck in trucks:
            if truck.status.name == "SUPPRESSING":
                r, c = truck.position
                suppress_delta[r, c] += truck.suppress_rate * self.dt

        # suppression by fire drones (instantaneous payload)
        for drone in fire_drones:
            if drone._drop_done:
                r, c = drone.position
                suppress_delta[r, c] += drone.payload

        # 4. apply net change and update status
        self.fire_area = np.maximum(
            0.0,
            self.fire_area + spread_delta - suppress_delta
        )
        self._update_fire_status(suppress_delta)

        # 5. update task queue priorities
        task_queue.update_priorities(
            self.current_time,
            phi_max   = max(self.fire_area.max(), 1.0),
            delta_max = max(self.spread_rate.max(), 1.0),
        )

        # 6. advance clock
        self.current_time += self.dt
        self.step_count   += 1

    # ── reward computation ────────────────────────────────────────

    def compute_reward(
        self,
        trucks      : List[FireTruck],
        fire_drones : List[FireDrone],
        patrol_drones: List[PatrolDrone],
        prev_positions_trucks : List[Tuple[int,int]],
        prev_positions_drones : List[Tuple[int,int]],
        prev_positions_patrol : List[Tuple[int,int]],
    ) -> float:
        """
        R(S_k, x_k) = -(C1 + C2 + C4 + C5)
        """
        w = self.cost_weights

        # C1: total active burned area
        active_mask = np.vectorize(
            lambda s: s in (FireStatus.ACTIVE, FireStatus.SUPPRESSING)
        )(self.fire_status)
        C1 = float(self.fire_area[active_mask].sum())

        # C2: detection delay for active fires
        C2 = 0.0
        for r in range(self.rows):
            for c in range(self.cols):
                if self.fire_status[r, c] == FireStatus.ACTIVE:
                    disc = self.discovery_time[r, c]
                    if disc < np.inf:
                        C2 += self.current_time - disc

        # C4: resource depletion cost
        C4 = sum(1.0 - t.water / t.water_max for t in trucks)
        C4 += sum(1.0 - d.battery / d.battery_max for d in fire_drones)
        C4 += sum(1.0 - p.battery / p.battery_max for p in patrol_drones)

        # C5: travel distance this step
        def dist(a: Tuple[int,int], b: Tuple[int,int]) -> float:
            return abs(a[0]-b[0]) + abs(a[1]-b[1])

        C5 = sum(dist(trucks[i].position, prev_positions_trucks[i])
                 for i in range(len(trucks)))
        C5 += sum(dist(fire_drones[i].position, prev_positions_drones[i])
                  for i in range(len(fire_drones)))
        C5 += sum(dist(patrol_drones[i].position, prev_positions_patrol[i])
                  for i in range(len(patrol_drones)))

        raw = w["C1"]*C1 + w["C2"]*C2 + w["C4"]*C4 + w["C5"]*C5

        # Normalise by grid area so reward stays in a stable range
        # regardless of grid size or episode length
        norm = float(self.rows * self.cols) * 100.0
        reward = -raw / norm
        return reward

    # ── patrol detection interface ────────────────────────────────

    def query_cell(
        self,
        cell: Tuple[int, int],
        detection_prob: float,
    ) -> bool:
        """
        Called when a patrol drone arrives at a cell.
        Returns True if fire is detected (probabilistic).
        Updates fire_prob and discovery_time accordingly.
        """
        r, c = cell
        import random
        actual_fire = self.fire_status[r, c] in (
            FireStatus.ACTIVE, FireStatus.SUPPRESSING
        )

        detected = actual_fire and (random.random() < detection_prob)

        if detected:
            self.fire_prob[r, c]     = 1.0
            self.discovery_time[r,c] = self.current_time
            self.fire_status[r, c]   = FireStatus.ACTIVE
        else:
            # Bayesian downdate: posterior = prior * (1-p_detect) / normaliser
            prior = self.fire_prob[r, c]
            self.fire_prob[r, c] = prior * (1.0 - detection_prob) / (
                prior * (1.0 - detection_prob) + (1.0 - prior)
            )

        return detected

    # ── termination ───────────────────────────────────────────────

    def is_terminal(self, t_max: float) -> bool:
        """
        Episode ends when:
          (i) all DETECTED cells are extinguished or clear, or
          (ii) t >= t_max
        """
        if self.current_time >= t_max:
            return True
        for r in range(self.rows):
            for c in range(self.cols):
                if self.fire_status[r, c] in (
                    FireStatus.ACTIVE, FireStatus.SUPPRESSING
                ):
                    return False
        return True

    # ── feature extraction for VFA ────────────────────────────────

    def extract_features(
        self,
        trucks        : List[FireTruck],
        fire_drones   : List[FireDrone],
        patrol_drones : List[PatrolDrone],
        task_queue    : GlobalTaskQueue,
    ) -> np.ndarray:
        """
        Build feature vector phi(S_k) for linear VFA.

        Features:
          [0] number of active fire cells (normalised)
          [1] total burned area (normalised)
          [2] top task priority score
          [3] task queue length (normalised)
          [4] fraction of truck-only tasks
          [5] fraction of drone-only tasks
          [6] mean truck water fraction
          [7] min  truck water fraction
          [8] mean fire-drone battery fraction
          [9] min  fire-drone battery fraction
          [10] mean patrol-drone battery fraction
          [11] current time (normalised by t_max=200)
        """
        active_mask = np.vectorize(
            lambda s: s in (FireStatus.ACTIVE, FireStatus.SUPPRESSING)
        )(self.fire_status)
        n_active   = float(active_mask.sum())
        total_area = float(self.fire_area[active_mask].sum()) \
                     if n_active > 0 else 0.0

        top_task  = task_queue.peek_top()
        top_pri   = top_task.priority if top_task else 0.0
        q_len     = float(len(task_queue))

        truck_tasks  = sum(
            1 for t in task_queue._heap
            if t.resource_type == ResourceType.TRUCK
        )
        drone_tasks  = sum(
            1 for t in task_queue._heap
            if t.resource_type == ResourceType.DRONE
        )
        frac_truck = truck_tasks / max(q_len, 1.0)
        frac_drone = drone_tasks / max(q_len, 1.0)

        truck_water = [t.water / t.water_max for t in trucks] or [0.0]
        drone_batt  = [d.battery / d.battery_max for d in fire_drones] \
                      or [0.0]
        patrol_batt = [p.battery / p.battery_max for p in patrol_drones] \
                      or [0.0]

        features = np.array([
            n_active   / max(self.rows * self.cols, 1.0),
            total_area / 1000.0,
            top_pri,
            q_len      / max(self.rows * self.cols, 1.0),
            frac_truck,
            frac_drone,
            float(np.mean(truck_water)),
            float(np.min(truck_water)),
            float(np.mean(drone_batt)),
            float(np.min(drone_batt)),
            float(np.mean(patrol_batt)),
            self.current_time / 200.0,
        ], dtype=np.float32)

        return features

    # ── internal helpers ──────────────────────────────────────────

    def _update_spread_rates(self) -> None:
        for r in range(self.rows):
            for c in range(self.cols):
                self.spread_rate[r, c] = self.spread_model.spread_rate(
                    self.terrains[r, c]
                )

    def _update_fire_status(self, suppress_delta: np.ndarray) -> None:
        for r in range(self.rows):
            for c in range(self.cols):
                st  = self.fire_status[r, c]
                phi = self.fire_area[r, c]

                if st in (FireStatus.ACTIVE, FireStatus.SUPPRESSING):
                    if phi <= self.phi_threshold:
                        self.fire_status[r, c] = FireStatus.EXTINGUISHED
                    elif suppress_delta[r, c] > 0:
                        self.fire_status[r, c] = FireStatus.SUPPRESSING
                    else:
                        self.fire_status[r, c] = FireStatus.ACTIVE
