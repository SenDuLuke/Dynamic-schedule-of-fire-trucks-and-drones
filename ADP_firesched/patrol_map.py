"""
patrol_map.py
-------------
PatrolMap: shared data structure used by all patrol drones.
Stores per-cell inspection metadata and implements the
overlap-locking mechanism for multi-drone coordination.
"""

from __future__ import annotations
import numpy as np
from typing import List, Optional, Tuple

from agents import PatrolDrone
from environment import FireEnvironment


Position = Tuple[int, int]


class PatrolMap:
    """
    Shared patrol map maintained across all patrol drones.

    Per-cell state:
      fire_prob    : float   Current fire probability p_g (Bayesian)
      risk         : float   Normalised static risk index Risk_g
      t_last       : float   Time of last inspection (-inf if never)
      overlap_lock : float   Penalty value; set when a drone claims
                             the cell, cleared after inspection
    """

    OVERLAP_PENALTY = 1e6    # large value to deter overlap

    def __init__(
        self,
        grid_size  : Tuple[int, int],
        risk_map   : np.ndarray,    # precomputed from FireSpreadModel
        fire_prob  : np.ndarray,    # initial prior, shape grid_size
    ) -> None:
        self.rows, self.cols = grid_size
        self.risk            = risk_map.copy()
        self.fire_prob       = fire_prob.copy()
        self.t_last          = np.full(grid_size, -np.inf)
        self.overlap_lock    = np.zeros(grid_size)

    # ── scoring ───────────────────────────────────────────────────

    def score(
            self,
            drone: PatrolDrone,
            current_time: float,
            trucks: list = None,
            fire_drones: list = None,
            alpha: float = 1.0,
            beta: float = 0.8,
            gamma: float = 0.5,
            delta: float = 0.3,
            eps: float = 1.0,
            zeta: float = 0.6,
    ) -> np.ndarray:
        staleness = current_time - self.t_last
        staleness = np.clip(staleness, 0.0, None)

        dr = drone.position[0]
        dc = drone.position[1]
        rows_idx = np.arange(self.rows).reshape(-1, 1)
        cols_idx = np.arange(self.cols).reshape(1, -1)
        distance = np.abs(rows_idx - dr) + np.abs(cols_idx - dc)

        finite_stale = staleness[np.isfinite(staleness)]
        stale_max = float(finite_stale.max()) if len(finite_stale) > 0 else 1.0
        # only unknown/uncertain cells benefit from fire_prob term
        uncertain_prob = np.where(self.fire_prob >= 1.0, 0.0, self.fire_prob)

        scores = (
                alpha * uncertain_prob
                + beta * self.risk
                + gamma * np.where(np.isfinite(staleness),
                                   staleness / max(1.0, stale_max), 1.0)
                - delta * distance / max(1.0, float(distance.max()))
                - eps * self.overlap_lock
        )

        # resource proximity bonus
        if zeta > 0:
            resource_bonus = np.zeros((self.rows, self.cols))
            idle_positions = []
            if trucks:
                idle_positions += [t.position for t in trucks if t.is_idle]
            if fire_drones:
                idle_positions += [d.position for d in fire_drones if d.is_idle]
            if idle_positions:
                for pos in idle_positions:
                    dist_to_resource = np.abs(rows_idx - pos[0]) \
                                       + np.abs(cols_idx - pos[1])
                    resource_bonus = np.maximum(
                        resource_bonus,
                        1.0 / (1.0 + dist_to_resource)
                    )
            scores += zeta * resource_bonus

        return scores

    def best_target(
            self,
            drone: PatrolDrone,
            current_time: float,
            trucks: list = None,
            fire_drones: list = None,
            **score_kwargs,
    ) -> Optional[Position]:
        scores = self.score(drone, current_time,
                            trucks=trucks, fire_drones=fire_drones,
                            **score_kwargs)

        # mask out cells that are already fully known:
        # fire confirmed (prob=1) or recently inspected (staleness=0)
        # — no information value in revisiting these
        known_mask = (self.fire_prob >= 1.0)
        scores[known_mask] = -np.inf

        # also mask cells currently locked by other drones
        # (overlap_lock already penalises, but fully exclude if all others known)
        if np.all(np.isinf(-scores)):
            # all cells known — fall back to most stale unknown cell
            scores = self.score(drone, current_time,
                                trucks=trucks, fire_drones=fire_drones,
                                **score_kwargs)

        idx = int(np.argmax(scores))
        r, c = divmod(idx, self.cols)
        return (r, c)

    # ── locking / releasing ───────────────────────────────────────

    def lock(self, cell: Position) -> None:
        """
        Mark a cell as claimed by a patrol drone.
        Called immediately after a drone selects its target,
        so subsequent drones see the overlap penalty.
        """
        self.overlap_lock[cell[0], cell[1]] = self.OVERLAP_PENALTY

    def release(self, cell: Position) -> None:
        """Release the overlap lock after inspection is complete."""
        self.overlap_lock[cell[0], cell[1]] = 0.0

    # ── observation update ────────────────────────────────────────

    def record_inspection(
        self,
        cell         : Position,
        current_time : float,
        fire_detected: bool,
        detection_prob: float,
    ) -> None:
        """
        Update fire_prob and t_last after a drone inspects a cell.
        Bayesian update: if fire detected, p_g → 1;
        otherwise downdate towards zero.
        """
        r, c = cell
        self.t_last[r, c] = current_time
        self.release(cell)

        if fire_detected:
            self.fire_prob[r, c] = 1.0
        else:
            prior = self.fire_prob[r, c]
            self.fire_prob[r, c] = prior * (1.0 - detection_prob) / (
                prior * (1.0 - detection_prob) + (1.0 - prior)
            )

    def sync_from_env(self, env: FireEnvironment) -> None:
        """
        Sync fire_prob and risk from the environment (call each step
        so that new detections propagate to all drones immediately).
        """
        self.fire_prob = env.fire_prob.copy()
        self.risk      = env.risk_map.copy()

    def __repr__(self) -> str:
        n_locked = int((self.overlap_lock > 0).sum())
        return f"PatrolMap(grid={self.rows}x{self.cols}, locked={n_locked})"
