"""
dispatcher.py
-------------
CentralDispatcher: ADP-based assignment of fire trucks and
fire-fighting drones to queued tasks.

Uses enumeration + constraint pruning to generate the feasible
action space, then scores each candidate assignment with:
    score(x) = R_immediate(x) + gamma * V̂(S')

where V̂ is the linear value function approximation.
"""

from __future__ import annotations
import itertools
import numpy as np
from typing import Dict, List, Optional, Tuple

from agents import FireTruck, FireDrone, PatrolDrone, TruckStatus, FireDroneStatus
from task_queue import GlobalTaskQueue, Task, ResourceType
from value_function import LinearVFA
from environment import FireEnvironment


Position = Tuple[int, int]

# Sentinel value meaning "send agent to depot for resupply"
RESUPPLY = None


# ── Single-agent assignment candidate ────────────────────────────

class AgentAssignment:
    """
    One (agent, target) pair with feasibility pre-checked.

    Parameters
    ----------
    agent_id   : int
    agent_type : str   'truck' or 'drone'
    target     : Position or None (None = resupply)
    """
    __slots__ = ("agent_id", "agent_type", "target")

    def __init__(self, agent_id: int, agent_type: str,
                 target: Optional[Position]) -> None:
        self.agent_id   = agent_id
        self.agent_type = agent_type
        self.target     = target

    def __repr__(self) -> str:
        tgt = "RESUPPLY" if self.target is None else self.target
        return f"Assignment({self.agent_type}#{self.agent_id} → {tgt})"


# ── Full action: assignments for ALL idle agents ─────────────────

Action = List[AgentAssignment]


# ── Central Dispatcher ────────────────────────────────────────────

class CentralDispatcher:
    """
    At each decision epoch, generates the feasible action space via
    enumeration + constraint pruning, scores every candidate with the
    linear VFA, and returns the best action.

    Parameters
    ----------
    env        : FireEnvironment
    vfa        : LinearVFA
    depot_pos  : Position of the rescue center
    gamma      : float  discount factor (should match VFA)
    """

    def __init__(
        self,
        env       : FireEnvironment,
        vfa       : LinearVFA,
        depot_pos : Position,
        gamma     : float = 0.97,
    ) -> None:
        self.env       = env
        self.vfa       = vfa
        self.depot_pos = depot_pos
        self.gamma     = gamma

    # ── main entry point ──────────────────────────────────────────

    def dispatch(
        self,
        trucks        : List[FireTruck],
        fire_drones   : List[FireDrone],
        patrol_drones : List[PatrolDrone],
        task_queue    : GlobalTaskQueue,
    ) -> Action:
        """
        Compute and return the optimal action x_k* for epoch k.

        Steps
        -----
        1. Identify idle agents (subject to safety override).
        2. Apply resupply override for critical agents.
        3. Generate per-agent candidate targets (pruned).
        4. Enumerate all joint assignments.
        5. Score each with R + γV̂ and return the best.
        """

        # ── Step 1: apply safety override first ───────────────────
        forced: Action = []
        free_trucks: List[FireTruck]  = []
        free_drones: List[FireDrone]  = []

        for truck in trucks:
            if not truck.is_idle:
                continue
            if truck.needs_resupply or not truck.can_dispatch:
                forced.append(AgentAssignment(
                    truck.agent_id, "truck", RESUPPLY
                ))
            else:
                free_trucks.append(truck)

        for drone in fire_drones:
            if not drone.is_idle:
                continue
            if drone.needs_charging or not drone.can_dispatch:
                forced.append(AgentAssignment(
                    drone.agent_id, "drone", RESUPPLY
                ))
            else:
                free_drones.append(drone)

        # If no free agents remain, return forced actions only
        if not free_trucks and not free_drones:
            return forced

        # ── Step 2: generate per-agent candidate targets ──────────
        truck_candidates = self._truck_candidates(
            free_trucks, task_queue
        )
        drone_candidates = self._drone_candidates(
            free_drones, task_queue
        )

        # ── Step 3: enumerate joint assignments + score ───────────
        best_action = forced[:]
        best_score  = -np.inf

        # Combine trucks and drones into one list for enumeration
        all_agents      = free_trucks + free_drones
        all_candidates  = truck_candidates + drone_candidates

        # Each agent independently selects from its candidate list
        # (includes RESUPPLY as a fallback option)
        for combo in itertools.product(*all_candidates):
            # combo is a tuple of (agent_idx, target) pairs
            # Check: no two agents assigned to the same fire cell
            targets = [tgt for tgt in combo if tgt is not RESUPPLY]
            if len(targets) != len(set(targets)):
                # Allow multiple agents on same cell only if both
                # independently chose it (co-suppression is valid)
                # but skip if same cell chosen by agents of different
                # epochs (shouldn't happen here)
                pass   # co-assignment allowed

            action = forced[:]
            for i, agent in enumerate(all_agents):
                target = combo[i]
                atype  = "truck" if isinstance(agent, FireTruck) \
                         else "drone"
                action.append(AgentAssignment(agent.agent_id,
                                              atype, target))

            score = self._score_action(
                action, trucks, fire_drones, patrol_drones,
                task_queue
            )
            if score > best_score:
                best_score  = score
                best_action = action

        return best_action

    # ── execute the chosen action ─────────────────────────────────

    def execute(
        self,
        action      : Action,
        trucks      : List[FireTruck],
        fire_drones : List[FireDrone],
    ) -> None:
        """
        Apply the chosen action to the agents:
        assign targets or send to depot.
        """
        truck_map = {t.agent_id: t for t in trucks}
        drone_map = {d.agent_id: d for d in fire_drones}

        for asn in action:
            if asn.agent_type == "truck":
                agent = truck_map.get(asn.agent_id)
                if agent is None:
                    continue
                if asn.target is RESUPPLY:
                    agent.assign_resupply(self.depot_pos)
                else:
                    agent.assign(asn.target)

            elif asn.agent_type == "drone":
                agent = drone_map.get(asn.agent_id)
                if agent is None:
                    continue
                if asn.target is RESUPPLY:
                    agent.assign_charging(self.depot_pos)
                else:
                    agent.assign(asn.target)

    # ── candidate generation ──────────────────────────────────────

    def _truck_candidates(
        self,
        trucks     : List[FireTruck],
        task_queue : GlobalTaskQueue,
    ) -> List[List[Optional[Position]]]:
        """
        For each idle truck, build its list of feasible targets.
        Tasks are ordered by priority; RESUPPLY is always a fallback.
        """
        result   = []
        eligible = task_queue.eligible_tasks(ResourceType.TRUCK)
        for _ in trucks:
            targets: List[Optional[Position]] = [
                task.cell for task in eligible
            ]
            targets.append(RESUPPLY)
            result.append(targets)
        return result

    def _drone_candidates(
        self,
        drones     : List[FireDrone],
        task_queue : GlobalTaskQueue,
    ) -> List[List[Optional[Position]]]:
        """
        For each idle fire-fighting drone, build its feasible targets.
        """
        result   = []
        eligible = task_queue.eligible_tasks(ResourceType.DRONE)
        for _ in drones:
            targets: List[Optional[Position]] = [
                task.cell for task in eligible
            ]
            targets.append(RESUPPLY)
            result.append(targets)
        return result

    # ── action scoring ────────────────────────────────────────────

    def _score_action(
        self,
        action        : Action,
        trucks        : List[FireTruck],
        fire_drones   : List[FireDrone],
        patrol_drones : List[PatrolDrone],
        task_queue    : GlobalTaskQueue,
    ) -> float:
        """
        score(x) = R_immediate(x) + gamma * V̂(phi(S'))

        R_immediate is approximated as the reduction in queue priority
        mass achieved by this assignment (avoids full simulation step
        for scoring purposes).

        V̂(phi(S')) uses the current feature vector as a proxy for
        the post-decision state (standard ADP approximation).
        """
        # Immediate reward proxy: sum of priorities of accepted tasks
        immediate = 0.0
        assigned_cells = set()
        for asn in action:
            if asn.target is not RESUPPLY and asn.target is not None:
                cell = asn.target
                if cell in task_queue:
                    task = task_queue._cells[cell]
                    immediate += task.priority
                assigned_cells.add(cell)

        # Post-decision feature vector (current state as proxy)
        phi_post = self.env.extract_features(
            trucks, fire_drones, patrol_drones, task_queue
        )
        v_hat = self.vfa.value(phi_post)

        return immediate + self.gamma * v_hat
