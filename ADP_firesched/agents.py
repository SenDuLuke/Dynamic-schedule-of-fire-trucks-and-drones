"""
agents.py
---------
Defines the three agent types:
  - FireTruck
  - FireDrone  (fire-fighting UAV)
  - PatrolDrone (patrol UAV)

Each agent maintains its own state and exposes an execute_action()
method that advances its internal state by one time step.
"""

from __future__ import annotations
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional, Tuple


# ── Status enumerations ────────────────────────────────────────────

class TruckStatus(Enum):
    IDLE        = auto()
    MOVING      = auto()
    SUPPRESSING = auto()
    RESUPPLY    = auto()


class FireDroneStatus(Enum):
    IDLE     = auto()
    FLYING   = auto()
    DROPPING = auto()
    CHARGING = auto()


class PatrolDroneStatus(Enum):
    IDLE       = auto()
    PATROLLING = auto()
    CHARGING   = auto()


# ── Grid position type ─────────────────────────────────────────────

Position = Tuple[int, int]   # (row, col)


# ── Fire Truck ─────────────────────────────────────────────────────

class FireTruck:
    """
    Ground-based suppression unit.

    Parameters
    ----------
    agent_id : int
    init_pos : Position
    water_max : float       Maximum water capacity (m^2 equiv.)
    water_min : float       Safety threshold → forced resupply
    water_dep : float       Minimum water to accept a dispatch
    suppress_rate : float   mu_m: area suppressed per time step (m^2/step)
    speed : float           Grid cells per time step
    """

    def __init__(
        self,
        agent_id: int,
        init_pos: Position,
        water_max: float = 100.0,
        water_min: float = 10.0,
        water_dep: float = 30.0,
        suppress_rate: float = 5.0,
        speed: float = 1.0,
    ) -> None:
        self.agent_id      = agent_id
        self.position      = init_pos
        self.water_max     = water_max
        self.water_min     = water_min
        self.water_dep     = water_dep
        self.suppress_rate = suppress_rate
        self.speed         = speed

        # mutable state
        self.water  = water_max
        self.status = TruckStatus.IDLE
        self.target: Optional[Position] = None   # current destination

    # ── properties ──────────────────────────────────────────────────

    @property
    def is_idle(self) -> bool:
        return self.status == TruckStatus.IDLE

    @property
    def can_dispatch(self) -> bool:
        """True if water level allows accepting a new fire task."""
        return self.water >= self.water_dep

    @property
    def needs_resupply(self) -> bool:
        """True if water has dropped below the safety threshold."""
        return self.water < self.water_min

    # ── action execution ─────────────────────────────────────────────

    def assign(self, target: Position) -> None:
        """Assign a fire-suppression target cell."""
        self.target = target
        self.status = TruckStatus.MOVING

    def assign_resupply(self, depot: Position) -> None:
        """Force the truck to return to the rescue center."""
        self.target = depot
        self.status = TruckStatus.RESUPPLY

    def step(self, dt: float = 1.0) -> float:
        """
        Advance the truck by one time step.

        Returns
        -------
        suppressed : float
            Area suppressed this step (0 unless actively suppressing).
        """
        suppressed = 0.0

        if self.status == TruckStatus.MOVING:
            self._move_toward_target()
            if self.position == self.target:
                self.status = TruckStatus.SUPPRESSING

        elif self.status == TruckStatus.SUPPRESSING:
            consumed   = self.suppress_rate * dt
            self.water = max(0.0, self.water - consumed)
            suppressed = self.suppress_rate * dt
            if self.needs_resupply:
                self.status = TruckStatus.IDLE

        elif self.status == TruckStatus.RESUPPLY:
            self._move_toward_target()
            if self.position == self.target:
                self.water  = self.water_max
                self.status = TruckStatus.IDLE
                self.target = None

        return suppressed

    def _move_toward_target(self) -> None:
        if self.target is None:
            return
        r, c   = self.position
        tr, tc = self.target
        dr     = 0 if tr == r else (1 if tr > r else -1)
        dc     = 0 if tc == c else (1 if tc > c else -1)
        # move one step at a time (Manhattan)
        if dr != 0:
            self.position = (r + dr, c)
        elif dc != 0:
            self.position = (r, c + dc)

    def __repr__(self) -> str:
        return (f"FireTruck(id={self.agent_id}, pos={self.position}, "
                f"water={self.water:.1f}/{self.water_max}, "
                f"status={self.status.name})")


# ── Fire-fighting Drone ────────────────────────────────────────────

class FireDrone:
    """
    Aerial suppression asset — single-sortie payload drop.

    Parameters
    ----------
    agent_id : int
    init_pos : Position
    battery_max : float     Maximum battery (normalised units)
    battery_safe : float    Safety threshold → forced return
    battery_dep : float     Minimum battery to accept a dispatch
    payload : float         sigma_k: area suppressed per sortie (m^2)
    fly_cost : float        c_fly: battery consumed per grid cell
    speed : float           Grid cells per time step
    """

    def __init__(
        self,
        agent_id: int,
        init_pos: Position,
        battery_max: float  = 100.0,
        battery_safe: float = 15.0,
        battery_dep: float  = 40.0,
        payload: float      = 20.0,
        fly_cost: float     = 1.0,
        speed: float        = 2.0,
    ) -> None:
        self.agent_id     = agent_id
        self.position     = init_pos
        self.battery_max  = battery_max
        self.battery_safe = battery_safe
        self.battery_dep  = battery_dep
        self.payload      = payload
        self.fly_cost     = fly_cost
        self.speed        = speed

        # mutable state
        self.battery = battery_max
        self.status  = FireDroneStatus.IDLE
        self.target: Optional[Position] = None
        self._drop_done = False   # flag: payload released this step

    # ── properties ──────────────────────────────────────────────────

    @property
    def is_idle(self) -> bool:
        return self.status == FireDroneStatus.IDLE

    @property
    def can_dispatch(self) -> bool:
        return self.battery >= self.battery_dep

    @property
    def needs_charging(self) -> bool:
        return self.battery < self.battery_safe

    # ── action execution ─────────────────────────────────────────────

    def assign(self, target: Position) -> None:
        self.target     = target
        self.status     = FireDroneStatus.FLYING
        self._drop_done = False

    def assign_charging(self, depot: Position) -> None:
        self.target = depot
        self.status = FireDroneStatus.CHARGING

    def step(self, dt: float = 1.0) -> float:
        """
        Advance the drone by one time step.

        Returns
        -------
        suppressed : float
            Payload dropped this step (0 unless arriving at target).
        """
        suppressed  = 0.0
        self._drop_done = False

        if self.status == FireDroneStatus.FLYING:
            dist = self._manhattan(self.position, self.target)
            self.battery = max(0.0, self.battery - self.fly_cost * dist)
            self._move_toward_target()
            if self.position == self.target:
                # drop payload upon arrival
                suppressed      = self.payload
                self._drop_done = True
                self.status     = FireDroneStatus.IDLE
                self.target     = None

        elif self.status == FireDroneStatus.CHARGING:
            self._move_toward_target()
            if self.position == self.target:
                self.battery = self.battery_max
                self.status  = FireDroneStatus.IDLE
                self.target  = None

        return suppressed

    def _move_toward_target(self) -> None:
        if self.target is None:
            return
        r, c   = self.position
        tr, tc = self.target
        dr     = 0 if tr == r else (1 if tr > r else -1)
        dc     = 0 if tc == c else (1 if tc > c else -1)
        if dr != 0:
            self.position = (r + dr, c)
        elif dc != 0:
            self.position = (r, c + dc)

    @staticmethod
    def _manhattan(a: Position, b: Position) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def __repr__(self) -> str:
        return (f"FireDrone(id={self.agent_id}, pos={self.position}, "
                f"battery={self.battery:.1f}/{self.battery_max}, "
                f"status={self.status.name})")


# ── Patrol Drone ───────────────────────────────────────────────────

class PatrolDrone:
    """
    Reconnaissance asset — no suppression capability.

    Parameters
    ----------
    agent_id : int
    init_pos : Position
    battery_max : float
    battery_safe : float    Threshold → forced charging
    fly_cost : float        Battery per grid cell
    detect_base_prob : float  Base detection probability (vis=1)
    speed : float
    """

    def __init__(
        self,
        agent_id: int,
        init_pos: Position,
        battery_max: float       = 100.0,
        battery_safe: float      = 15.0,
        fly_cost: float          = 0.8,
        detect_base_prob: float  = 0.95,
        speed: float             = 2.5,
    ) -> None:
        self.agent_id         = agent_id
        self.position         = init_pos
        self.battery_max      = battery_max
        self.battery_safe     = battery_safe
        self.fly_cost         = fly_cost
        self.detect_base_prob = detect_base_prob
        self.speed            = speed

        # mutable state
        self.battery = battery_max
        self.status  = PatrolDroneStatus.IDLE
        self.target: Optional[Position] = None

    # ── properties ──────────────────────────────────────────────────

    @property
    def is_idle(self) -> bool:
        return self.status == PatrolDroneStatus.IDLE

    @property
    def needs_charging(self) -> bool:
        return self.battery < self.battery_safe

    # ── action execution ─────────────────────────────────────────────

    def assign_patrol(self, target: Position) -> None:
        self.target = target
        self.status = PatrolDroneStatus.PATROLLING

    def assign_charging(self, depot: Position) -> None:
        self.target = depot
        self.status = PatrolDroneStatus.CHARGING

    def step(self, visibility: float = 1.0) -> Optional[Position]:
        """
        Advance the patrol drone by one time step.

        Parameters
        ----------
        visibility : float
            Current visibility coefficient in [0, 1];
            scales detection probability.

        Returns
        -------
        detected_cell : Optional[Position]
            The cell just inspected if the drone arrived this step,
            else None.  The *caller* queries the environment to
            determine whether that cell is actually on fire.
        """
        arrived_at: Optional[Position] = None

        if self.status == PatrolDroneStatus.PATROLLING:
            dist = abs(self.position[0] - self.target[0]) + \
                   abs(self.position[1] - self.target[1])
            self.battery = max(0.0, self.battery - self.fly_cost * dist)
            self._move_toward_target()
            if self.position == self.target:
                arrived_at  = self.target
                self.status = PatrolDroneStatus.IDLE
                self.target = None

        elif self.status == PatrolDroneStatus.CHARGING:
            self._move_toward_target()
            if self.position == self.target:
                self.battery = self.battery_max
                self.status  = PatrolDroneStatus.IDLE
                self.target  = None

        return arrived_at

    def detection_prob(self, visibility: float = 1.0) -> float:
        """Effective detection probability given current visibility."""
        return self.detect_base_prob * visibility

    def _move_toward_target(self) -> None:
        if self.target is None:
            return
        r, c   = self.position
        tr, tc = self.target
        dr     = 0 if tr == r else (1 if tr > r else -1)
        dc     = 0 if tc == c else (1 if tc > c else -1)
        if dr != 0:
            self.position = (r + dr, c)
        elif dc != 0:
            self.position = (r, c + dc)

    def __repr__(self) -> str:
        return (f"PatrolDrone(id={self.agent_id}, pos={self.position}, "
                f"battery={self.battery:.1f}/{self.battery_max}, "
                f"status={self.status.name})")
