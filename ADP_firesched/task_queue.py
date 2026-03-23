"""
task_queue.py
-------------
GlobalTaskQueue: single shared priority queue for all known active
fire tasks, with resource-type labels.

Each Task carries:
  - cell position
  - priority score  (computed from fire area, spread rate, wait time)
  - resource type   ('truck', 'drone', or 'both')
  - discovery time  (for wait-time component of priority)
"""

from __future__ import annotations
import heapq
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple


# ── Resource type label ────────────────────────────────────────────

class ResourceType(Enum):
    TRUCK = "truck"   # ground-accessible only
    DRONE = "drone"   # aerial-only (inaccessible to trucks)
    BOTH  = "both"    # either type can serve


# ── Task ──────────────────────────────────────────────────────────

@dataclass
class Task:
    """
    A single fire-suppression task.

    Attributes
    ----------
    cell : tuple[int,int]       Grid cell (row, col)
    resource_type : ResourceType
    discovery_time : float      Time step when cell was first detected
    priority : float            Computed score; higher = more urgent
    fire_area : float           Current burned area (m^2)
    spread_rate : float         Current spread rate (m^2/step)
    """
    cell           : Tuple[int, int]
    resource_type  : ResourceType
    discovery_time : float
    priority       : float       = 0.0
    fire_area      : float       = 0.0
    spread_rate    : float       = 0.0

    # for heap ordering (min-heap → negate priority)
    def __lt__(self, other: "Task") -> bool:
        return self.priority > other.priority   # higher priority first


# ── Priority formula ──────────────────────────────────────────────

def compute_priority(
    fire_area    : float,
    spread_rate  : float,
    discovery_time: float,
    current_time : float,
    phi_max      : float = 1000.0,
    delta_max    : float = 50.0,
    w1: float = 0.4,
    w2: float = 0.4,
    w3: float = 0.2,
) -> float:
    """
    Pri_g = w1 * (phi_g / phi_max)
          + w2 * (delta_g / delta_max)
          + w3 * 1 / (1 + tau_disc)

    where tau_disc = current_time - discovery_time.
    """
    severity = fire_area   / phi_max
    urgency  = spread_rate / delta_max
    wait     = 1.0 / (1.0 + (current_time - discovery_time))
    return w1 * severity + w2 * urgency + w3 * wait


# ── Global Task Queue ─────────────────────────────────────────────

class GlobalTaskQueue:
    """
    Single priority-ordered queue shared across all dispatchers.

    Internally uses a heap for O(log n) insertion and O(1) peek.
    Tasks are indexed by cell so duplicates can be updated in place.
    """

    def __init__(self) -> None:
        self._heap: List[Task]                   = []
        self._cells: dict[Tuple[int,int], Task]  = {}   # fast lookup

    # ── insertion / update ────────────────────────────────────────

    def insert_or_update(self, task: Task) -> None:
        """
        Insert a new task or update an existing one for the same cell.
        If the cell already exists, update its priority and fire state.
        """
        if task.cell in self._cells:
            existing = self._cells[task.cell]
            existing.priority    = task.priority
            existing.fire_area   = task.fire_area
            existing.spread_rate = task.spread_rate
            heapq.heapify(self._heap)   # re-heapify after in-place update
        else:
            self._cells[task.cell] = task
            heapq.heappush(self._heap, task)

    # ── removal ───────────────────────────────────────────────────

    def remove(self, cell: Tuple[int, int]) -> None:
        """Remove a task by cell (e.g. fire extinguished)."""
        if cell not in self._cells:
            return
        task = self._cells.pop(cell)
        self._heap.remove(task)
        heapq.heapify(self._heap)

    # ── query ─────────────────────────────────────────────────────

    def peek_top(self) -> Optional[Task]:
        """Return the highest-priority task without removing it."""
        return self._heap[0] if self._heap else None

    def eligible_tasks(
        self,
        resource_type: ResourceType,
        assigned_cells: Optional[set] = None,
    ) -> List[Task]:
        """
        Return tasks compatible with the given resource type,
        sorted by descending priority.

        Parameters
        ----------
        resource_type : ResourceType
            The type of the agent requesting eligible tasks.
        assigned_cells : set, optional
            Cells already assigned this epoch; exclude them.
        """
        excluded = assigned_cells or set()
        result   = []
        for task in self._heap:
            if task.cell in excluded:
                continue
            if resource_type == ResourceType.TRUCK and \
               task.resource_type == ResourceType.DRONE:
                continue
            if resource_type == ResourceType.DRONE and \
               task.resource_type == ResourceType.TRUCK:
                continue
            result.append(task)
        result.sort(key=lambda t: t.priority, reverse=True)
        return result

    def update_priorities(self, current_time: float,
                          phi_max: float = 1000.0,
                          delta_max: float = 50.0) -> None:
        """Recompute priorities for all queued tasks (call each epoch)."""
        for task in self._heap:
            task.priority = compute_priority(
                task.fire_area, task.spread_rate,
                task.discovery_time, current_time,
                phi_max, delta_max,
            )
        heapq.heapify(self._heap)

    # ── helpers ───────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._heap)

    def __contains__(self, cell: Tuple[int, int]) -> bool:
        return cell in self._cells

    def __repr__(self) -> str:
        top = self.peek_top()
        return (f"GlobalTaskQueue(size={len(self)}, "
                f"top={top.cell if top else None})")
