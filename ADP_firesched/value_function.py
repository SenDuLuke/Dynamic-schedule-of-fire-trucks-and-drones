"""
value_function.py
-----------------
LinearVFA   : linear value function approximation V̂(S;θ) = θᵀφ(S)
ReplayBuffer: fixed-size FIFO buffer storing (φ, reward, φ_next) tuples
"""

from __future__ import annotations
import numpy as np
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ── Experience tuple ──────────────────────────────────────────────

@dataclass
class Experience:
    phi      : np.ndarray   # feature vector of S_k
    reward   : float        # R(S_k, x_k)
    phi_next : np.ndarray   # feature vector of S_{k+1}
    done     : bool         # terminal step flag


# ── Replay Buffer ─────────────────────────────────────────────────

class ReplayBuffer:
    """
    FIFO replay buffer with fixed capacity.
    Oldest experiences are discarded when full (matches Wu et al. 2024).

    Parameters
    ----------
    capacity : int   Maximum number of stored experiences
    """

    def __init__(self, capacity: int = 10_000) -> None:
        self._buffer: deque[Experience] = deque(maxlen=capacity)

    def add(self, exp: Experience) -> None:
        self._buffer.append(exp)

    def sample(self, batch_size: int) -> List[Experience]:
        """Uniform random sample without replacement."""
        idx = np.random.choice(len(self._buffer), size=batch_size,
                               replace=False)
        buf = list(self._buffer)
        return [buf[i] for i in idx]

    def __len__(self) -> int:
        return len(self._buffer)

    def is_ready(self, min_size: int = 64) -> bool:
        return len(self) >= min_size


# ── Linear Value Function Approximation ──────────────────────────

class LinearVFA:
    """
    V̂(S; θ) = θᵀ φ(S)

    TD(λ=0) update rule (one-step TD):
        δ   = R + γ * V̂(S') - V̂(S)
        θ  ← θ + α * δ * φ(S)

    Three step-size rules supported:
      'fixed'    : α_l = α  (constant)
      'harmonic' : α_l = α₀ / (α₀ + l)
      'bakf'     : Bias-Adjusted Kalman Filter (Powell 2007)

    Parameters
    ----------
    n_features   : int    Dimension of feature vector
    gamma        : float  Discount factor
    alpha        : float  Base step size
    stepsize_rule: str    'fixed' | 'harmonic' | 'bakf'
    """

    def __init__(
        self,
        n_features    : int,
        gamma         : float = 0.97,
        alpha         : float = 0.1,
        stepsize_rule : str   = 'harmonic',
    ) -> None:
        self.n_features    = n_features
        self.gamma         = gamma
        self.alpha0        = alpha
        self.stepsize_rule = stepsize_rule

        # parameter vector initialised to zero (myopic start)
        self.theta = np.zeros(n_features, dtype=np.float64)

        # BAKF state
        self._iteration    = 0
        self._bias_est     = 0.0      # β_l
        self._var_est      = 1.0      # σ²_l

    # ── value estimation ──────────────────────────────────────────

    def value(self, phi: np.ndarray) -> float:
        """V̂(S) = θᵀ φ"""
        return float(self.theta @ phi)

    def value_batch(self, phis: np.ndarray) -> np.ndarray:
        """Vectorised: returns shape (batch,)"""
        return phis @ self.theta

    # ── TD update (single experience) ────────────────────────────

    def update(self, exp: Experience) -> float:
        """
        Apply one TD(0) step.
        Returns the TD error δ for diagnostics.
        """
        v_s  = self.value(exp.phi)
        v_s2 = 0.0 if exp.done else self.value(exp.phi_next)
        delta = exp.reward + self.gamma * v_s2 - v_s

        alpha = self._get_stepsize(delta)

        # clip delta to prevent exploding updates
        delta_clipped = float(np.clip(delta, -10.0, 10.0))
        update = alpha * delta_clipped * exp.phi

        # clip the update norm for additional safety
        update_norm = float(np.linalg.norm(update))
        if update_norm > 1.0:
            update = update / update_norm

        self.theta += update

        # clip theta to prevent overflow
        self.theta = np.clip(self.theta, -1e4, 1e4)

        self._iteration += 1
        return delta

    # ── batch update from replay buffer ──────────────────────────

    def batch_update(
        self,
        buffer    : ReplayBuffer,
        batch_size: int = 64,
        n_steps   : int = 1,
    ) -> float:
        """
        Sample `batch_size` experiences and apply `n_steps` TD updates.
        Returns mean absolute TD error.
        """
        if not buffer.is_ready(batch_size):
            return 0.0

        total_err = 0.0
        for _ in range(n_steps):
            batch = buffer.sample(batch_size)
            for exp in batch:
                err = self.update(exp)
                total_err += abs(err)
        return total_err / (n_steps * batch_size)

    # ── step size rules ──────────────────────────────────────────

    def _get_stepsize(self, v_hat_new: float) -> float:
        l = self._iteration + 1   # 1-based

        if self.stepsize_rule == 'fixed':
            return self.alpha0

        elif self.stepsize_rule == 'harmonic':
            return self.alpha0 / (self.alpha0 + l)

        elif self.stepsize_rule == 'bakf':
            # α_l = 1 - σ²_l / (σ²_l + β²_l + 1e-8)
            # then update bias and variance estimates
            sigma2 = self._var_est
            beta   = self._bias_est
            alpha  = 1.0 - sigma2 / (sigma2 + beta**2 + 1e-8)
            alpha  = float(np.clip(alpha, 1e-4, 1.0))

            # update estimates
            v_prev = self.value(np.zeros(self.n_features))  # placeholder
            self._bias_est = (1.0 - alpha) * beta \
                           + alpha * (v_hat_new - v_prev)
            self._var_est  = (1.0 - alpha)**2 * sigma2 \
                           + alpha**2 * sigma2
            return alpha

        else:
            raise ValueError(f"Unknown stepsize rule: {self.stepsize_rule}")

    # ── persistence ──────────────────────────────────────────────

    def save(self, path: str) -> None:
        np.save(path, self.theta)

    def load(self, path: str) -> None:
        self.theta = np.load(path)

    def __repr__(self) -> str:
        return (f"LinearVFA(n={self.n_features}, "
                f"rule={self.stepsize_rule}, "
                f"iter={self._iteration})")
