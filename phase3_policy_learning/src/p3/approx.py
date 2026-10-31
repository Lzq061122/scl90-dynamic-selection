"""Function-approximation entry for the 90-item sequential decision problem.

This module is preparation only.  It encodes a visible state, builds the frozen
92-action mask, runs one single-action TD update with a target network, and keeps
every resource in a counter that stops at the first limit.  It does **not** read
the questionnaire: any real-data path needs an explicit caller-supplied array,
and the probing script in this delivery only feeds the three-item toy tasks into
the 90-item encoding with the other 87 ASK actions masked out.

Frozen candidate (from the review, not tuned here): 180 inputs
``[mask(90), masked_score(90)/4]``, one hidden layer of 64 ReLU units, 92 outputs,
online/target networks of identical shape, squared loss, Adam ``lr=1e-3``,
replay 20,000, one gradient step per four environment transitions, target sync
every 500 updates, epsilon linear 1 -> .1 over the first 2,000 episodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - the entry stays importable without torch
    torch = None
    nn = None

from .constants import MAX_ANSWER, N_ITEMS
from .state import VisibleState

STATE_DIM = 2 * N_ITEMS
N_ACTIONS = N_ITEMS + 2
HIDDEN = 64

ID_STOP_POS = N_ITEMS
ID_STOP_NEG = N_ITEMS + 1

LEARNING_RATE = 1e-3
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
REPLAY_CAPACITY = 20_000
GRADIENT_EVERY = 4
TARGET_SYNC_EVERY = 500
EPSILON_START = 1.0
EPSILON_END = 0.1
EPSILON_DECAY_EPISODES = 2_000

PROBE_MAX_EPISODES = 5_000
PROBE_MAX_ASKS = 15_000
PROBE_WALL_SECONDS = 300.0


class ApproxError(ValueError):
    """Refused configuration or action; never repaired silently."""


def encode_state(state: VisibleState) -> np.ndarray:
    """180 floats: the mask, then the answered scores divided by the max score."""
    mask = np.asarray(state.mask, dtype=np.float32)
    values = np.asarray(state.values, dtype=np.float32)
    scores = np.where(values < 0, 0.0, values / float(MAX_ANSWER)).astype(np.float32)
    return np.concatenate([mask, scores])


def action_mask(
    state: VisibleState, *, allowed_items: tuple[int, ...] | None = None, budget: int = 40
) -> np.ndarray:
    """The frozen 92-way legality mask; an illegal action can never be chosen."""
    mask = np.zeros(N_ACTIONS, dtype=bool)
    if allowed_items is None:
        allowed_items = tuple(range(1, len(state.mask) + 1))
    if state.n_answered < budget:
        for item in allowed_items:
            if 1 <= item <= len(state.mask) and not state.is_answered(item):
                mask[item - 1] = True
    mask[ID_STOP_POS] = True
    mask[ID_STOP_NEG] = True
    return mask


@dataclass
class Budget:
    """First limit wins; every counter is independent and never reset."""

    max_episodes: int = PROBE_MAX_EPISODES
    max_asks: int = PROBE_MAX_ASKS
    max_transitions: int | None = None
    max_gradients: int | None = None
    wall_seconds: float = PROBE_WALL_SECONDS
    episodes: int = 0
    asks: int = 0
    transitions: int = 0
    gradients: int = 0
    rewards: int = 0
    stopped_by: str | None = None
    started: float = field(default_factory=__import__("time").monotonic)

    def elapsed(self) -> float:
        import time

        return time.monotonic() - self.started

    def stop(self, reason: str) -> None:
        if self.stopped_by is None:
            self.stopped_by = reason

    def check(self) -> bool:
        """Return False once any *work* limit is reached, recording the first reason.

        ``max_gradients`` is deliberately not part of this check: it is the
        permission to update, not a reason to stop reading.  A zero-update run
        must still be able to walk the whole scripted trajectory.
        """
        if self.stopped_by is not None:
            return False
        if self.episodes >= self.max_episodes:
            self.stop("episodes")
        elif self.asks >= self.max_asks:
            self.stop("asks")
        elif self.max_transitions is not None and self.transitions >= self.max_transitions:
            self.stop("transitions")
        elif self.elapsed() >= self.wall_seconds:
            self.stop("wall")
        return self.stopped_by is None

    def may_update(self) -> bool:
        """Whether one more gradient step is still inside the gradient cap."""
        if self.max_gradients is None:
            return True
        if self.gradients >= self.max_gradients:
            self.stop("gradients")
            return False
        return True

    def charge_episode(self) -> None:
        self.episodes += 1

    def charge_ask(self) -> None:
        self.asks += 1

    def charge_transition(self) -> None:
        self.transitions += 1

    def charge_gradient(self) -> None:
        self.gradients += 1


def epsilon_at(episode: int) -> float:
    """Linear decay from EPSILON_START to EPSILON_END over the first episodes."""
    if episode <= 0:
        return EPSILON_START
    if episode >= EPSILON_DECAY_EPISODES:
        return EPSILON_END
    frac = episode / float(EPSILON_DECAY_EPISODES)
    return float(EPSILON_START + (EPSILON_END - EPSILON_START) * frac)


@dataclass(frozen=True)
class Transition:
    """One executed transition. Only this action ever carries a TD target."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_mask: np.ndarray


if nn is not None:

    class QNetwork(nn.Module):
        """180 -> 64 ReLU -> 92; the frozen candidate, never searched here."""

        def __init__(
            self,
            state_dim: int = STATE_DIM,
            hidden: int = HIDDEN,
            n_actions: int = N_ACTIONS,
        ) -> None:
            super().__init__()
            self.fc1 = nn.Linear(state_dim, hidden)
            self.fc2 = nn.Linear(hidden, n_actions)

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    class ApproxAgent:
        """Online/target pair with single-action TD updates and frozen limits."""

        def __init__(
            self,
            *,
            seed: int = 20261103,
            state_dim: int = STATE_DIM,
            hidden: int = HIDDEN,
            n_actions: int = N_ACTIONS,
            learning_rate: float = LEARNING_RATE,
            gamma: float = 1.0,
            replay_capacity: int = REPLAY_CAPACITY,
            batch_size: int = 64,
            gradient_every: int = GRADIENT_EVERY,
            sync_every: int = TARGET_SYNC_EVERY,
        ) -> None:
            if batch_size < 1 or gradient_every < 1 or sync_every < 1:
                raise ApproxError("batch/gradient/sync sizes must be positive")
            torch.manual_seed(int(seed))
            self.seed = int(seed)
            self.state_dim = int(state_dim)
            self.hidden = int(hidden)
            self.n_actions = int(n_actions)
            self.gamma = float(gamma)
            self.batch_size = int(batch_size)
            self.gradient_every = int(gradient_every)
            self.sync_every = int(sync_every)
            self.online = QNetwork(state_dim, hidden, n_actions)
            self.target = QNetwork(state_dim, hidden, n_actions)
            self.target.load_state_dict(self.online.state_dict())
            for param in self.target.parameters():
                param.requires_grad_(False)
            self.optimizer = torch.optim.Adam(
                self.online.parameters(), lr=learning_rate, betas=ADAM_BETAS, eps=ADAM_EPS
            )
            self.replay_capacity = int(replay_capacity)
            self._buffer: list[Transition] = []
            self._cursor = 0
            self.transitions = 0
            self.updates = 0
            self.syncs = 0

        def q_values(self, encoded: np.ndarray, *, target: bool = False) -> np.ndarray:
            net = self.target if target else self.online
            with torch.no_grad():
                batch = torch.as_tensor(np.asarray(encoded, dtype=np.float32))
                if batch.ndim == 1:
                    batch = batch.unsqueeze(0)
                out = net(batch)
            return out.detach().cpu().numpy()

        def select(
            self,
            encoded: np.ndarray,
            mask: np.ndarray,
            *,
            epsilon: float,
            rng: np.random.Generator,
        ) -> int:
            """Masked epsilon-greedy; an illegal action can never be returned."""
            legal = np.flatnonzero(np.asarray(mask, dtype=bool))
            if legal.size == 0:
                raise ApproxError("no legal action in this state")
            if rng.random() < float(epsilon):
                return int(legal[rng.integers(legal.size)])
            q = self.q_values(encoded)[0]
            return int(legal[np.argmax(q[legal])])

        def remember(self, transition: Transition) -> None:
            if len(self._buffer) < self.replay_capacity:
                self._buffer.append(transition)
            else:
                self._buffer[self._cursor] = transition
                self._cursor = (self._cursor + 1) % self.replay_capacity
            self.transitions += 1

        def maybe_update(self, budget: Budget) -> bool:
            """One gradient step every ``gradient_every`` transitions, never past budget."""
            if self.transitions == 0 or self.transitions % self.gradient_every != 0:
                return False
            if len(self._buffer) < self.batch_size:
                return False
            if not budget.check():
                return False
            if not budget.may_update():
                return False
            self._update_once()
            budget.charge_gradient()
            return True

        def td_targets(self, batch: list[Transition]) -> np.ndarray:
            """TD targets for one batch.

            A terminal sample targets exactly its reward: the bootstrap branch is
            decided by ``done``, never by multiplying ``(1 - done)`` into a
            possibly non-finite max, so an all-false ``next_mask`` cannot leak
            ``0 * -inf`` into the target.  A non-terminal sample with no legal
            next action is an error rather than a silent zero bootstrap.
            """
            next_states = torch.as_tensor(
                np.stack([t.next_state for t in batch]), dtype=torch.float32
            )
            rewards = torch.as_tensor([t.reward for t in batch], dtype=torch.float32)
            dones = torch.as_tensor([t.done for t in batch], dtype=torch.bool)
            next_masks = torch.as_tensor(
                np.stack([t.next_mask for t in batch]), dtype=torch.bool
            )
            with torch.no_grad():
                q_next = self.target(next_states)
                q_next = q_next.masked_fill(~next_masks, float("-inf"))
                best_next = q_next.max(dim=1).values
                if bool(torch.any(~dones & ~torch.isfinite(best_next))):
                    raise ApproxError(
                        "non-terminal sample has no legal next action"
                    )
                zero = torch.zeros_like(best_next)
                bootstrap = torch.where(dones, zero, best_next)
                targets = rewards + self.gamma * bootstrap
            return targets.detach().numpy()

        def _update_once(self) -> None:
            import random as _random

            rng = _random.Random(self.seed + self.updates)
            batch = rng.sample(self._buffer, self.batch_size)
            states = torch.as_tensor(np.stack([t.state for t in batch]), dtype=torch.float32)
            actions = torch.as_tensor([t.action for t in batch], dtype=torch.int64)

            q_all = self.online(states)
            q_taken = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)
            targets = torch.as_tensor(self.td_targets(batch), dtype=torch.float32)
            loss = torch.mean((q_taken - targets) ** 2)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            self.updates += 1
            if self.updates % self.sync_every == 0:
                self.sync_target()

        def sync_target(self) -> None:
            self.target.load_state_dict(self.online.state_dict())
            for param in self.target.parameters():
                param.requires_grad_(False)
            self.syncs += 1

        def state_dicts(self) -> dict:
            return {
                "online": self.online.state_dict(),
                "target": self.target.state_dict(),
                "config": {
                    "seed": self.seed,
                    "state_dim": self.state_dim,
                    "hidden": self.hidden,
                    "n_actions": self.n_actions,
                    "gamma": self.gamma,
                    "batch_size": self.batch_size,
                    "gradient_every": self.gradient_every,
                    "sync_every": self.sync_every,
                },
                "counters": {
                    "transitions": self.transitions,
                    "updates": self.updates,
                    "syncs": self.syncs,
                },
            }

        def save(self, path, *, extra: dict | None = None) -> None:
            payload = self.state_dicts()
            if extra:
                payload["extra"] = extra
            torch.save(payload, str(path))

        @classmethod
        def load(cls, path) -> "ApproxAgent":
            payload = torch.load(str(path), weights_only=False)
            config = payload["config"]
            agent = cls(
                seed=config["seed"],
                state_dim=config["state_dim"],
                hidden=config["hidden"],
                n_actions=config["n_actions"],
                gamma=config["gamma"],
                batch_size=config["batch_size"],
                gradient_every=config["gradient_every"],
                sync_every=config["sync_every"],
            )
            agent.online.load_state_dict(payload["online"])
            agent.target.load_state_dict(payload["target"])
            counters = payload.get("counters", {})
            agent.transitions = int(counters.get("transitions", 0))
            agent.updates = int(counters.get("updates", 0))
            agent.syncs = int(counters.get("syncs", 0))
            return agent

        def parameter_fingerprint(self) -> str:
            import hashlib

            digest = hashlib.sha256()
            for param in self.online.parameters():
                digest.update(param.detach().cpu().numpy().tobytes())
            return digest.hexdigest()
