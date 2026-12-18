"""HUNL blueprint training: schedule, checkpoints, strategy lookup.

Schedule (Pluribus-style, in iterations rather than wall-clock minutes):

* Linear CFR: every ``discount_every`` iterations, while fewer than
  ``lcfr_until`` iterations are done, multiply regrets and strategy sums by
  k / (k + 1), where k is the number of intervals so far.
* Regret-based pruning: after ``prune_after`` iterations, a fraction
  ``prune_prob`` of iterations skip actions whose regret is below
  ``prune_threshold`` (never on the river or for terminal actions).
* Regrets are floored at ``regret_floor`` so that pruned actions can recover.

Average strategies are kept for ``avg_streets`` (all streets by default).
Pluribus kept them preflop only and played the current regret-matched
strategy later, but at our table sizes the memory is cheap and it matters:
on the 'small'/200 pipeline run, LBR fell from ~3,200 mbb/hand (current
strategy postflop, 33M-48M iterations) to 1,630 mbb/hand (average strategy
everywhere, 39M iterations).

Checkpoints are single ``.npz`` files, written atomically (temp file then
rename); the newest ``keep`` are kept.  A checkpoint records the tree and
bucket configuration and is refused on load if they don't match.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numba as nb
import numpy as np

from ..abstraction.betting_tree import PRESETS, BettingTree, build_tree
from ..abstraction.buckets import CardAbstraction
from ..abstraction.isomorphism import BINOM
from ..cards import cards_from_str
from ..game import GameConfig
from .flat_mccfr import (
    dummy_card_args, hunl_batch_parallel, hunl_batch_serial, lossless_counts, regret_matching_np,
    seed_numba, table_layout, tree_arrays,
)


@dataclass
class TrainConfig:
    abstraction: str = "small"  # betting_tree.PRESETS key
    cards: str = "data/cards_200.npz"
    avg_streets: tuple[int, ...] = (0, 1, 2, 3)
    batch: int = 20_000  # iterations per parallel batch
    discount_every: int = 1_000_000
    lcfr_until: int = 40_000_000
    prune_after: int = 20_000_000
    prune_prob: float = 0.95
    prune_threshold: float = -3e8
    regret_floor: float = -3.1e8
    threads: int = 0  # 0 = numba default (all cores)
    seed: int = 0
    # Small-deck test game: deal only these cards (e.g. "TsJsQsKsAsThJhQhKhAh")
    # with lossless perfect-recall buckets instead of the card abstraction.
    # Empty = real HUNL.  Used to check the solver against exact exploitability.
    deck: str = ""
    # Stack depth in big blinds (blinds 50/100).  ACPC uses 200; the 6-max
    # target plays about 100.
    stack_bb: int = 200


@dataclass
class Blueprint:
    config: TrainConfig
    tree: BettingTree
    cards: CardAbstraction | None  # None for small-deck test games
    regret: np.ndarray
    ssum: np.ndarray
    off: np.ndarray
    avg_off: np.ndarray
    bucket_counts: tuple
    deck_cards: np.ndarray
    iterations: int = 0
    seconds: float = 0.0
    history: list = field(default_factory=list)

    # ------------------------------------------------------------ setup
    @staticmethod
    def create(config: TrainConfig, cards: CardAbstraction | None = None) -> "Blueprint":
        tree = build_tree(PRESETS[config.abstraction], GameConfig(stack=config.stack_bb * 100))
        if config.deck:
            deck = np.array(sorted(cards_from_str(config.deck)), np.int64)
            cards, counts = None, lossless_counts(len(deck))
        else:
            deck = np.arange(52, dtype=np.int64)
            cards = cards or CardAbstraction.load(config.cards)
            counts = cards.counts
        off, avg_off, n, n_avg = table_layout(tree, counts, config.avg_streets)
        return Blueprint(config, tree, cards, np.zeros(n, np.float32), np.zeros(n_avg, np.float32),
                         off, avg_off, tuple(counts), deck)

    @property
    def lossless(self) -> bool:
        return bool(self.config.deck)

    @property
    def memory_bytes(self) -> int:
        return self.regret.nbytes + self.ssum.nbytes

    # ------------------------------------------------------------ training
    def train(self, *, iterations: int | None = None, seconds: float | None = None,
              checkpoint_dir: str | Path | None = None, checkpoint_every: float = 600.0,
              keep: int = 3, parallel: bool = True, log=print) -> None:
        """Run until ``iterations`` more iterations or ``seconds`` have passed."""
        cfg = self.config
        if cfg.threads:
            nb.set_num_threads(cfg.threads)
        seed_numba(cfg.seed + self.iterations)
        batch_fn = hunl_batch_parallel if parallel else hunl_batch_serial
        arrays = tree_arrays(self.tree)
        card_args = dummy_card_args() if self.lossless else self.cards.numba_args()
        target = self.iterations + iterations if iterations else None
        start = time.time()
        last_ckpt = last_log = start
        while True:
            if target is not None and self.iterations >= target:
                break
            if seconds is not None and time.time() - start >= seconds:
                break
            step = cfg.batch
            if target is not None:
                step = min(step, target - self.iterations)
            # never step over a discount boundary
            if self.iterations < cfg.lcfr_until:
                step = min(step, cfg.discount_every - self.iterations % cfg.discount_every)
            prune_prob = cfg.prune_prob if self.iterations >= cfg.prune_after else 0.0
            t = time.time()
            batch_fn(step, arrays, self.off, self.avg_off, self.regret, self.ssum, card_args,
                     prune_prob, cfg.prune_threshold, cfg.regret_floor,
                     nb.get_num_threads() if parallel else 1,
                     self.deck_cards, self.lossless, BINOM)
            dt = time.time() - t
            self.seconds += dt
            self.iterations += step
            if dt > 5.0 and step <= 100_000:
                # A batch normally takes well under a second: this is the OS
                # paging our tables (memory pressure) or suspending us.
                log(f"  WARNING: batch of {step:,} iterations took {dt:.0f}s (memory pressure?)")
            if self.iterations <= cfg.lcfr_until and self.iterations % cfg.discount_every == 0:
                k = self.iterations // cfg.discount_every
                self.regret *= np.float32(k / (k + 1))
                self.ssum *= np.float32(k / (k + 1))
            now = time.time()
            if now - last_log >= 30 or (target is not None and self.iterations >= target):
                rate = self.iterations / max(self.seconds, 1e-9)
                log(f"  it {self.iterations:>12,d}  {rate / 1e3:7.1f}k it/s  elapsed {self.seconds:7.0f}s")
                self.history.append((self.iterations, self.seconds))
                last_log = now
            if checkpoint_dir and now - last_ckpt >= checkpoint_every:
                self.save_checkpoint(checkpoint_dir, keep=keep)
                last_ckpt = now
        if checkpoint_dir:
            self.save_checkpoint(checkpoint_dir, keep=keep)

    # ------------------------------------------------------------ strategy
    def strategy(self, node: int, bucket: int, average: bool = True) -> np.ndarray:
        """Action probabilities at ``node`` for ``bucket``.

        Uses the average strategy where tracked (and non-empty), otherwise
        the current regret-matched strategy.
        """
        k = int(self.tree.num_children[node])
        if average and self.avg_off[node] >= 0:
            base = self.avg_off[node] + bucket * k
            w = self.ssum[base : base + k].astype(np.float64)
            if w.sum() > 0:
                return w / w.sum()
        base = self.off[node] + bucket * k
        return regret_matching_np(self.regret[base : base + k].astype(np.float64))

    def strategy_rows(self, node: int, buckets: np.ndarray, average: bool = True) -> np.ndarray:
        """Vectorised ``strategy``: (len(buckets), k) probabilities."""
        k = int(self.tree.num_children[node])
        cols = np.arange(k)
        cur = regret_matching_np(self.regret[self.off[node] + buckets[:, None] * k + cols].astype(np.float64))
        if not average or self.avg_off[node] < 0:
            return cur
        w = self.ssum[self.avg_off[node] + buckets[:, None] * k + cols].astype(np.float64)
        tot = w.sum(axis=1, keepdims=True)
        return np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), cur)

    # ------------------------------------------------------------ io
    def _fingerprint(self) -> dict:
        fp = {"abstraction": self.config.abstraction, "nodes": self.tree.num_nodes,
              "buckets": list(self.bucket_counts), "avg_streets": list(self.config.avg_streets),
              "regret_size": int(self.regret.size)}
        if self.config.deck:  # only present for test games, so old checkpoints still load
            fp["deck"] = self.config.deck
        return fp

    def save_checkpoint(self, directory: str | Path, keep: int = 3) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"blueprint_{self.iterations:012d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        meta = {"config": asdict(self.config), "fingerprint": self._fingerprint(),
                "iterations": self.iterations, "seconds": self.seconds, "history": self.history}
        np.savez(tmp, regret=self.regret, ssum=self.ssum, meta=json.dumps(meta))
        os.replace(tmp, path)
        for old in sorted(d.glob("blueprint_*.npz"))[:-keep]:
            if not old.name.endswith(".tmp.npz"):
                old.unlink()
        return path

    @staticmethod
    def load(path: str | Path, cards: CardAbstraction | None = None) -> "Blueprint":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        cfg = meta["config"]
        cfg["avg_streets"] = tuple(cfg["avg_streets"])
        bp = Blueprint.create(TrainConfig(**cfg), cards)
        if bp._fingerprint() != meta["fingerprint"]:
            raise ValueError(f"checkpoint {path} does not match current tree/buckets: "
                             f"{meta['fingerprint']} vs {bp._fingerprint()}")
        bp.regret[:] = z["regret"]
        bp.ssum[:] = z["ssum"]
        bp.iterations = meta["iterations"]
        bp.seconds = meta["seconds"]
        bp.history = [tuple(h) for h in meta["history"]]
        return bp

    @staticmethod
    def latest(directory: str | Path) -> Path | None:
        files = sorted(Path(directory).glob("blueprint_*.npz"))
        files = [f for f in files if not f.name.endswith(".tmp.npz")]
        return files[-1] if files else None
