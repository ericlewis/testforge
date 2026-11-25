"""Tests for DDP rank-synced length-aligned batching and dynamic token packing."""

from __future__ import annotations

from dataclasses import dataclass
import random
import unittest

from testforge.training.train_from_scratch import build_bucketed_batches


@dataclass
class _DummySeq:
    unpadded_len: int


@dataclass
class _DummyItem:
    item_id: int
    seq: _DummySeq


class RankSyncedBatchingTests(unittest.TestCase):
    def _make_rank_items(self, world_size: int = 8, n_per_rank: int = 1200) -> list[list[_DummyItem]]:
        rng = random.Random(1234)
        out: list[list[_DummyItem]] = []
        for r in range(world_size):
            items: list[_DummyItem] = []
            for j in range(n_per_rank):
                # Skewed realistic mix: mostly 128..1024 with a 15% long tail up to 8192
                if rng.random() < 0.15:
                    ln = rng.randint(2048, 8192)
                else:
                    ln = rng.randint(128, 1024)
                items.append(_DummyItem(item_id=r * n_per_rank + j, seq=_DummySeq(unpadded_len=ln)))
            out.append(items)
        return out

    def test_ddp_rank_token_balance_improves_dramatically(self) -> None:
        rank_items = self._make_rank_items()
        world_size = len(rank_items)

        # Unsynced (different shuffle seed per rank, no sync_seed)
        unsynced = [
            build_bucketed_batches(items, 8, shuffle=True, seed=2000 + r, sync_seed=None)
            for r, items in enumerate(rank_items)
        ]
        # Rank-synced + token-budgeted
        synced_raw = [
            build_bucketed_batches(
                items, 8, shuffle=True, seed=2000 + r, sync_seed=None, max_tokens_per_batch=32768
            )
            for r, items in enumerate(rank_items)
        ]
        min_mb = min(len(b) for b in synced_raw)
        synced = [
            build_bucketed_batches(
                items,
                8,
                shuffle=True,
                seed=2000 + r,
                sync_seed=2000,
                max_tokens_per_batch=32768,
                target_batches=min_mb,
            )
            for r, items in enumerate(rank_items)
        ]

        def avg_straggler_ratio(per_rank_batches: list[list[list[_DummyItem]]]) -> float:
            n_steps = min(len(b) for b in per_rank_batches)
            ratios = []
            for k in range(n_steps):
                costs = [
                    max(it.seq.unpadded_len for it in per_rank_batches[r][k]) * len(per_rank_batches[r][k])
                    for r in range(world_size)
                ]
                mean_c = sum(costs) / world_size
                ratios.append(max(costs) / max(1.0, mean_c))
            return sum(ratios) / len(ratios)

        unsynced_ratio = avg_straggler_ratio(unsynced)
        synced_ratio = avg_straggler_ratio(synced)
        self.assertGreater(unsynced_ratio, 1.8)
        self.assertLessEqual(synced_ratio, 1.15)

    def test_token_budget_and_item_preservation(self) -> None:
        rank_items = self._make_rank_items(world_size=1, n_per_rank=800)[0]
        batches = build_bucketed_batches(
            rank_items, 8, shuffle=True, seed=77, sync_seed=77, max_tokens_per_batch=32768
        )
        seen_ids = [it.item_id for b in batches for it in b]
        self.assertEqual(len(seen_ids), len(rank_items))
        self.assertEqual(set(seen_ids), {it.item_id for it in rank_items})
        for b in batches:
            if len(b) > 1:
                aligned = max(((it.seq.unpadded_len + 63) // 64) * 64 for it in b)
                self.assertLessEqual(aligned * len(b), 32768)


if __name__ == "__main__":
    unittest.main()
