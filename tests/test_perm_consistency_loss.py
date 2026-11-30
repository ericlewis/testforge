from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from testforge.core.types import DecisionQuestion, OptionSpec
from testforge.training.losses import perm_consistency_kl_loss
from testforge.training.train_from_scratch import (
    build_bucketed_batches,
    collate_tree_batch,
    pretokenize_examples,
)


class _DummyTokenizer:
    pad_token_id = 0
    sep_token_id = 1
    bos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [10 + (ord(c) % 80) for c in text] or [10]


def test_perm_consistency_kl_loss_zero_and_gradient() -> None:
    # Two pairs: K=2 (rows 0, 1) and K=3 (rows 2, 3), row 4 unpaired (pid=-1).
    # Note row 0 & 1 agree under permutation [1, 0], so pair 1 contributes 0.
    # Row 2 & 3 disagree on K=3, so pair 2 contributes > 0 with non-zero gradients.
    logits = torch.tensor(
        [
            [2.0, -1.0, 0.0],
            [-1.0, 2.0, 0.0],
            [2.5, 0.2, -1.0],
            [0.1, -0.5, 1.8],
            [0.3, 0.4, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    q_num_opts = torch.tensor([2, 2, 3, 3, 2], dtype=torch.long)
    perm_pair_ids = torch.tensor([7, 7, 9, 9, -1], dtype=torch.long)
    perm_orig_idx = torch.tensor(
        [
            [0, 1, 0],
            [1, 0, 0],
            [0, 1, 2],
            [2, 0, 1],
            [0, 0, 0],
        ],
        dtype=torch.long,
    )

    loss, n_pairs = perm_consistency_kl_loss(logits, q_num_opts, perm_pair_ids, perm_orig_idx, tau=1.5)
    assert n_pairs == 2
    assert float(loss.item()) > 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))
    assert float(logits.grad[0].abs().sum().item()) < 1e-6
    assert float(logits.grad[2].abs().sum().item()) > 1e-4
    assert float(logits.grad[3].abs().sum().item()) > 1e-4
    assert float(logits.grad[4].abs().sum().item()) == 0.0


def test_perm_consistency_kl_loss_exact_five_way_symmetry() -> None:
    base = torch.tensor([3.0, 1.2, -0.4, 0.8, -1.5], dtype=torch.float32)
    perm_a = [3, 0, 4, 1, 2]
    perm_b = [2, 4, 1, 0, 3]
    logits = torch.stack([base[perm_a], base[perm_b]]).requires_grad_(True)
    loss, n_pairs = perm_consistency_kl_loss(
        logits,
        torch.tensor([5, 5], dtype=torch.long),
        torch.tensor([10, 10], dtype=torch.long),
        torch.tensor([perm_a, perm_b], dtype=torch.long),
        tau=1.0,
    )
    assert n_pairs == 1
    assert abs(float(loss.item())) < 1e-6


def test_perm_twin_colocation_and_collation() -> None:
    tok = _DummyTokenizer()
    examples = []
    for i in range(6):
        q = DecisionQuestion(
            qid="q",
            kind="choice",
            prompt=f"Pick best option {i}",
            options=[OptionSpec(f"opt_{j}", f"choice text {i}_{j}") for j in range(4)],
            target_probs=[1.0 if j == (i % 4) else 0.0 for j in range(4)],
        )
        examples.append(
            {
                "id": f"ex_{i}",
                "state_text": f"state context {i}",
                "question": q,
                "teacher_probs": [0.7, 0.1, 0.1, 0.1] if i == 0 else [0.1, 0.7, 0.1, 0.1],
            }
        )

    # Without perm_consistency_frac, no twin fields are emitted.
    plain_items, _ = pretokenize_examples(
        examples, tok, max_seq_len=512, pad_token_id=0, sep_token_id=1, bos_token_id=2, perm_consistency_frac=0.0
    )
    plain_batch = collate_tree_batch(plain_items[:3], local_window_radius=128, pad_token_id=0, attention_mode="flat", skip_dense_masks=True, device=torch.device("cpu"))
    assert "perm_pair_ids" not in plain_batch

    # With perm_consistency_frac=1.0, every item pairs with a twin in the same microbatch and aligns canonically.
    pair_items, _ = pretokenize_examples(
        examples,
        tok,
        max_seq_len=512,
        pad_token_id=0,
        sep_token_id=1,
        bos_token_id=2,
        permute_choice_options=True,
        seed=77,
        perm_consistency_frac=1.0,
    )
    assert all(it.perm_twin is not None for it in pair_items)
    batches = build_bucketed_batches(pair_items, batch_size=2, shuffle=True, seed=77, max_tokens_per_batch=1024)
    for grp in batches:
        batch = collate_tree_batch(
            grp,
            local_window_radius=128,
            pad_token_id=0,
            attention_mode="flat",
            skip_dense_masks=True,
            device=torch.device("cpu"),
        )
        assert "perm_pair_ids" in batch and "perm_orig_idx" in batch
        pids = batch["perm_pair_ids"].tolist()
        counts = {pid: pids.count(pid) for pid in set(pids) if pid >= 0}
        assert counts and all(c == 2 for c in counts.values())

        # Canonical scatter of permuted targets/teacher_probs must match identically between primary and twin.
        for pid in counts:
            r1, r2 = [r for r, p in enumerate(pids) if p == pid]
            k = int(batch["q_num_opts"][r1].item())
            idx1 = batch["perm_orig_idx"][r1, :k]
            idx2 = batch["perm_orig_idx"][r2, :k]
            can_t1 = torch.zeros(k).scatter(0, idx1, batch["targets"][r1, :k])
            can_t2 = torch.zeros(k).scatter(0, idx2, batch["targets"][r2, :k])
            assert torch.allclose(can_t1, can_t2)
            can_tp1 = torch.zeros(k).scatter(0, idx1, batch["teacher_probs"][r1, :k])
            can_tp2 = torch.zeros(k).scatter(0, idx2, batch["teacher_probs"][r2, :k])
            assert torch.allclose(can_tp1, can_tp2)


def test_perm_step_plan_matches_twins_and_triplet_plus_perm_both_get_pairs() -> None:
    from testforge.training.losses import within_triplet_margin_loss
    from testforge.training.train_from_scratch import (
        compute_training_step_plan,
        iter_triplet_collocated_batches,
        plan_epoch_batches,
    )

    tok = _DummyTokenizer()
    # 8 original choice rows, each paired with a twin -> 16 total rows -> 4 microbatches at batch_size=4!
    examples_8 = [
        {
            "id": f"ex_{i}",
            "state_text": f"state document {i} with distinct content",
            "question": DecisionQuestion(
                qid="q",
                kind="choice",
                prompt=f"Select option for {i}",
                options=[OptionSpec(f"o{j}", f"label {j}") for j in range(3)],
                target_probs=[1.0 if j == (i % 3) else 0.0 for j in range(3)],
            ),
        }
        for i in range(8)
    ]
    items_8, _ = pretokenize_examples(
        examples_8,
        tok,
        max_seq_len=512,
        pad_token_id=0,
        sep_token_id=1,
        bos_token_id=2,
        perm_consistency_frac=1.0,
        seed=11,
    )
    assert len(items_8) == 8 and all(it.perm_twin is not None for it in items_8)

    ep_batches = plan_epoch_batches(items_8, batch_size=4, group_triplets=False, max_tokens_per_batch=0, seed=11)
    assert len(ep_batches) == 4
    assert sum(len(b) for b in ep_batches) == 16

    plans_ga1, spe1, tot1 = compute_training_step_plan(
        items_8, batch_size=4, grad_accum=1, epochs=2, max_steps=0, seed=11
    )
    assert len(plans_ga1) == 2 and len(plans_ga1[0]) == 4
    assert spe1 == 4 and tot1 == 8

    _, spe2, tot2 = compute_training_step_plan(
        items_8, batch_size=4, grad_accum=2, epochs=1, max_steps=0, seed=11
    )
    assert spe2 == 2 and tot2 == 2

    # Combined triplet grouping + permutation twins: BOTH within_triplet_margin_loss and perm_consistency_kl_loss receive pairs!
    triplet_examples = []
    for t in range(2):
        for s_i in range(2):
            triplet_examples.append(
                {
                    "id": f"tr_{t}_{s_i}",
                    "triplet_id": f"trip_{t}",
                    "state_text": f"Shared clinical scenario {t} variant {s_i}",
                    "question": DecisionQuestion(
                        qid="q",
                        kind="choice",
                        prompt="Classify claim",
                        options=[OptionSpec("entail", "entail"), OptionSpec("contra", "contra"), OptionSpec("neut", "neut")],
                        target_probs=[1.0, 0.0, 0.0] if s_i == 0 else [0.0, 1.0, 0.0],
                    ),
                }
            )
    trip_items, _ = pretokenize_examples(
        triplet_examples,
        tok,
        max_seq_len=512,
        pad_token_id=0,
        sep_token_id=1,
        bos_token_id=2,
        permute_choice_options=False,
        perm_consistency_frac=1.0,
        seed=19,
    )
    assert all(it.perm_twin is not None and it.perm_twin.group_id is None for it in trip_items)

    t_batches = list(iter_triplet_collocated_batches(trip_items, batch_size=4, shuffle=True, seed=19))
    assert len(t_batches) == 2  # 2 triplets x (2 siblings + 2 twins = 4 rows each)
    total_trip_pairs = 0
    total_perm_pairs = 0
    for grp in t_batches:
        batch = collate_tree_batch(
            grp,
            local_window_radius=128,
            pad_token_id=0,
            attention_mode="flat",
            skip_dense_masks=True,
            device=torch.device("cpu"),
        )
        torch.manual_seed(3)
        logits = torch.randn((batch["targets"].size(0), batch["targets"].size(1)), dtype=torch.float32, requires_grad=True)
        t_loss, t_stats = within_triplet_margin_loss(
            logits, batch["targets"], batch["opt_valid"], batch["group_ids"], w_gold_margin=1.0
        )
        p_loss, n_perm = perm_consistency_kl_loss(
            logits, batch["q_num_opts"], batch["perm_pair_ids"], batch["perm_orig_idx"], tau=1.0
        )
        total_trip_pairs += int(t_stats["triplet_pairs_active"])
        total_perm_pairs += int(n_perm)
        (t_loss + p_loss).backward()
        assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))
    assert total_trip_pairs == 2  # 1 clean primary sibling pair per triplet (twins excluded from triplet pairing!)
    assert total_perm_pairs == 4  # all 4 primary items paired with their permuted twin!
