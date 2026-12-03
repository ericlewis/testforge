"""Contract and guardrail validation tests for HER-60 (`herb_compression_v1`)."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
RECIPE_YAML_PATH = REPO_ROOT / "configs" / "recipes" / "herb_compression_v1.yaml"
PLAYBOOK_MD_PATH = REPO_ROOT / "docs" / "HERB_TRAINING_COMPRESSION_RECIPE_V1.md"
DOCS_INDEX_PATH = REPO_ROOT / "docs" / "INDEX.md"

EXPECTED_STAGE_ORDER = [
    "stage_1_pass_a",
    "stage_2_pass_b",
    "stage_3_soup_and_wise",
    "stage_4_calibration",
    "stage_5_gated_evaluation",
    "stage_6_frozen_downstream",
]


def _require(cond: bool, msg: str, errors: list[str]) -> None:
    if not cond:
        errors.append(msg)


def find_herb_compression_recipe_violations(recipe: Mapping[str, Any]) -> list[str]:
    """Return a list of schema/guardrail violations for `herb_compression_v1`."""
    errors: list[str] = []

    _require(recipe.get("schema_version") == "herb.compression_recipe.v1", "invalid schema_version", errors)
    _require(recipe.get("recipe_id") == "herb_compression_v1", "invalid recipe_id", errors)

    scope = recipe.get("compression_scope") or {}
    _require(
        scope.get("definition") == "training_cycle_and_data_pipeline_compression_only",
        "compression_scope.definition must lock training-cycle and data-pipeline compression",
        errors,
    )
    _require(
        scope.get("not_weight_quantization_or_pruning") is True,
        "compression_scope.not_weight_quantization_or_pruning must be true",
        errors,
    )
    pillar_ids = [p.get("id") for p in (scope.get("pillars") or []) if isinstance(p, Mapping)]
    _require(
        "streamlining_training_data" in pillar_ids and "crossing_models" in pillar_ids,
        "compression_scope.pillars must include streamlining_training_data and crossing_models",
        errors,
    )

    contract = recipe.get("backbone_contract") or {}
    geom = contract.get("geometry_placeholders") or {}
    for key in ("hidden_size", "num_layers", "head_dim", "vocab_size", "max_seq_len"):
        _require(
            isinstance(geom.get(key), str) and "${backbone." in str(geom.get(key)),
            f"backbone_contract.geometry_placeholders.{key} must be an abstracted placeholder",
            errors,
        )
    dyn = contract.get("dynamic_layer_resolution") or {}
    _require(dyn.get("resolve_depth_from_config") is True, "resolve_depth_from_config must be true", errors)
    _require(dyn.get("forbid_hardcoded_layer_count") is True, "forbid_hardcoded_layer_count must be true", errors)

    r6 = contract.get("r6_pre_projection_tap") or {}
    _require(r6.get("required") is True, "r6_pre_projection_tap.required must be true", errors)
    _require(
        r6.get("invariant_to_embedding_projection") is True,
        "r6_pre_projection_tap.invariant_to_embedding_projection must be true",
        errors,
    )

    tok = contract.get("tokenizer_and_offset_contract") or {}
    _require(tok.get("raw_unescaped_target_text") is True, "raw_unescaped_target_text must be true", errors)
    _require(tok.get("emit_unicode_scalar_offsets") is True, "emit_unicode_scalar_offsets must be true", errors)
    _require(tok.get("emit_utf16_offsets") is True, "emit_utf16_offsets must be true", errors)
    _require(tok.get("canonical_noul_order") == ["true", "false"], "canonical_noul_order must be ['true','false']", errors)
    _require(tok.get("preserve_score_insertion_order") is True, "preserve_score_insertion_order must be true", errors)

    fw = contract.get("eval_firewall_policy") or {}
    _require(fw.get("required_verdict") == "GO", "eval_firewall_policy.required_verdict must be GO", errors)
    _require(fw.get("max_violations") == 0, "eval_firewall_policy.max_violations must be 0", errors)
    _require(fw.get("max_six_gram_collisions") == 0, "max_six_gram_collisions must be 0", errors)

    ds = contract.get("data_streamlining_policy") or {}
    _require(ds.get("english_primary_focus") is True, "english_primary_focus must be true", errors)
    _require(ds.get("prune_non_english_dead_weight") is True, "prune_non_english_dead_weight must be true", errors)
    _require(ds.get("forbid_sqrt_n_microshard_dilution") is True, "forbid_sqrt_n_microshard_dilution must be true", errors)
    floors = ds.get("protected_replay_floors") or {}
    _require(float(floors.get("tool_calling", 0.0)) >= 0.04, "tool_calling floor >= 0.04", errors)
    _require(float(floors.get("high_k_intent", 0.0)) >= 0.05, "high_k_intent floor >= 0.05", errors)
    _require(float(floors.get("calibration_hallucination", 0.0)) >= 0.03, "calibration_hallucination floor >= 0.03", errors)
    _require(float(floors.get("state_machine_16k", 0.0)) >= 0.06, "state_machine_16k floor >= 0.06", errors)

    _require(recipe.get("stage_order") == EXPECTED_STAGE_ORDER, "stage_order must match canonical 6 stages", errors)
    stages = recipe.get("stages") or {}
    _require(list(stages.keys()) == EXPECTED_STAGE_ORDER, "stages keys must match canonical 6 stages", errors)

    # Stage 1: Pass A
    s1 = stages.get("stage_1_pass_a") or {}
    tr1 = s1.get("teacher_regime") or {}
    _require(tr1.get("kind") == "cross_basin_born_again_kd", "stage_1 teacher_regime must be cross_basin_born_again_kd", errors)
    _require(tr1.get("target_semantics") == "teacher_estimate", "stage_1 target_semantics must be teacher_estimate", errors)
    gi1 = s1.get("gradient_isolation") or {}
    _require(gi1.get("isolate_global_infonce_from_box") is True, "stage_1 isolate_global_infonce_from_box must be true", errors)
    _require(gi1.get("global_infonce_paired_with_box") is False, "stage_1 global_infonce_paired_with_box must be false", errors)
    _require("SpatialBoxHeadV3" in (s1.get("exclude_heads_from_pass") or []), "SpatialBoxHeadV3 excluded in Pass A", errors)
    l1 = s1.get("losses") or {}
    _require(float(l1.get("w_cal", 0.0)) == 1.0, "stage_1 w_cal must be 1.0", errors)
    _require(float(l1.get("w_brier", 0.0)) == 0.5, "stage_1 w_brier must be 0.5", errors)
    _require(l1.get("inv_metric") == "js", "stage_1 inv_metric must be js", errors)
    _require(l1.get("unclamped_log_softmax") is True, "stage_1 unclamped_log_softmax must be true", errors)
    _require(l1.get("forbid_log_prob_floor_clamp") is True, "stage_1 forbid_log_prob_floor_clamp must be true", errors)
    opt1 = s1.get("optimizer_and_schedule") or {}
    _require(opt1.get("scheduler") == "wsd_1sqrt", "stage_1 scheduler must be wsd_1sqrt", errors)
    _require(float(opt1.get("llrd_min", 0.0)) >= 0.98, "stage_1 llrd_min must be >= 0.98", errors)
    ko1 = s1.get("key_ordering_guards") or {}
    _require(ko1.get("preserve_score_insertion_order") is True, "stage_1 preserve_score_insertion_order must be true", errors)

    # Stage 2: Pass B
    s2 = stages.get("stage_2_pass_b") or {}
    bg2 = s2.get("box_grounding") or {}
    _require(bg2.get("head_class") == "SpatialBoxHeadV3", "stage_2 box_grounding must target SpatialBoxHeadV3", errors)
    gi2 = s2.get("gradient_isolation") or {}
    _require(
        gi2.get("disallow_joint_global_infonce_on_box") is True,
        "stage_2 disallow_joint_global_infonce_on_box must be true",
        errors,
    )
    _require(gi2.get("global_infonce_paired_with_box") is False, "stage_2 global_infonce_paired_with_box must be false", errors)
    lc2 = s2.get("long_context") or {}
    _require(int(lc2.get("min_tokens", 0)) >= 16384, "stage_2 long_context min_tokens >= 16384", errors)
    _require(int(lc2.get("max_tokens", 0)) <= 32768, "stage_2 long_context max_tokens <= 32768", errors)
    _require(lc2.get("prefix_kv_cache_allowed") is False, "stage_2 prefix_kv_cache_allowed must be false", errors)
    _require(
        lc2.get("disallow_unconditioned_query_sandwich") is True,
        "stage_2 disallow_unconditioned_query_sandwich must be true",
        errors,
    )
    rp2 = s2.get("replay_policy") or {}
    _require(rp2.get("light_replay_only") is True, "stage_2 light_replay_only must be true", errors)
    _require(
        rp2.get("forbid_uncontrolled_equal_row_replacement") is True,
        "stage_2 forbid_uncontrolled_equal_row_replacement must be true",
        errors,
    )

    # Stage 3: WiSE-FT & Souping
    s3 = stages.get("stage_3_soup_and_wise") or {}
    _require(s3.get("selection_benchmark") == "cert_suite_v2", "stage_3 selection_benchmark must be cert_suite_v2", errors)
    _require(
        s3.get("selection_role") == "LOCKED_LONGITUDINAL_DIAGNOSTIC",
        "stage_3 selection_role must be LOCKED_LONGITUDINAL_DIAGNOSTIC",
        errors,
    )
    _require(
        s3.get("separate_photo_vs_procedural_curves") is True,
        "stage_3 separate_photo_vs_procedural_curves must be true",
        errors,
    )
    iso3 = s3.get("confirm_tranche_isolation") or {}
    _require(iso3.get("forbid_tuning_on_confirm") is True, "stage_3 forbid_tuning_on_confirm must be true", errors)
    _require(iso3.get("reserved_confirm_tranche") == "cert_suite_v2_confirm", "stage_3 reserved confirm tranche mismatch", errors)

    # Stage 4: Calibration
    s4 = stages.get("stage_4_calibration") or {}
    cal4 = s4.get("calibrator") or {}
    _require(int(cal4.get("parameter_count", 0)) == 6, "stage_4 calibrator must be 6-parameter", errors)
    _require(cal4.get("optimizer") == "L-BFGS-B", "stage_4 optimizer must be L-BFGS-B", errors)
    _require(cal4.get("precision") == "fp64", "stage_4 optimizer must run in fp64", errors)
    _require(
        s4.get("fit_target_weights") == "ema_or_merged_post_training_weights_only",
        "stage_4 calibration must fit on merged/EMA post-training weights only",
        errors,
    )
    sp4 = s4.get("fit_split_policy") or {}
    _require(
        sp4.get("require_broad_ood_inclusive_split") is True,
        "stage_4 require_broad_ood_inclusive_split must be true",
        errors,
    )
    _require(
        sp4.get("forbid_narrow_single_benchmark_fit") is True,
        "stage_4 forbid_narrow_single_benchmark_fit must be true",
        errors,
    )
    _require(int(sp4.get("min_slope_samples", 0)) >= 50, "stage_4 min_slope_samples >= 50", errors)
    ns4 = s4.get("non_sharpening_guards") or {}
    _require(ns4.get("enforce_non_sharpening_score") is True, "stage_4 enforce_non_sharpening_score must be true", errors)
    _require(float(ns4.get("score_cal_a_min", -1.0)) >= 0.0, "stage_4 score_cal_a_min (cal_a[1]) must be >= 0.0", errors)
    _require(float(ns4.get("audio_cal_a_min", -1.0)) >= 0.0, "stage_4 audio_cal_a_min must be >= 0.0", errors)
    _require(float(ns4.get("omni_cal_a_min", -1.0)) >= 0.0, "stage_4 omni_cal_a_min must be >= 0.0", errors)
    ood4 = s4.get("ood_nll_non_regression_gate") or {}
    _require(ood4.get("enabled") is True, "stage_4 ood_nll_non_regression_gate must be enabled", errors)
    _require(float(ood4.get("max_ood_nll_delta", 1.0)) <= 0.0, "stage_4 max_ood_nll_delta must be <= 0.0", errors)
    afp4 = s4.get("absent_fp_certification") or {}
    _require(int(afp4.get("min_negatives", 0)) >= 299, "stage_4 absent_fp min_negatives >= 299", errors)
    _require(float(afp4.get("max_clopper_pearson_upper_bound_alpha95", 1.0)) <= 0.01, "stage_4 CP UB <= 0.01", errors)

    # Stage 5: Gated Evaluation
    s5 = stages.get("stage_5_gated_evaluation") or {}
    pb5 = s5.get("primary_benchmark") or {}
    _require(pb5.get("report_overall") is True, "stage_5 report_overall must be true", errors)
    breakout = set(pb5.get("required_language_breakout") or [])
    _require(
        {"english", "non_english"}.issubset(breakout),
        "stage_5 required_language_breakout must include english and non_english",
        errors,
    )
    _require(pb5.get("primary_selection_slice") == "english", "stage_5 primary_selection_slice must be english", errors)
    fw5 = s5.get("eval_firewall") or {}
    _require(fw5.get("max_violations") == 0, "stage_5 eval_firewall max_violations must be 0", errors)
    cf5 = s5.get("confirm_tranche_firewall") or {}
    _require(cf5.get("one_shot_only") is True, "stage_5 confirm_tranche_firewall one_shot_only must be true", errors)
    _require(int(cf5.get("max_evaluations_per_candidate", 99)) == 1, "stage_5 max_evaluations_per_candidate must be 1", errors)
    so5 = s5.get("score_order_invariant") or {}
    _require(so5.get("preserve_score_insertion_order") is True, "stage_5 preserve_score_insertion_order must be true", errors)
    _require(so5.get("forbid_alphabetical_score_sort") is True, "stage_5 forbid_alphabetical_score_sort must be true", errors)

    # Stage 6: HER-30 Frozen Downstream
    s6 = stages.get("stage_6_frozen_downstream") or {}
    ce6 = s6.get("cache_extraction") or {}
    _require(ce6.get("cache_autocast_dtype") == "bfloat16", "stage_6 cache_autocast_dtype must be bfloat16", errors)
    _require(ce6.get("require_cuda_bf16_autocast_parity") is True, "stage_6 require_cuda_bf16_autocast_parity must be true", errors)
    dt6 = s6.get("downstream_targets") or {}
    for target in ("SpanBilinearHead", "FlipExplainerHead", "TaskLoRA"):
        _require(target in dt6, f"stage_6 missing downstream target {target}", errors)
    tl6 = dt6.get("TaskLoRA") or {}
    _require(tl6.get("serving_env_premerge") == "HERB_LORA_PREMERGE=true", "stage_6 TaskLoRA must use HERB_LORA_PREMERGE=true", errors)
    _require(float(tl6.get("max_off_adapter_diff", 1.0)) == 0.0, "stage_6 TaskLoRA max_off_adapter_diff must be 0.0", errors)

    # FinOps & Hygiene
    fh = recipe.get("finops_and_hygiene") or {}
    _require(fh.get("dry_run_first") is True, "finops dry_run_first must be true", errors)
    _require(fh.get("trap_cleanup_exit") == "trap cleanup EXIT INT TERM", "finops trap_cleanup_exit mismatch", errors)
    _require(fh.get("verify_instance_destroyed_post_reap") is True, "finops verify_instance_destroyed_post_reap must be true", errors)
    dw = fh.get("dual_watchdog_policy") or {}
    _require((dw.get("node_local_watchdog") or {}).get("enabled") is True, "node_local_watchdog must be enabled", errors)
    _require((dw.get("hub_side_reaper") or {}).get("enabled") is True, "hub_side_reaper must be enabled", errors)
    sha = fh.get("sha256_digest_manifests") or {}
    _require(sha.get("enabled") is True and sha.get("filename") == "SHA256SUMS", "SHA256SUMS manifest must be enabled", errors)
    _require(fh.get("preserve_score_insertion_order") is True, "finops preserve_score_insertion_order must be true", errors)
    st = fh.get("storage_and_sync") or {}
    _require(st.get("forbid_hub_checkpoint_relay") is True, "finops forbid_hub_checkpoint_relay must be true", errors)

    return errors


class HerbCompressionRecipeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recipe_text = RECIPE_YAML_PATH.read_text(encoding="utf-8")
        cls.recipe = yaml.safe_load(cls.recipe_text)
        cls.playbook = PLAYBOOK_MD_PATH.read_text(encoding="utf-8")
        cls.docs_index = DOCS_INDEX_PATH.read_text(encoding="utf-8")

    def test_recipe_yaml_passes_all_guardrails(self) -> None:
        violations = find_herb_compression_recipe_violations(self.recipe)
        self.assertEqual(violations, [], f"Unexpected violations: {violations}")

    def test_mutated_guardrail_violations_fail_closed(self) -> None:
        mutations: list[tuple[str, Any]] = [
            ("quant_confusion", lambda r: r["compression_scope"].__setitem__("not_weight_quantization_or_pruning", False)),
            ("joint_infonce_box_pass_b", lambda r: r["stages"]["stage_2_pass_b"]["gradient_isolation"].__setitem__("disallow_joint_global_infonce_on_box", False)),
            ("query_sandwich_allowed", lambda r: r["stages"]["stage_2_pass_b"]["long_context"].__setitem__("disallow_unconditioned_query_sandwich", False)),
            ("sharpening_score_allowed", lambda r: r["stages"]["stage_4_calibration"]["non_sharpening_guards"].__setitem__("score_cal_a_min", -0.25)),
            ("ood_nll_regression_allowed", lambda r: r["stages"]["stage_4_calibration"]["ood_nll_non_regression_gate"].__setitem__("max_ood_nll_delta", 0.05)),
            ("confirm_tuning_allowed", lambda r: r["stages"]["stage_3_soup_and_wise"]["confirm_tranche_isolation"].__setitem__("forbid_tuning_on_confirm", False)),
            ("missing_non_english_breakout", lambda r: r["stages"]["stage_5_gated_evaluation"]["primary_benchmark"].__setitem__("required_language_breakout", ["english"])),
            ("alphabetical_score_sort", lambda r: r["stages"]["stage_5_gated_evaluation"]["score_order_invariant"].__setitem__("preserve_score_insertion_order", False)),
            ("missing_exit_trap", lambda r: r["finops_and_hygiene"].__setitem__("trap_cleanup_exit", "")),
            ("missing_hub_watchdog", lambda r: r["finops_and_hygiene"]["dual_watchdog_policy"]["hub_side_reaper"].__setitem__("enabled", False)),
            ("missing_sha256_manifest", lambda r: r["finops_and_hygiene"]["sha256_digest_manifests"].__setitem__("enabled", False)),
        ]
        for label, mutator in mutations:
            mutated = copy.deepcopy(self.recipe)
            mutator(mutated)
            violations = find_herb_compression_recipe_violations(mutated)
            self.assertTrue(violations, f"Mutation {label!r} should have failed validation")

    def test_playbook_and_docs_index_coverage(self) -> None:
        self.assertIn("HERB_TRAINING_COMPRESSION_RECIPE_V1.md", self.docs_index)
        for required_phrase in (
            "training-cycle & data-pipeline compression",
            "does NOT mean weight quantization",
            "Cross-Basin Born-Again KD",
            "WiSE-FT",
            "global_infonce",
            "cal_a[1] >= 0.0",
            "cert_suite_v2_confirm",
            "67.42",
            "FlipExplainerHead",
            "SpanBilinearHead",
            "SHA256SUMS",
        ):
            self.assertIn(required_phrase.lower(), self.playbook.lower())


if __name__ == "__main__":
    unittest.main()
