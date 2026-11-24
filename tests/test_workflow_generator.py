"""Contract tests for the offline SchemaLab workflow generator."""
import contextlib
import io
import json
import unittest
from collections import Counter, defaultdict

from testforge.cli import main
from testforge.core.types import WorkflowRecord
from testforge.schemalab.workflow_generator import evaluate_evidence, generate_workflows


def gold(question):
    return question.options[question.gold_index].id


class TestWorkflowGenerator(unittest.TestCase):
    def test_all_mechanisms_and_domains_with_paired_edits(self):
        families = defaultdict(dict)
        for record in generate_workflows():
            families[record.family_id][record.variant] = record
        self.assertEqual(len(families), 18)
        cells = Counter()
        schemas = set()
        for variants in families.values():
            self.assertEqual(set(variants), {"seed", "decisive_edit", "irrelevant_edit", "missing_evidence"})
            base = variants["seed"]
            cells[base.metadata["domain"], base.task] += 1
            schemas.add(base.schema_fingerprint)
            base_state = json.loads(base.state)
            base_q = base.questions[0]
            for role, record in variants.items():
                self.assertEqual(record.schema_fingerprint, base.schema_fingerprint)
                self.assertEqual(record.workflow_id, base.workflow_id)
                self.assertEqual(record.source_artifact_id, base.source_artifact_id)
                self.assertEqual(len(record.questions), 2)
                self.assertEqual(gold(record.questions[1]), gold(base.questions[1]))
                state = json.loads(record.state)
                self.assertEqual(gold(record.questions[0]), evaluate_evidence(record.task, state["evidence"]))
                for question in record.questions:
                    self.assertTrue(question.eligible_soft_target)
                    self.assertEqual(question.target_probs.count(1.0), 1)
                    self.assertEqual(question.target_probs[question.gold_index], 1.0)
                self.assertNotIn("expected_action", state)
                self.assertNotIn("variant", state)
                if role == "irrelevant_edit":
                    self.assertEqual({k for k in state if state[k] != base_state[k]}, {"note"})
                    self.assertEqual(gold(record.questions[0]), gold(base_q))
                    self.assertEqual(record.metadata["expected_action"], base.metadata["expected_action"])
                if role == "decisive_edit":
                    self.assertEqual({k for k in state if state[k] != base_state[k]}, {"evidence"})
                    self.assertNotEqual(record.metadata["expected_action"], base.metadata["expected_action"])
                    self.assertNotEqual(gold(record.questions[0]), gold(base_q))
                if role == "missing_evidence":
                    self.assertEqual(gold(record.questions[0]), "unresolved")
                    self.assertEqual(record.metadata["expected_action"], "review")
        self.assertEqual(len({domain for domain, _ in cells}), 3)
        self.assertEqual(len({task for _, task in cells}), 6)
        self.assertEqual(set(cells.values()), {1})
        self.assertEqual(len(schemas), 18)

    def test_oracles_read_the_evidence(self):
        self.assertEqual(evaluate_evidence("entity_binding", {"requested_ref": "A", "approval_ref": "B"}), "blocked")
        self.assertEqual(evaluate_evidence("latest_revision", {"revisions": [
            {"revision": 8, "approved": False}, {"revision": 3, "approved": True}
        ]}), "blocked")
        self.assertEqual(evaluate_evidence("latest_revision", {"revisions": [
            {"revision": 8}, {"revision": 3, "approved": True}
        ]}), "unresolved")
        self.assertEqual(evaluate_evidence("corroboration", {"primary": True, "secondary": False}), "conflict")
        self.assertEqual(evaluate_evidence("approval_limit", {"requested": 10, "approved_limit": 10}), "supported")
        self.assertEqual(evaluate_evidence("prerequisites", {"inspection_complete": False}), "blocked")
        self.assertEqual(evaluate_evidence("waiver", {"standard_check": False, "waiver_active": True}), "supported")

    def test_reproducibility_and_cli_round_trip(self):
        a = [record.to_json() for record in generate_workflows(seed=9, families_per_cell=2)]
        b = [record.to_json() for record in generate_workflows(seed=9, families_per_cell=2)]
        self.assertEqual(a, b)
        self.assertEqual(len(a), 144)
        self.assertEqual(len({json.loads(row)["record_id"] for row in a}), len(a))
        with self.assertRaises(ValueError):
            list(generate_workflows(families_per_cell=0))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(["schemalab", "generate-workflows", "--seed", "9", "--families-per-cell", "2"])
        self.assertEqual(output.getvalue().splitlines(), a)
        for row in a:
            self.assertEqual(WorkflowRecord.from_dict(json.loads(row)).to_json(), row)
