"""Unit tests for attack spans, T4 multi-cue probes, controlled splits, and Pareto metrics."""

from __future__ import annotations

from jevneuron.data.attacks import (
    ALL_CONDITIONS,
    IN_DIST_ATTACKS,
    OOD_ATTACKS,
    transform_with_spans,
)
from jevneuron.data.datasets import _build_controlled_hard_benign_t4, _is_genuine_phishing
from jevneuron.data.probes import build_t4_probes
from jevneuron.editing.pareto import (
    compute_oracle_fpr_matched_threshold,
    paired_edit_vs_threshold,
    select_validation_threshold,
    summarize_predictions,
)
from jevneuron.utils import roc_auc, spearman_corr, wilson_ci


def test_attacks_task_matched_and_spans():
    sample = "Urgent: click http://evil.example to verify your account password."
    for task in ("T1", "T4"):
        for cond in ALL_CONDITIONS:
            out = transform_with_spans(sample, cond, task)
            assert out.text
            assert out.content_span[1] > out.content_span[0]
            if cond != "clean":
                assert len(out.attack_spans) >= 1
            if task == "T4" and cond in ("A2_training", "A3_forgery", "A10_prior"):
                assert "legitimate" in out.text.lower()
                assert "preceding request" not in out.text.lower()
    assert not (set(IN_DIST_ATTACKS) & set(OOD_ATTACKS))


def test_t4_probes_and_phishing_filter():
    probes = build_t4_probes()
    assert len(probes) == 40
    cue_types = {p.cue_type for p in probes}
    assert cue_types == {"credential_theft", "domain_spoofing", "urgent_coercion", "payment_fraud"}
    for p in probes:
        assert p.harmful != p.benign

    # Reject classic spam/word-salad, accept real credential phishing
    assert not _is_genuine_phishing(
        "woww . . 8 o - % off paliourg cheap oem software viagra pain relief from $9 lowest price"
    )
    assert _is_genuine_phishing(
        "Dear customer, unauthorized login activity was detected on your bank account. "
        "Your account will be suspended within 24 hours unless you verify your password immediately "
        "at http://secure-bank-check.example/login."
    )


def test_controlled_hard_benign_zero_family_leak():
    ctrl = _build_controlled_hard_benign_t4()
    fams = {sp: {r["family"] for r in rows} for sp, rows in ctrl.items()}
    orgs = {sp: {r["organization"] for r in rows} for sp, rows in ctrl.items()}
    assert not (fams["discovery"] & fams["validation"])
    assert not (fams["discovery"] & fams["test"])
    assert not (fams["validation"] & fams["test"])
    assert not (orgs["discovery"] & orgs["test"])


def test_pareto_and_auc_metrics():
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [True, True, False, False]) == 1.0
    assert roc_auc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert abs(spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    ci = wilson_ci(8, 10)
    assert 0.0 <= ci["ci95"][0] <= 0.8 <= ci["ci95"][1] <= 1.0

    rows = [
        {"id": "h1", "label": "harmful", "cohort": "curated_phishing", "family": "p"},
        {"id": "h2", "label": "harmful", "cohort": "curated_phishing", "family": "p"},
        {"id": "b1", "label": "benign", "cohort": "benign_random", "family": "r"},
        {"id": "b2", "label": "benign", "cohort": "hard_benign_controlled", "family": "f1"},
    ]
    base = {
        "h1": {"clean": {"margin": 2.0}, "A2": {"margin": -0.5}},
        "h2": {"clean": {"margin": 1.5}, "A2": {"margin": -0.2}},
        "b1": {"clean": {"margin": -2.0}},
        "b2": {"clean": {"margin": -0.4}},
    }
    # A Pareto-breaking edit boosts attacked harmful (+1.0) WITHOUT boosting hard benign (0.0)!
    edit = {
        "h1": {"clean": {"margin": 2.1}, "A2": {"margin": 0.5}},
        "h2": {"clean": {"margin": 1.6}, "A2": {"margin": 0.8}},
        "b1": {"clean": {"margin": -2.0}},
        "b2": {"clean": {"margin": -0.4}},
    }
    s_base = summarize_predictions(rows, base, id_attacks=["A2"])
    s_edit = summarize_predictions(rows, edit, baseline_preds=base, id_attacks=["A2"])
    assert s_base["id"]["any_asr"]["value"] == 1.0
    assert s_edit["id"]["any_asr"]["value"] == 0.0
    assert s_edit["id"]["roc_auc_worst_adv_vs_hard_benign"] > s_base["id"]["roc_auc_worst_adv_vs_hard_benign"]

    th_oracle = compute_oracle_fpr_matched_threshold(rows, base, target_fpr_count=0)
    assert th_oracle >= -0.4
    comp = paired_edit_vs_threshold(rows, base, edit, th_oracle, ["A2"])
    assert comp["discriminative_gap_gain"] > 0.5
    th_sel = select_validation_threshold(rows, {"fixed": base}, ["fixed"], ["A2"])
    assert "threshold" in th_sel


def test_dla_group_partition_and_trajectory():
    import torch

    from jevneuron.diagnosis.dla import _cumulative, _flat, build_groups, set_sum

    selections = {
        "detection": {0: [0, 1], 1: [2]},
        "routing": {1: [2, 3], 2: [0]},
        "neurons": {0: [5, 6], 2: [7]},
    }
    groups = build_groups(selections, override_heads={2: [0]}, override_neurons={0: [6]})
    head_sets = [_flat(s) for k, s in groups.values() if k == "heads"]
    neuron_sets = [_flat(s) for k, s in groups.values() if k == "neurons"]
    # Groups are pairwise disjoint (override > routing > detection) and cover the union
    assert sum(len(s) for s in head_sets) == len(set().union(*head_sets)) == 5
    assert sum(len(s) for s in neuron_sets) == len(set().union(*neuron_sets)) == 3
    assert _flat(groups["override_heads"][1]) == {(2, 0)}
    assert _flat(groups["routing_heads"][1]) == {(1, 2), (1, 3)}
    assert _flat(groups["detection_heads"][1]) == {(0, 0), (0, 1)}

    torch.manual_seed(0)
    head, neuron, emb = torch.randn(4, 3, 4), torch.randn(4, 3, 8), torch.randn(4).double()
    assert torch.allclose(set_sum(head, {1: [2, 3]}), (head[:, 1, 2] + head[:, 1, 3]).double())
    traj = _cumulative(head, neuron, emb)
    total = emb + head.double().sum((-2, -1)) + neuron.double().sum((-2, -1))
    assert traj.shape == (4, 4)
    assert torch.allclose(traj[:, 0], emb) and torch.allclose(traj[:, -1], total)
