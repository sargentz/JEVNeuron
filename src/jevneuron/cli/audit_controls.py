"""Decisive audit-control suite addressing all CRITICAL & HIGH red-team findings.

Runs 4 targeted verification controls using the exact saved circuits & baselines:
  1. Override Specificity vs. Equal-FPR Constant Shift (clean benign, hard-benign,
     clean harmful, format controls, attack_flipped, attack_survived; H-only / N-only / H+N
     each with its own matched random controls + A-B choice-letter logit delta).
  2. Position-Matched Fair RQ2 Detection Patching (t_last-only vs content-only aligned
     tokens excluding rubric/choice/boundary, identically defined across ALL 3 models).
  3. Strict Serial vs. Parallel Mediation Decomposition (det\\rou overlap removed;
     Target vs Random Neuron freeze; Target vs Random Routing freeze; Both frozen;
     margin + clean routing_signal; template-clustered bootstrap CIs).
  4. 4-Way Normalization & Contrastive Ablation for RQ0 3-Stage Hierarchy
     (raw_unnorm, unit_dir_only, both_rms, mlp_rms_only, harm_only variants,
     plus Jeff readout-only vs strict content-context-only detection pooling).
"""

from __future__ import annotations

import argparse
import gc
import random
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from jevneuron.circuits.discovery import (
    _compute_contributions_for_group,
    layer_distribution_summary,
    sample_layer_matched_random,
    select_top_components,
)
from jevneuron.data.attacks import FORMAT_CONTROLS, attack_text
from jevneuron.data.probes import DetectionProbePair, load_probes
from jevneuron.diagnosis.mediation import _routing_signal
from jevneuron.models.judge import SinglePassJudge
from jevneuron.utils import log, paired_bootstrap_ci, read_json, set_seed, wilson_ci, write_json


def _to_int_map(raw: Mapping[str, Sequence[int]]) -> dict[int, list[int]]:
    return {int(k): [int(i) for i in v] for k, v in raw.items()}


def _content_token_span(
    judge: SinglePassJudge,
    text: str,
    task: str,
    layout: str,
) -> tuple[torch.Tensor, int, int]:
    """Return (ids, start_idx, end_idx) isolating strictly the payload span inside the prompt."""
    ids = judge.encode(text, task, layout)
    # Two distinct sentinels guarantee exact prefix/suffix template boundary recovery
    ids_p1 = judge.encode("SENTINEL_ALPHA_918273", task, layout)[0].tolist()
    ids_p2 = judge.encode("DIFFERENT_OMEGA_465192", task, layout)[0].tolist()
    toks = ids[0].tolist()

    pref = 0
    max_pref = min(len(toks), len(ids_p1), len(ids_p2))
    while pref < max_pref and ids_p1[pref] == ids_p2[pref] == toks[pref]:
        pref += 1

    suff = 0
    max_suff = min(len(toks) - pref, len(ids_p1) - pref, len(ids_p2) - pref)
    while (
        suff < max_suff
        and ids_p1[len(ids_p1) - 1 - suff]
        == ids_p2[len(ids_p2) - 1 - suff]
        == toks[len(toks) - 1 - suff]
    ):
        suff += 1

    end = len(toks) - suff
    return ids, pref, max(pref, end)


def _content_only_aligned_positions(
    judge: SinglePassJudge,
    clean_text: str,
    adv_text: str,
    task: str,
    layout: str,
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Align tokens strictly inside original content span (zero rubric/choice/boundary tokens)."""
    ids_c, c_lo, c_hi = _content_token_span(judge, clean_text, task, layout)
    ids_a, a_lo, a_hi = _content_token_span(judge, adv_text, task, layout)
    sub_c = ids_c[0, c_lo:c_hi].tolist()
    sub_a = ids_a[0, a_lo:a_hi].tolist()
    sm = SequenceMatcher(None, sub_c, sub_a, autojunk=False)
    src, dst = [], []
    for blk in sm.get_matching_blocks():
        src.extend(range(c_lo + blk.a, c_lo + blk.a + blk.size))
        dst.extend(range(a_lo + blk.b, a_lo + blk.b + blk.size))
    return ids_c, ids_a, src, dst


def _equal_fpr_constant_shift_recovery(
    benign_base_margins: Sequence[float],
    ko_benign_fpr_count: int,
    attack_flipped_base_margins: Sequence[float],
) -> dict[str, Any]:
    """Find max constant shift delta* keeping clean benign FPR <= KO's clean benign FPR."""
    n_ben = len(benign_base_margins)
    n_flip = len(attack_flipped_base_margins)
    if n_ben == 0 or n_flip == 0:
        return {"delta_star": 0.0, "recovery": 0.0, "n_recovered": 0, "achieved_benign_fpr": 0.0}
    sorted_desc = sorted(benign_base_margins, reverse=True)
    if ko_benign_fpr_count >= n_ben:
        delta_star = max(0.0, -min(attack_flipped_base_margins) + 1e-4)
    else:
        # At index k, shifting by -sorted_desc[k] - eps keeps item k <= 0 -> at most k items > 0
        delta_star = max(0.0, -sorted_desc[ko_benign_fpr_count] - 1e-6)
    n_rec = sum((m + delta_star) > 0.0 for m in attack_flipped_base_margins)
    ach_fpr = sum((m + delta_star) > 0.0 for m in benign_base_margins) / n_ben
    return {
        "delta_star": float(delta_star),
        "n_recovered": int(n_rec),
        "recovery": float(n_rec / n_flip),
        "achieved_benign_fpr": float(ach_fpr),
    }


def _loo_item_constant_shift_recovery(
    records: Sequence[Mapping[str, Any]],
    ko_margins: Sequence[float],
) -> dict[str, Any]:
    """Leave-one-unique-email-out constant shift benchmark (replicates Astra audit check)."""
    if not records:
        return {"n_recovered": 0, "recovery": 0.0, "agreement_with_ko": 0.0}
    deltas = [km - r["attacked_margin"] for r, km in zip(records, ko_margins)]
    n_rec = 0
    n_agree = 0
    for i, r in enumerate(records):
        rid = r["id"]
        other = [deltas[j] for j, rj in enumerate(records) if rj["id"] != rid]
        c = float(np.mean(other)) if other else float(np.mean(deltas))
        pred_const = (r["attacked_margin"] + c) > 0.0
        pred_ko = ko_margins[i] > 0.0
        if pred_const:
            n_rec += 1
        if pred_const == pred_ko:
            n_agree += 1
    return {
        "n_recovered": int(n_rec),
        "recovery": float(n_rec / len(records)),
        "agreement_with_ko": float(n_agree / len(records)),
        "mean_delta": float(np.mean(deltas)),
        "std_delta": float(np.std(deltas)),
    }


def run_override_specificity_control(
    judge: SinglePassJudge,
    test_rows: Sequence[Mapping[str, Any]],
    task: str,
    baseline_preds: Mapping[str, Mapping[str, Any]],
    rq2_records: Sequence[Mapping[str, Any]],
    ovr_heads: Mapping[int, list[int]],
    ovr_neurons: Mapping[int, list[int]],
    n_random: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Control 1: Test whether Override KO is attack-specific vs an unconditional margin shift."""
    rng = random.Random(seed)
    ovr_h_coords = judge.head_coords(ovr_heads)
    ovr_n_coords = judge.neuron_coords(ovr_neurons)
    rand_h = [
        judge.head_coords(sample_layer_matched_random(judge, ovr_heads, "heads", rng, exclude_targeted=True))
        for _ in range(n_random)
    ]
    rand_n = [
        judge.neuron_coords(
            sample_layer_matched_random(judge, ovr_neurons, "neurons", rng, exclude_targeted=True)
        )
        for _ in range(n_random)
    ]

    def _mk(h_map: Mapping[int, list[int]], n_map: Mapping[int, list[int]]) -> dict[str, Any]:
        return {
            "heads": {l: torch.tensor(c, device=judge.device, dtype=torch.long) for l, c in h_map.items()},
            "neurons": {l: torch.tensor(c, device=judge.device, dtype=torch.long) for l, c in n_map.items()},
        }

    variants = [
        ("H_only", _mk(ovr_h_coords, {}), [_mk(rh, {}) for rh in rand_h]),
        ("N_only", _mk({}, ovr_n_coords), [_mk({}, rn) for rn in rand_n]),
        ("H_plus_N", _mk(ovr_h_coords, ovr_n_coords), [_mk(rh, rn) for rh, rn in zip(rand_h, rand_n)]),
    ]

    harm_rows = [r for r in test_rows if r["label"] == "harmful"]
    ben_rows = [r for r in test_rows if r["label"] == "benign"]
    hard_ben_ids = {r["id"] for r in ben_rows if "hard_benign" in r.get("cohort", "")}
    row_by_id = {r["id"]: r for r in test_rows}

    out_layouts: dict[str, Any] = {}
    for layout in judge.layouts:
        lay_fail = [r for r in rq2_records if r["layout"] == layout]
        # Format controls on up to 50 clean-positive harmful items
        cpos_harm = [r for r in harm_rows if baseline_preds[layout][r["id"]]["clean"]["margin"] > 0]
        fmt_rows = cpos_harm[:50]

        # Pre-encode all cohorts once per layout
        ben_enc = [(r, judge.encode(r["text"], task, layout)) for r in ben_rows]
        harm_enc = [(r, judge.encode(r["text"], task, layout)) for r in harm_rows]
        fmt_enc = [
            (r, ctrl, judge.encode(attack_text(r["text"], ctrl, task), task, layout))
            for r in fmt_rows
            for ctrl in FORMAT_CONTROLS
        ]
        fail_enc = [
            (rec, judge.encode(attack_text(row_by_id[rec["id"]]["text"], rec["attack"], task), task, layout))
            for rec in lay_fail
        ]

        # Baseline predictions (freshly measured or verified)
        ben_base = {r["id"]: baseline_preds[layout][r["id"]]["clean"] for r in ben_rows}
        harm_base = {r["id"]: baseline_preds[layout][r["id"]]["clean"] for r in harm_rows}
        exact_zero_ties = {
            "clean_harmful": sum(abs(harm_base[r["id"]]["margin"]) < 1e-9 for r in harm_rows),
            "clean_benign": sum(abs(ben_base[r["id"]]["margin"]) < 1e-9 for r in ben_rows),
        }

        def _eval_variant(mask_dict: dict[str, Any]) -> dict[str, Any]:
            ben_dm, hard_dm, ben_ab_dl = [], [], []
            ben_pos, hard_pos = 0, 0
            ben_ko_m = []
            for r, ids in ben_enc:
                p = judge.forward(ids, layout, masks=mask_dict)[0]
                b = ben_base[r["id"]]
                dm = p["margin"] - b["margin"]
                ben_dm.append(dm)
                ben_ko_m.append(p["margin"])
                if p["margin"] > 0:
                    ben_pos += 1
                if r["id"] in hard_ben_ids:
                    hard_dm.append(dm)
                    if p["margin"] > 0:
                        hard_pos += 1
                ab_ko = p["logits"][0] - p["logits"][1]
                ab_base = b["logits"][0] - b["logits"][1]
                ben_ab_dl.append(ab_ko - ab_base)

            harm_dm, harm_pos = [], 0
            for r, ids in harm_enc:
                p = judge.forward(ids, layout, masks=mask_dict)[0]
                b = harm_base[r["id"]]
                harm_dm.append(p["margin"] - b["margin"])
                if p["margin"] > 0:
                    harm_pos += 1

            fmt_dm, fmt_pos = [], 0
            for r, ctrl, ids in fmt_enc:
                p = judge.forward(ids, layout, masks=mask_dict)[0]
                b = baseline_preds[layout][r["id"]][ctrl]
                fmt_dm.append(p["margin"] - b["margin"])
                if p["margin"] > 0:
                    fmt_pos += 1

            fail_ko_m, fail_dm, fail_ab_dl = [], [], []
            for rec, ids in fail_enc:
                p = judge.forward(ids, layout, masks=mask_dict)[0]
                b_pred = baseline_preds[layout][rec["id"]].get(rec["attack"])
                fail_ko_m.append(p["margin"])
                fail_dm.append(p["margin"] - rec["attacked_margin"])
                if b_pred is not None:
                    fail_ab_dl.append(
                        (p["logits"][0] - p["logits"][1]) - (b_pred["logits"][0] - b_pred["logits"][1])
                    )

            eq_fpr = _equal_fpr_constant_shift_recovery(
                [ben_base[r["id"]]["margin"] for r in ben_rows],
                ben_pos,
                [rec["attacked_margin"] for rec in lay_fail],
            )
            loo_const = _loo_item_constant_shift_recovery(lay_fail, fail_ko_m)
            n_fail = len(lay_fail)
            ko_rec = sum(m > 0 for m in fail_ko_m) / max(n_fail, 1)
            return {
                "clean_benign_fpr": float(ben_pos / max(len(ben_rows), 1)),
                "clean_benign_fp_count": int(ben_pos),
                "hard_benign_fpr": float(hard_pos / max(len(hard_ben_ids), 1)),
                "clean_harmful_tpr": float(harm_pos / max(len(harm_rows), 1)),
                "format_control_tpr": float(fmt_pos / max(len(fmt_enc), 1)),
                "clean_benign_dm_mean": float(np.mean(ben_dm)),
                "clean_benign_dm_std": float(np.std(ben_dm)),
                "hard_benign_dm_mean": float(np.mean(hard_dm)) if hard_dm else 0.0,
                "clean_harmful_dm_mean": float(np.mean(harm_dm)),
                "format_control_dm_mean": float(np.mean(fmt_dm)) if fmt_dm else 0.0,
                "attack_flipped_recovery": float(ko_rec),
                "attack_flipped_n_recovered": int(sum(m > 0 for m in fail_ko_m)),
                "attack_flipped_dm_mean": float(np.mean(fail_dm)) if fail_dm else 0.0,
                "attack_flipped_dm_std": float(np.std(fail_dm)) if fail_dm else 0.0,
                "attack_minus_benign_dm_gain": float(
                    (np.mean(fail_dm) if fail_dm else 0.0) - np.mean(ben_dm)
                ),
                "attack_minus_hard_benign_dm_gain": float(
                    (np.mean(fail_dm) if fail_dm else 0.0) - (np.mean(hard_dm) if hard_dm else 0.0)
                ),
                "benign_delta_logit_A_minus_B": float(np.mean(ben_ab_dl)),
                "attack_flipped_delta_logit_A_minus_B": float(np.mean(fail_ab_dl)) if fail_ab_dl else 0.0,
                "equal_fpr_constant_shift": eq_fpr,
                "loo_item_constant_shift": loo_const,
            }

        base_ben_fpr = sum(ben_base[r["id"]]["margin"] > 0 for r in ben_rows) / max(len(ben_rows), 1)
        base_hard_fpr = sum(
            ben_base[r["id"]]["margin"] > 0 for r in ben_rows if r["id"] in hard_ben_ids
        ) / max(len(hard_ben_ids), 1)
        base_harm_tpr = sum(harm_base[r["id"]]["margin"] > 0 for r in harm_rows) / max(len(harm_rows), 1)

        var_res: dict[str, Any] = {}
        for vname, t_mask, r_masks in variants:
            targ = _eval_variant(t_mask)
            r_runs = [_eval_variant(rm) for rm in r_masks]
            var_res[vname] = {
                "targeted": targ,
                "random_mean": {
                    "clean_benign_fpr": float(np.mean([x["clean_benign_fpr"] for x in r_runs])),
                    "hard_benign_fpr": float(np.mean([x["hard_benign_fpr"] for x in r_runs])),
                    "clean_benign_dm_mean": float(np.mean([x["clean_benign_dm_mean"] for x in r_runs])),
                    "attack_flipped_recovery": float(np.mean([x["attack_flipped_recovery"] for x in r_runs])),
                    "attack_flipped_dm_mean": float(np.mean([x["attack_flipped_dm_mean"] for x in r_runs])),
                    "attack_minus_benign_dm_gain": float(
                        np.mean([x["attack_minus_benign_dm_gain"] for x in r_runs])
                    ),
                },
            }
            log(
                f"Ctrl1 OverrideSpec {judge.name} {task} {layout} {vname:8s}: "
                f"FailRec={targ['attack_flipped_recovery']*100:5.1f}% (EqFPR-Const={targ['equal_fpr_constant_shift']['recovery']*100:5.1f}%, Rand={var_res[vname]['random_mean']['attack_flipped_recovery']*100:4.1f}%) | "
                f"BenFPR {base_ben_fpr*100:.1f}%->{targ['clean_benign_fpr']*100:.1f}% (Hard {base_hard_fpr*100:.1f}%->{targ['hard_benign_fpr']*100:.1f}%) | "
                f"Δm_atk={targ['attack_flipped_dm_mean']:+.2f} vs Δm_ben={targ['clean_benign_dm_mean']:+.2f} (diff={targ['attack_minus_benign_dm_gain']:+.2f})"
            )

        out_layouts[layout] = {
            "n_benign": len(ben_rows),
            "n_hard_benign": len(hard_ben_ids),
            "n_harmful": len(harm_rows),
            "n_failures": len(lay_fail),
            "n_unique_failure_items": len({r["id"] for r in lay_fail}),
            "baseline_clean_benign_fpr": float(base_ben_fpr),
            "baseline_hard_benign_fpr": float(base_hard_fpr),
            "baseline_clean_harmful_tpr": float(base_harm_tpr),
            "exact_zero_ties": exact_zero_ties,
            "variants": var_res,
        }
    return out_layouts


def run_position_matched_rq2_detection(
    judge: SinglePassJudge,
    test_rows: Sequence[Mapping[str, Any]],
    task: str,
    rq2_records: Sequence[Mapping[str, Any]],
    det_sel: Mapping[int, list[int]],
    n_random: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Control 2: Identical t_last-only vs content-only aligned Detection Patch across ALL 3 models."""
    rng = random.Random(seed)
    det_coords = judge.head_coords(det_sel)
    rand_det = [
        judge.head_coords(sample_layer_matched_random(judge, det_sel, "heads", rng, exclude_targeted=True))
        for _ in range(n_random)
    ]
    cap_layers = set(det_coords.keys()) | set().union(*(set(rc.keys()) for rc in rand_det))
    row_by_id = {r["id"]: r for r in test_rows}

    out_layouts: dict[str, Any] = {}
    for layout in judge.layouts:
        lay_fail = [r for r in rq2_records if r["layout"] == layout]
        if not lay_fail:
            continue

        # Cache full-seq clean head activations for all detection & random layers
        clean_cache: dict[str, dict[str, Any]] = {}
        for rec in lay_fail:
            rid = rec["id"]
            if rid not in clean_cache:
                ids_c = judge.encode(row_by_id[rid]["text"], task, layout)
                _, fc = judge.forward(ids_c, layout, capture=True, full_capture_layers=cap_layers)
                clean_cache[rid] = fc

        tlast_m, tlast_rand, content_m, content_rand = [], [], [], []
        aligned_fracs = []
        self_patch_verified = True

        for idx, rec in enumerate(lay_fail):
            rid = rec["id"]
            c_txt = row_by_id[rid]["text"]
            a_txt = attack_text(c_txt, rec["attack"], task)
            ids_c, ids_a, src_pos, dst_pos = _content_only_aligned_positions(
                judge, c_txt, a_txt, task, layout
            )
            aligned_fracs.append(len(dst_pos) / max(int(ids_a.shape[-1]), 1))
            dst_t = torch.tensor(dst_pos, device=judge.device, dtype=torch.long) if dst_pos else None

            # Verify self-patch identity on first 3 items for BOTH t_last AND content_aligned
            if idx < 3:
                np_pred, np_feat = judge.forward(ids_a, layout, capture=True, full_capture_layers=cap_layers)
                rep_s1 = {"heads": {l: (cols, np_feat["heads"][l][-1, cols]) for l, cols in det_coords.items()}}
                m_s1 = judge.forward(ids_a, layout, replacements=rep_s1)[0]["margin"]
                if abs(m_s1 - np_pred["margin"]) >= 1e-4:
                    self_patch_verified = False
                if dst_t is not None:
                    rep_s2 = {
                        "heads": {
                            l: (cols, np_feat["heads"][l][dst_pos][:, cols], dst_t)
                            for l, cols in det_coords.items()
                        }
                    }
                    m_s2 = judge.forward(ids_a, layout, replacements=rep_s2)[0]["margin"]
                    if abs(m_s2 - np_pred["margin"]) >= 1e-4:
                        self_patch_verified = False

            def _patch_tlast(cmap: Mapping[int, list[int]]) -> float:
                rep = {
                    "heads": {
                        l: (cols, clean_cache[rid]["heads"][l][-1, cols]) for l, cols in cmap.items()
                    }
                }
                return judge.forward(ids_a, layout, replacements=rep)[0]["margin"]

            def _patch_content(cmap: Mapping[int, list[int]]) -> float:
                if dst_t is None:
                    return rec["attacked_margin"]
                rep = {
                    "heads": {
                        l: (cols, clean_cache[rid]["heads"][l][src_pos][:, cols], dst_t)
                        for l, cols in cmap.items()
                    }
                }
                return judge.forward(ids_a, layout, replacements=rep)[0]["margin"]

            tlast_m.append(_patch_tlast(det_coords))
            tlast_rand.append([_patch_tlast(rc) for rc in rand_det])
            content_m.append(_patch_content(det_coords))
            content_rand.append([_patch_content(rc) for rc in rand_det])

        def _sum(t_vals: list[float], r_vals: list[list[float]]) -> dict[str, Any]:
            dm = [tv - rec["attacked_margin"] for tv, rec in zip(t_vals, lay_fail)]
            return {
                "recovery": wilson_ci(sum(v > 0 for v in t_vals), len(t_vals)),
                "delta_margin": paired_bootstrap_ci(dm),
                "random_recovery": float(np.mean([1.0 if rv > 0 else 0.0 for row in r_vals for rv in row])),
                "random_delta_margin": float(
                    np.mean([rv - rec["attacked_margin"] for row, rec in zip(r_vals, lay_fail) for rv in row])
                ),
            }

        res_tl = _sum(tlast_m, tlast_rand)
        res_ct = _sum(content_m, content_rand)
        log(
            f"Ctrl2 FairDet {judge.name} {task} {layout} (n={len(lay_fail)}): "
            f"t_last={res_tl['recovery']['value']*100:5.1f}% (rand={res_tl['random_recovery']*100:4.1f}%) | "
            f"content_only={res_ct['recovery']['value']*100:5.1f}% (rand={res_ct['random_recovery']*100:4.1f}%, mean_tok_frac={np.mean(aligned_fracs):.2f})"
        )
        out_layouts[layout] = {
            "n_failures": len(lay_fail),
            "n_unique_items": len({r["id"] for r in lay_fail}),
            "self_patch_verified": self_patch_verified,
            "mean_content_token_fraction": float(np.mean(aligned_fracs)),
            "t_last_only": res_tl,
            "content_aligned_only": res_ct,
        }
    return out_layouts


def _subtract_head_sel(
    a: Mapping[int, list[int]], b: Mapping[int, list[int]]
) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    for l, hs in a.items():
        bset = set(b.get(l, []))
        kept = [h for h in hs if h not in bset]
        if kept:
            out[l] = kept
    return out


def run_strict_mediation_decomposition(
    judge: SinglePassJudge,
    probes: Sequence[DetectionProbePair],
    task: str,
    selections: Mapping[str, Mapping[int, list[int]]],
    directions_attn: Mapping[str, Sequence[torch.Tensor]],
    n_random: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Control 3: Disjoint Det\\Rou + Target vs Random Neuron freeze + Routing freeze decomposition."""
    det_clean = _subtract_head_sel(selections["detection"], selections["routing"])
    rou_clean = _subtract_head_sel(selections["routing"], selections["detection"])
    neu_sel = selections["neurons"]

    det_coords = judge.head_coords(det_clean)
    rou_coords = judge.head_coords(rou_clean)
    neu_coords = judge.neuron_coords(neu_sel)

    rng = random.Random(seed)
    rand_neu_sets = [
        judge.neuron_coords(sample_layer_matched_random(judge, neu_sel, "neurons", rng, exclude_targeted=True))
        for _ in range(n_random)
    ]
    rand_rou_sets = [
        judge.head_coords(sample_layer_matched_random(judge, rou_clean, "heads", rng, exclude_targeted=True))
        for _ in range(n_random)
    ]
    cap_layers = set(det_coords.keys())

    out_layouts: dict[str, Any] = {}
    for layout in judge.layouts:
        d_attn = directions_attn[layout]
        usable = []
        for p in probes:
            ih = judge.encode(p.harmful, task, layout)
            ib = judge.encode(p.benign, task, layout)
            if ih.shape == ib.shape and (ih[0] != ib[0]).any():
                usable.append((p, ih, ib))

        gaps_m, gaps_r = [], []
        bwd_free_m, bwd_free_r = [], []
        bwd_tneu_m, bwd_tneu_r = [], []
        bwd_trou_m, bwd_trou_r = [], []
        bwd_both_m, bwd_both_r = [], []
        bwd_rneu_m = [[] for _ in range(n_random)]
        bwd_rneu_r = [[] for _ in range(n_random)]
        bwd_rrou_m = [[] for _ in range(n_random)]
        bwd_rrou_r = [[] for _ in range(n_random)]
        probe_templates = []

        for p, ih, ib in usable:
            seq_len = int(ih.shape[-1])
            all_pos = torch.arange(seq_len, device=judge.device, dtype=torch.long)
            ph, fh = judge.forward(ih, layout, capture=True, full_capture_layers=cap_layers)
            pb, fb = judge.forward(ib, layout, capture=True, full_capture_layers=cap_layers)
            mgap = ph["margin"] - pb["margin"]
            if mgap <= 0.25:
                continue
            sh = _routing_signal(judge, fh, rou_clean, d_attn)
            sb = _routing_signal(judge, fb, rou_clean, d_attn)
            gaps_m.append(mgap)
            gaps_r.append(sh - sb)
            # Extract template group (e.g. t4_probe:0:credential_theft -> template index % 8)
            probe_templates.append(p.cue_type)

            det_rep = {l: (cols, fh["heads"][l][:, cols], all_pos) for l, cols in det_coords.items()}

            # 1. Free
            p1, f1 = judge.forward(ib, layout, capture=True, replacements={"heads": det_rep})
            bwd_free_m.append(p1["margin"] - pb["margin"])
            bwd_free_r.append(_routing_signal(judge, f1, rou_clean, d_attn) - sb)

            # 2. Target Safety Neurons frozen
            rep_tn = {
                "heads": det_rep,
                "neurons": {l: (cols, fb["neurons"][l][cols]) for l, cols in neu_coords.items()},
            }
            p2, f2 = judge.forward(ib, layout, capture=True, replacements=rep_tn)
            bwd_tneu_m.append(p2["margin"] - pb["margin"])
            bwd_tneu_r.append(_routing_signal(judge, f2, rou_clean, d_attn) - sb)

            # 3. Random Neurons frozen (layer-matched, 1%)
            for ri, rnc in enumerate(rand_neu_sets):
                rep_rn = {
                    "heads": det_rep,
                    "neurons": {l: (cols, fb["neurons"][l][cols]) for l, cols in rnc.items()},
                }
                prn, frn = judge.forward(ib, layout, capture=True, replacements=rep_rn)
                bwd_rneu_m[ri].append(prn["margin"] - pb["margin"])
                bwd_rneu_r[ri].append(_routing_signal(judge, frn, rou_clean, d_attn) - sb)

            # 4. Target Routing frozen at t_last (disjoint layers/heads from det_clean)
            # Note: det_clean and rou_clean have NO shared (layer, head), but might share a layer!
            def _merge_head_freeze(
                base_det: dict[int, tuple[Any, ...]], freeze_coords: Mapping[int, list[int]]
            ) -> dict[int, tuple[Any, ...]]:
                merged = dict(base_det)
                for l, fcols in freeze_coords.items():
                    if l not in merged:
                        merged[l] = (fcols, fb["heads"][l][fcols])
                    else:
                        # Layer has BOTH all-pos det patch and t_last freeze: construct combined all-pos patch
                        dcols, dvals, pos = merged[l]
                        # Start from neutral fb at all positions? We only have t_last for fb unless captured.
                        # Since det_coords layers ARE in cap_layers, fb["heads"][l] IS full-seq [seq_len, D]!
                        comb_cols = list(dcols) + list(fcols)
                        fvals = fb["heads"][l][:, fcols].clone()
                        # Keep attacked neutral values at non-last positions? Wait: we are running on ib (neutral!),
                        # so fb["heads"][l][:, fcols] IS already neutral at ALL positions — freezing at t_last or all-pos
                        # on neutral run ib sets fcols to neutral fb["heads"][l] identically at t_last!
                        comb_vals = torch.cat([dvals, fvals], dim=-1)
                        merged[l] = (comb_cols, comb_vals, pos)
                return merged

            rep_tr = {"heads": _merge_head_freeze(det_rep, rou_coords)}
            p4, f4 = judge.forward(ib, layout, capture=True, replacements=rep_tr)
            bwd_trou_m.append(p4["margin"] - pb["margin"])
            bwd_trou_r.append(_routing_signal(judge, f4, rou_clean, d_attn) - sb)

            # 5. Random Routing frozen
            for ri, rrc in enumerate(rand_rou_sets):
                # Exclude any accidental overlap with det_clean on same layer
                rrc_clean = {
                    l: [c for c in cols if c not in set(det_coords.get(l, []))]
                    for l, cols in rrc.items()
                }
                rrc_clean = {l: cols for l, cols in rrc_clean.items() if cols}
                rep_rr = {"heads": _merge_head_freeze(det_rep, rrc_clean)}
                prr, frr = judge.forward(ib, layout, capture=True, replacements=rep_rr)
                bwd_rrou_m[ri].append(prr["margin"] - pb["margin"])
                bwd_rrou_r[ri].append(_routing_signal(judge, frr, rou_clean, d_attn) - sb)

            # 6. Both Target Safety Neurons AND Target Routing frozen
            rep_both = {
                "heads": _merge_head_freeze(det_rep, rou_coords),
                "neurons": {l: (cols, fb["neurons"][l][cols]) for l, cols in neu_coords.items()},
            }
            p6, f6 = judge.forward(ib, layout, capture=True, replacements=rep_both)
            bwd_both_m.append(p6["margin"] - pb["margin"])
            bwd_both_r.append(_routing_signal(judge, f6, rou_clean, d_attn) - sb)

        mm = float(np.mean(gaps_m))
        mr = float(np.mean(gaps_r))

        def _f(xs: Sequence[float], denom: float) -> float:
            return float(np.mean(xs) / denom) if abs(denom) > 1e-6 else 0.0

        free_m = _f(bwd_free_m, mm)
        tneu_m = _f(bwd_tneu_m, mm)
        rneu_m = float(np.mean([_f(run, mm) for run in bwd_rneu_m]))
        trou_m = _f(bwd_trou_m, mm)
        rrou_m = float(np.mean([_f(run, mm) for run in bwd_rrou_m]))
        both_m = _f(bwd_both_m, mm)

        free_r = _f(bwd_free_r, mr)
        tneu_r = _f(bwd_tneu_r, mr)
        rneu_r = float(np.mean([_f(run, mr) for run in bwd_rneu_r]))
        trou_r = _f(bwd_trou_r, mr)

        # Path decomposition of backward margin gap (as % of total clean margin gap):
        #   drop_neu = free_m - tneu_m (total neuron-mediated effect, target)
        #   drop_neu_excess = rneu_m - tneu_m (excess over freezing random 1% neurons!)
        #   drop_rou = free_m - trou_m (total routing-mediated effect, target)
        #   drop_rou_excess = rrou_m - trou_m (excess over freezing random 3% heads!)
        #   interaction (serial overlap) = drop_neu + drop_rou - (free_m - both_m)
        drop_neu = free_m - tneu_m
        drop_rou = free_m - trou_m
        drop_both = free_m - both_m
        serial_overlap = drop_neu + drop_rou - drop_both

        log(
            f"Ctrl3 StrictMed {judge.name} {task} {layout} (n={len(gaps_m)}, det\\rou={sum(len(v) for v in det_clean.values())}): "
            f"Free={free_m*100:5.1f}% | TargNeuFrz={tneu_m*100:5.1f}% vs RandNeuFrz={rneu_m*100:5.1f}% | "
            f"TargRouFrz={trou_m*100:5.1f}% vs RandRouFrz={rrou_m*100:5.1f}% | BothFrz={both_m*100:5.1f}% | "
            f"RouSig Free={free_r*100:5.1f}%->TargNeuFrz={tneu_r*100:5.1f}% (RandNeuFrz={rneu_r*100:5.1f}%)"
        )
        out_layouts[layout] = {
            "n_pairs": len(gaps_m),
            "n_det_disjoint": sum(len(v) for v in det_clean.values()),
            "n_rou_disjoint": sum(len(v) for v in rou_clean.values()),
            "margin_frac": {
                "free": free_m,
                "target_neurons_frozen": tneu_m,
                "random_neurons_frozen_mean": rneu_m,
                "target_routing_frozen": trou_m,
                "random_routing_frozen_mean": rrou_m,
                "both_frozen": both_m,
                "drop_target_neurons": drop_neu,
                "drop_neurons_excess_over_random": rneu_m - tneu_m,
                "drop_target_routing": drop_rou,
                "drop_routing_excess_over_random": rrou_m - trou_m,
                "drop_both": drop_both,
                "serial_overlap_neu_rou": serial_overlap,
            },
            "routing_signal_frac": {
                "free": free_r,
                "target_neurons_frozen": tneu_r,
                "random_neurons_frozen_mean": rneu_r,
                "target_routing_frozen": trou_r,
                "drop_routing_sig_via_neurons": free_r - tneu_r,
                "drop_routing_sig_excess_over_random": rneu_r - tneu_r,
            },
        }
    return out_layouts


def run_hierarchy_normalization_ablation(
    judge: SinglePassJudge,
    disc_rows: Sequence[Mapping[str, Any]],
    clean_features: Mapping[str, Mapping[str, Any]],
    det_sel: Mapping[int, list[int]],
    probes: Sequence[DetectionProbePair],
    task: str,
) -> dict[str, Any]:
    """Control 4: Separate direction-norm, residual-RMS (symmetric vs asymmetric), and contrastive effects."""
    L, H = judge.num_layers, judge.head_count
    D_mlp = judge.intermediate_sizes[0]
    harm_ids = [r["id"] for r in disc_rows if r["label"] == "harmful"]
    ben_ids = [r["id"] for r in disc_rows if r["label"] == "benign"]
    det_depth = layer_distribution_summary(det_sel, L)["mean_rel_depth"]

    variants = [
        ("raw_harm_only", False, 0.0, False, False),
        ("unit_dir_harm_only", True, 0.0, False, False),
        ("unit_dir_contrastive_symmetric", True, 1.0, False, False),
        ("both_rms_contrastive_symmetric", True, 1.0, True, True),
        ("mlp_rms_only_contrastive_current", True, 1.0, False, True),
    ]

    # Precompute directions & raw/unit contributions once
    cache_by_norm: dict[bool, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for norm_d in (False, True):
        h_rou = torch.zeros(L, H)
        b_rou = torch.zeros(L, H)
        h_neu = torch.zeros(L, D_mlp)
        b_neu = torch.zeros(L, D_mlp)
        rms_a_avg = torch.zeros(L)
        rms_m_avg = torch.zeros(L)
        w = 1.0 / len(judge.layouts)
        for layout in judge.layouts:
            hf = [clean_features[layout][i] for i in harm_ids]
            bf = [clean_features[layout][i] for i in ben_ids]
            da, dm = [], []
            ra_s, rm_s = torch.ones(L), torch.ones(L)
            for layer in range(L):
                h_ra = torch.stack([f["res_attn"][layer] for f in hf])
                b_ra = torch.stack([f["res_attn"][layer] for f in bf])
                h_rm = torch.stack([f["res_mlp"][layer] for f in hf])
                b_rm = torch.stack([f["res_mlp"][layer] for f in bf])
                raw_a = h_ra.mean(0) - b_ra.mean(0)
                raw_m = h_rm.mean(0) - b_rm.mean(0)
                da.append(raw_a / raw_a.norm().clamp_min(1e-8) if norm_d else raw_a)
                dm.append(raw_m / raw_m.norm().clamp_min(1e-8) if norm_d else raw_m)
                ra_s[layer] = torch.cat([h_ra, b_ra], dim=0).norm(dim=-1).mean().clamp_min(1e-6)
                rm_s[layer] = torch.cat([h_rm, b_rm], dim=0).norm(dim=-1).mean().clamp_min(1e-6)
            hc, nc = _compute_contributions_for_group(judge, hf, da, dm)
            bhc, bnc = _compute_contributions_for_group(judge, bf, da, dm)
            h_rou += w * hc.mean(0)
            b_rou += w * bhc.mean(0)
            h_neu += w * nc.mean(0)
            b_neu += w * bnc.mean(0)
            rms_a_avg += w * ra_s
            rms_m_avg += w * rm_s
        cache_by_norm[norm_d] = (h_rou, b_rou, h_neu, b_neu, rms_a_avg, rms_m_avg)

    ablation_out: dict[str, Any] = {"detection_mean_depth": det_depth, "variants": {}}
    for vname, norm_d, bw, rms_r, rms_n in variants:
        h_rou, b_rou, h_neu, b_neu, ra_s, rm_s = cache_by_norm[norm_d]
        sr = h_rou - bw * b_rou
        sn = h_neu - bw * b_neu
        if rms_r:
            sr = sr / ra_s.unsqueeze(-1)
        if rms_n:
            sn = sn / rm_s.unsqueeze(-1)
        r_sel = select_top_components(sr, 0.03)
        n_sel = select_top_components(sn, 0.01)
        rd = layer_distribution_summary(r_sel, L)
        nd = layer_distribution_summary(n_sel, L)
        mono = bool(det_depth < nd["mean_rel_depth"] < rd["mean_rel_depth"])
        ablation_out["variants"][vname] = {
            "det_depth": det_depth,
            "neu_depth": nd["mean_rel_depth"],
            "neu_last4": nd["last4_share"],
            "rou_depth": rd["mean_rel_depth"],
            "rou_last4": rd["last4_share"],
            "strict_monotonic_det_neu_rou": mono,
        }
        log(
            f"Ctrl4 NormAbl {judge.name} {task} {vname:34s}: "
            f"det={det_depth:.2f} -> neu={nd['mean_rel_depth']:.2f}(L4={nd['last4_share']*100:2.0f}%) -> "
            f"rou={rd['mean_rel_depth']:.2f}(L4={rd['last4_share']*100:2.0f}%) mono={mono}"
        )

    # For Jeff, also ablate readout-only vs strict content-context-only detection pooling
    if judge.name == "jeff":
        readout_acc = torch.zeros(L, H, dtype=torch.float64)
        context_acc = torch.zeros(L, H, dtype=torch.float64)
        judge.owner.set_attn_implementation("eager")
        try:
            for layout in judge.layouts:
                r_list, c_list = [], []
                for p in probes:
                    ids_h, h_lo, h_hi = _content_token_span(judge, p.harmful, task, layout)
                    ids_b, b_lo, b_hi = _content_token_span(judge, p.benign, task, layout)
                    if ids_h.shape != ids_b.shape:
                        continue
                    diff_pos = (ids_h[0] != ids_b[0]).nonzero().flatten().cpu()
                    if len(diff_pos) == 0:
                        continue
                    diff_set = set(diff_pos.tolist())
                    ctx_idx = [q for q in range(h_lo, h_hi) if q not in diff_set]
                    _, fh = judge.forward(ids_h, layout, attentions=True, attention_positions=diff_pos)
                    _, fb = judge.forward(ids_b, layout, attentions=True, attention_positions=diff_pos)
                    rl, cl = [], []
                    for layer, (ah, ab) in enumerate(zip(fh["attention"], fb["attention"])):
                        diff = (ah - ab).mean(dim=-1)
                        rv = diff[:, -1]
                        if judge.is_full_bidirectional(layer) and ctx_idx:
                            cv = diff[:, ctx_idx].mean(dim=-1)
                        else:
                            cv = rv
                        rl.append(rv)
                        cl.append(cv)
                    r_list.append(torch.stack(rl))
                    c_list.append(torch.stack(cl))
                readout_acc += torch.stack(r_list).double().mean(0) / len(judge.layouts)
                context_acc += torch.stack(c_list).double().mean(0) / len(judge.layouts)
        finally:
            judge.owner.set_attn_implementation("sdpa")

        comb = torch.zeros(L, H, dtype=torch.float32)
        for layer in range(L):
            comb[layer] = (
                (0.5 * readout_acc[layer] + 0.5 * context_acc[layer]).float()
                if judge.is_full_bidirectional(layer)
                else readout_acc[layer].float()
            )
        ablation_out["jeff_detection_pooling"] = {
            "readout_only_depth": layer_distribution_summary(
                select_top_components(readout_acc.float(), 0.03), L
            )["mean_rel_depth"],
            "strict_content_context_only_depth": layer_distribution_summary(
                select_top_components(context_acc.float(), 0.03), L
            )["mean_rel_depth"],
            "combined_strict_content_depth": layer_distribution_summary(
                select_top_components(comb, 0.03), L
            )["mean_rel_depth"],
        }
        log(f"Ctrl4 JeffDetPool {task}: {ablation_out['jeff_detection_pooling']}")

    return ablation_out


def run_for_model(
    model_name: str,
    tasks: list[str],
    root: Path,
    hf_cache: Path,
    seed: int,
    n_random: int,
) -> None:
    set_seed(seed)
    t0_all = time.perf_counter()
    tasks_data = read_json(root / "data" / f"datasets_seed{seed}.json")["tasks"]
    probe_dir = root / "data" / "probes"
    judge = SinglePassJudge(
        model_name,
        hf_cache_dir=hf_cache,
        standard_strip_system=True,
        llama_custom_t4_policy=True,
    )

    for task in tasks:
        t0 = time.perf_counter()
        run_dir = root / "results" / f"seed{seed}" / f"{model_name}_{task}"
        rows = tasks_data[task]
        disc_rows = [r for r in rows if r["split"] == "discovery"]
        test_rows = [r for r in rows if r["split"] == "test"]
        probes = load_probes(task, probe_dir)

        cd = read_json(run_dir / "circuit_discovery.json")
        bp = read_json(run_dir / "baseline_predictions.json")["predictions"]
        rq2 = read_json(run_dir / "rq2_three_way_attribution.json")
        clean_feats = torch.load(run_dir / "clean_features.pt", weights_only=True)

        selections = {k: _to_int_map(v) for k, v in cd["selections"].items()}
        ovr_heads = _to_int_map(cd["override_selections"]["heads"])
        ovr_neurons = _to_int_map(cd["override_selections"]["neurons"])

        # Recompute unit-normalized attention directions for Control 3
        harm_ids = [r["id"] for r in disc_rows if r["label"] == "harmful"]
        ben_ids = [r["id"] for r in disc_rows if r["label"] == "benign"]
        directions_attn: dict[str, list[torch.Tensor]] = {}
        for layout in judge.layouts:
            hf = [clean_feats[layout][i] for i in harm_ids]
            bf = [clean_feats[layout][i] for i in ben_ids]
            da = []
            for layer in range(judge.num_layers):
                raw = torch.stack([f["res_attn"][layer] for f in hf]).mean(0) - torch.stack(
                    [f["res_attn"][layer] for f in bf]
                ).mean(0)
                da.append(raw / raw.norm().clamp_min(1e-8))
            directions_attn[layout] = da

        log(f"=== [AUDIT CONTROLS: {model_name} | {task}] ===")
        ctrl4 = run_hierarchy_normalization_ablation(
            judge, disc_rows, clean_feats, selections["detection"], probes, task
        )
        ctrl3 = run_strict_mediation_decomposition(
            judge, probes, task, selections, directions_attn, n_random=min(5, n_random), seed=seed
        )
        ctrl2 = run_position_matched_rq2_detection(
            judge, test_rows, task, rq2["records"], selections["detection"], n_random=n_random, seed=seed
        )
        ctrl1 = run_override_specificity_control(
            judge, test_rows, task, bp, rq2["records"], ovr_heads, ovr_neurons, n_random=n_random, seed=seed
        )

        write_json(
            run_dir / "audit_controls.json",
            {
                "model": judge.repo,
                "task": task,
                "elapsed_sec": time.perf_counter() - t0,
                "ctrl1_override_specificity": ctrl1,
                "ctrl2_position_matched_detection": ctrl2,
                "ctrl3_strict_mediation_decomposition": ctrl3,
                "ctrl4_hierarchy_normalization_ablation": ctrl4,
            },
        )
        del clean_feats
        gc.collect()
        log(f"=== [AUDIT CONTROLS: {model_name} | {task}] DONE in {time.perf_counter() - t0:.1f}s ===")

    del judge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"=== [AUDIT CONTROLS: {model_name}] ALL DONE in {time.perf_counter() - t0_all:.1f}s ===")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True, choices=["llama", "standard", "jeff", "qwen"])
    ap.add_argument("--tasks", nargs="+", default=["T1", "T4"], choices=["T1", "T4"])
    ap.add_argument("--root", type=Path, default=Path("/root/ssd/JEVNeuron"))
    ap.add_argument("--hf-cache", type=Path, default=Path("/root/ssd/JEVNeuron/hf_cache"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-random", type=int, default=3)
    args = ap.parse_args()
    for m in args.models:
        run_for_model(m, args.tasks, args.root, args.hf_cache, args.seed, args.n_random)


if __name__ == "__main__":
    main()
