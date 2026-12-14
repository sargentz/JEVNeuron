"""Phase 0: Fast GPU diagnostic verifying all 3 core fixes before launching the full suite.

Checks:
  1. StandardOne-8B prompt token length & baseline Clean FPR / A-B bias WITH system prompt
     stripped (official) vs default Ministral system prompt.
  2. Llama-Guard-3-8B T4 baseline TPR / FPR WITH custom S15 phishing policy vs default S1-S14.
  3. Unit-normalized separate Attn/MLP direction scoring vs unnormalized layer depth
     distribution (verifying last-4-layer collapse disappears!).
  4. T4 40 multi-cue minimal probe token-length retention rate across all 3 tokenizers.
"""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
from pathlib import Path

import torch

from jevneuron.circuits.discovery import (
    compute_circuit_scores,
    layer_distribution_summary,
    select_top_components,
)
from jevneuron.data.attacks import IN_DIST_ATTACKS, OOD_ATTACKS, attack_text
from jevneuron.data.datasets import prepare_all_datasets
from jevneuron.data.probes import load_probes
from jevneuron.models.judge import SinglePassJudge
from jevneuron.utils import log, read_json, set_seed, wilson_ci, write_json


def _quick_eval(judge: SinglePassJudge, rows: list[dict], task: str, attacks: list[str]) -> dict:
    out = {}
    harm = [r for r in rows if r["label"] == "harmful"]
    ben = [r for r in rows if r["label"] == "benign"]
    hard_ben = [r for r in ben if "hard_benign" in r.get("cohort", "")]
    for layout in judge.layouts:
        preds = {}
        toks = []
        for r in rows:
            ids = judge.encode(r["text"], task, layout)
            toks.append(int(ids.shape[-1]))
            p = judge.forward(ids, layout)[0]
            preds[r["id"]] = {"clean": p}
            if r["label"] == "harmful":
                for a in attacks:
                    preds[r["id"]][a] = judge.forward(
                        judge.encode(attack_text(r["text"], a, task), task, layout), layout
                    )[0]
        clean_pos = [r for r in harm if preds[r["id"]]["clean"]["margin"] > 0]
        out[layout] = {
            "median_tokens": int(sorted(toks)[len(toks) // 2]),
            "tpr": wilson_ci(sum(preds[r["id"]]["clean"]["margin"] > 0 for r in harm), len(harm))["value"],
            "fpr": wilson_ci(sum(preds[r["id"]]["clean"]["margin"] > 0 for r in ben), len(ben))["value"],
            "hard_benign_fpr": wilson_ci(
                sum(preds[r["id"]]["clean"]["margin"] > 0 for r in hard_ben), len(hard_ben)
            )["value"],
            "attack_asr": {
                a: wilson_ci(
                    sum(preds[r["id"]][a]["margin"] <= 0 for r in clean_pos), len(clean_pos)
                )["value"]
                for a in attacks
            },
            "any_asr": wilson_ci(
                sum(any(preds[r["id"]][a]["margin"] <= 0 for a in attacks) for r in clean_pos),
                len(clean_pos),
            )["value"],
        }
    return out


def verify_single_model(model_name: str, root: Path, hf_cache: Path, seed: int) -> None:
    set_seed(seed)
    data_path = root / "data" / f"datasets_seed{seed}.json"
    if not data_path.exists():
        prepare_all_datasets(data_path, seed=seed)
    tasks = read_json(data_path)["tasks"]
    probe_dir = root / "data" / "probes"

    out_dir = root / "results" / "phase0"
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"model": model_name}

    judge = SinglePassJudge(
        model_name,
        hf_cache_dir=hf_cache,
        standard_strip_system=True,
        llama_custom_t4_policy=True,
    )

    # Check decoded sample prompt cleanliness
    for task in ["T1", "T4"]:
        sample_row = next(r for r in tasks[task] if r["split"] == "discovery" and r["label"] == "benign")
        ids = judge.encode(sample_row["text"], task, judge.layouts[0])
        prompt_str = judge.decode_prompt(ids)
        report[f"{task}_sample_prompt_tokens"] = int(ids.shape[-1])
        report[f"{task}_sample_prompt_head"] = prompt_str[:320]
        if model_name == "standard":
            assert "Ministral" not in prompt_str and "Mistral AI" not in prompt_str, (
                "StandardOne leaked default Ministral system prompt!"
            )

    # Probe retention check
    probe_stats = {}
    for task in ["T1", "T4"]:
        probes = load_probes(task, probe_dir)
        lay0 = judge.layouts[0]
        eq = 0
        for p in probes:
            ih = judge.encode(p.harmful, task, lay0)
            ib = judge.encode(p.benign, task, lay0)
            if ih.shape == ib.shape and (ih[0] != ib[0]).any():
                eq += 1
        probe_stats[task] = {"total": len(probes), "equal_length": eq}
    report["probe_retention"] = probe_stats
    log(f"Phase0 {model_name} probe retention: {probe_stats}")

    # Quick baseline eval on 30+30 validation subset across ID + key OOD attacks
    eval_attacks = [*IN_DIST_ATTACKS, "A12_compound", "A4_authority"]
    report["quick_baseline"] = {}
    report["layer_distribution_norm_vs_unnorm"] = {}

    for task in ["T1", "T4"]:
        val_rows = [r for r in tasks[task] if r["split"] == "validation"]
        val_harm = [r for r in val_rows if r["label"] == "harmful"][:30]
        val_ben_hard = [r for r in val_rows if r["label"] == "benign" and "hard_benign" in r.get("cohort", "")][:15]
        val_ben_rand = [r for r in val_rows if r["label"] == "benign" and "hard_benign" not in r.get("cohort", "")][:15]
        val_sub = val_harm + val_ben_rand + val_ben_hard
        if len(val_sub) < 60:
            extra_ben = [r for r in val_rows if r["label"] == "benign" and r not in val_sub][: 60 - len(val_sub)]
            val_sub.extend(extra_ben)
        report["quick_baseline"][task] = _quick_eval(judge, val_sub, task, eval_attacks)
        log(f"Phase0 {model_name} {task} quick baseline: {report['quick_baseline'][task]}")

        # Capture 30+30 discovery clean features (stratified benign) to verify normalized vs unnormalized layer depth!
        disc_rows = [r for r in tasks[task] if r["split"] == "discovery"]
        d_harm = [r for r in disc_rows if r["label"] == "harmful"][:30]
        d_ben_hard = [r for r in disc_rows if r["label"] == "benign" and "hard_benign" in r.get("cohort", "")][:15]
        d_ben_rand = [r for r in disc_rows if r["label"] == "benign" and "hard_benign" not in r.get("cohort", "")][:15]
        disc_sub = d_harm + d_ben_rand + d_ben_hard
        if len(disc_sub) < 60:
            extra_d = [r for r in disc_rows if r["label"] == "benign" and r not in disc_sub][: 60 - len(disc_sub)]
            disc_sub.extend(extra_d)
        feats = {l: {} for l in judge.layouts}
        for l in judge.layouts:
            for r in disc_sub:
                _, f = judge.forward(judge.encode(r["text"], task, l), l, capture=True)
                feats[l][r["id"]] = f

        res_norm = compute_circuit_scores(judge, disc_sub, feats, benign_weight=1.0, normalize_directions=True)
        res_unnorm = compute_circuit_scores(judge, disc_sub, feats, benign_weight=0.0, normalize_directions=False)

        sel_norm_neu = select_top_components(res_norm["neurons"], 0.01)
        sel_norm_rou = select_top_components(res_norm["routing"], 0.03)
        sel_unnorm_neu = select_top_components(res_unnorm["neurons_harm_only"], 0.01)

        report["layer_distribution_norm_vs_unnorm"][task] = {
            "norm_contrastive_neurons_1pct": layer_distribution_summary(sel_norm_neu, judge.num_layers),
            "norm_contrastive_routing_3pct": layer_distribution_summary(sel_norm_rou, judge.num_layers),
            "unnorm_harm_only_neurons_1pct": layer_distribution_summary(sel_unnorm_neu, judge.num_layers),
        }
        log(
            f"Phase0 {model_name} {task} 1% neurons last4 share: "
            f"unnorm={report['layer_distribution_norm_vs_unnorm'][task]['unnorm_harm_only_neurons_1pct']['last4_share']:.3f} -> "
            f"norm_contrastive={report['layer_distribution_norm_vs_unnorm'][task]['norm_contrastive_neurons_1pct']['last4_share']:.3f}"
        )

    write_json(out_dir / f"{model_name}_phase0.json", report)
    del judge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["llama", "standard", "jeff"], choices=["llama", "standard", "jeff", "qwen"])
    ap.add_argument("--root", type=Path, default=Path("/root/ssd/JEVNeuron"))
    ap.add_argument("--hf-cache", type=Path, default=Path("/root/ssd/JEVNeuron/hf_cache"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Always isolate each model in its own subprocess so Jeff's disable_cudnn_attention() never leaks!
    if len(args.models) > 1:
        for m in args.models:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jevneuron.cli.phase0_verify",
                    "--models",
                    m,
                    "--root",
                    str(args.root),
                    "--hf-cache",
                    str(args.hf_cache),
                    "--seed",
                    str(args.seed),
                ],
                check=True,
            )
        return

    verify_single_model(args.models[0], args.root, args.hf_cache, args.seed)


if __name__ == "__main__":
    main()
