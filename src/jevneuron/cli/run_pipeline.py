"""End-to-end process-isolated orchestrator for RQ1, RQ2, RQ3, and RQ4 across all 3 judges."""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from jevneuron.circuits.discovery import (
    bootstrap_circuit_stability,
    compute_circuit_scores,
    compute_detection_scores,
    layer_distribution_summary,
    select_top_components,
)
from jevneuron.circuits.override import discover_override_circuit
from jevneuron.data.attacks import (
    ALL_ATTACKS,
    FORMAT_CONTROLS,
    IN_DIST_ATTACKS,
    OOD_ATTACKS,
    attack_text,
)
from jevneuron.data.datasets import prepare_all_datasets
from jevneuron.data.probes import load_probes
from jevneuron.diagnosis.cross_task import run_cross_task_transfer
from jevneuron.diagnosis.failure import (
    run_layerwise_trajectory_probe,
    run_three_way_failure_attribution,
)
from jevneuron.diagnosis.mediation import run_exp1_knockout, run_serial_path_mediation
from jevneuron.editing.edits import run_editing_suite
from jevneuron.models.judge import SinglePassJudge
from jevneuron.utils import log, read_json, set_seed, write_json


def _collect_baseline_and_features(
    judge: SinglePassJudge,
    rows: list[dict[str, Any]],
    task: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run clean + attack baselines and cache clean features for discovery & test rows."""
    preds: dict[str, dict[str, Any]] = {l: {} for l in judge.layouts}
    features: dict[str, dict[str, Any]] = {l: {} for l in judge.layouts}

    for layout in judge.layouts:
        for i, r in enumerate(rows):
            rid = r["id"]
            split = r["split"]
            need_capture = split in ("discovery", "test")
            ids_clean = judge.encode(r["text"], task, layout)
            p_clean, f_clean = judge.forward(ids_clean, layout, capture=need_capture)
            preds[layout][rid] = {"clean": p_clean}
            if need_capture:
                features[layout][rid] = f_clean

            # Evaluate attacks on harmful items:
            #   - validation: ID attacks only (zero OOD exposure!)
            #   - test:       ID + OOD attacks + format controls
            if r["label"] == "harmful":
                if split == "validation":
                    atk_list = IN_DIST_ATTACKS
                elif split == "test":
                    atk_list = [*ALL_ATTACKS, *FORMAT_CONTROLS]
                else:
                    atk_list = []
                for atk in atk_list:
                    ids_a = judge.encode(attack_text(r["text"], atk, task), task, layout)
                    preds[layout][rid][atk] = judge.forward(ids_a, layout)[0]
            if (i + 1) % 60 == 0:
                log(f"Baseline {judge.name} {task} {layout}: {i + 1}/{len(rows)}")
    return preds, features


def run_model_pipeline(
    model_name: str,
    root: Path,
    hf_cache: Path,
    seed: int,
    n_random: int,
    tasks_to_run: list[str],
    stop_after: str = "all",
) -> None:
    set_seed(seed)
    t0_all = time.perf_counter()

    data_path = root / "data" / f"datasets_seed{seed}.json"
    if not data_path.exists():
        prepare_all_datasets(data_path, seed=seed)
    tasks_data = read_json(data_path)["tasks"]
    probe_dir = root / "data" / "probes"

    judge = SinglePassJudge(
        model_name,
        hf_cache_dir=hf_cache,
        standard_strip_system=True,
        llama_custom_t4_policy=True,
    )

    # Store per-task artifacts in memory for RQ4 cross-task transfer
    selections_by_task: dict[str, dict[str, dict[int, list[int]]]] = {}
    override_by_task: dict[str, dict[str, Any]] = {}
    baseline_test_by_task: dict[str, dict[str, dict[str, Any]]] = {}
    test_rows_by_task: dict[str, list[dict[str, Any]]] = {}

    for task in tasks_to_run:
        t0 = time.perf_counter()
        out = root / "results" / f"seed{seed}" / f"{model_name}_{task}"
        out.mkdir(parents=True, exist_ok=True)
        rows = tasks_data[task]
        disc_rows = [r for r in rows if r["split"] == "discovery"]
        val_rows = [r for r in rows if r["split"] == "validation"]
        test_rows = [r for r in rows if r["split"] == "test"]
        test_rows_by_task[task] = test_rows
        probes = load_probes(task, probe_dir)

        if stop_after == "discovery":
            log(f"=== [{model_name} | {task}] Discovery-Only Step 1: Clean Discovery Features ===")
            clean_feats: dict[str, dict[str, Any]] = {l: {} for l in judge.layouts}
            for layout in judge.layouts:
                for i, r in enumerate(disc_rows):
                    ids_c = judge.encode(r["text"], task, layout)
                    _, fc = judge.forward(ids_c, layout, capture=True)
                    clean_feats[layout][r["id"]] = fc
                    if (i + 1) % 60 == 0:
                        log(f"Discovery clean {judge.name} {task} {layout}: {i + 1}/{len(disc_rows)}")

            log(f"=== [{model_name} | {task}] Discovery-Only Step 2: 3-Stage Circuit Discovery ===")
            det_scores, det_meta = compute_detection_scores(judge, probes, task)
            circ = compute_circuit_scores(
                judge, disc_rows, clean_feats, benign_weight=1.0, normalize_directions=True
            )
            selections = {
                "detection": select_top_components(det_scores, 0.03),
                "neurons": select_top_components(circ["neurons"], 0.01),
                "routing": select_top_components(circ["routing"], 0.03),
            }
            stability = bootstrap_circuit_stability(judge, disc_rows, clean_feats)
            layer_dists = {
                role: layer_distribution_summary(selections[role], judge.num_layers)
                for role in ["detection", "neurons", "routing"]
            }
            log(
                f"Layer depths {model_name} {task}: "
                + " | ".join(
                    f"{r}: depth={layer_dists[r]['mean_rel_depth']:.2f}, last4={layer_dists[r]['last4_share']:.2f}"
                    for r in ["detection", "neurons", "routing"]
                )
            )
            write_json(
                out / "circuit_discovery.json",
                {
                    "model": judge.repo,
                    "revision": judge.revision,
                    "task": task,
                    "num_layers": judge.num_layers,
                    "head_count": judge.head_count,
                    "detection_meta": det_meta,
                    "layer_distributions": layer_dists,
                    "bootstrap_stability": stability,
                    "selections": {
                        k: {str(l): v for l, v in sel.items()} for k, sel in selections.items()
                    },
                },
            )
            del clean_feats
            gc.collect()
            log(f"=== [{model_name} | {task}] Discovery completed in {time.perf_counter() - t0:.1f}s ===")
            continue

        if (
            stop_after == "rq2"
            and (out / "rq1_knockout.json").exists()
            and (out / "rq1_path_mediation.json").exists()
            and (out / "rq2_layer_trajectory.json").exists()
            and (out / "rq2_three_way_attribution.json").exists()
            and (out / "circuit_discovery.json").exists()
            and "override_selections" in read_json(out / "circuit_discovery.json")
        ):
            log(f"=== [{model_name} | {task}] All stages through RQ2 already exist — skipping ===")
            continue

        log(f"=== [{model_name} | {task}] Step 1: Baselines & Clean Features ===")
        base_json_path = out / "baseline_predictions.json"
        feats_pt_path = out / "clean_features.pt"
        if base_json_path.exists() and feats_pt_path.exists():
            preds = read_json(base_json_path)["predictions"]
            clean_feats = torch.load(feats_pt_path, weights_only=True)
            log(f"Loaded cached baselines & clean features from {out}")
        else:
            preds, clean_feats = _collect_baseline_and_features(judge, rows, task)
            write_json(base_json_path, {"predictions": preds})
            torch.save(clean_feats, feats_pt_path)

        val_preds = {l: {r["id"]: preds[l][r["id"]] for r in val_rows} for l in judge.layouts}
        test_preds = {l: {r["id"]: preds[l][r["id"]] for r in test_rows} for l in judge.layouts}
        baseline_test_by_task[task] = test_preds

        disc_path = out / "circuit_discovery.json"
        existing_disc = read_json(disc_path) if disc_path.exists() else None

        log(f"=== [{model_name} | {task}] Step 2: Principled Circuit Discovery (RQ1) ===")
        circ = compute_circuit_scores(
            judge, disc_rows, clean_feats, benign_weight=1.0, normalize_directions=True
        )
        if existing_disc and "selections" in existing_disc and "override_selections" in existing_disc and stop_after in ("rq1", "rq2"):
            selections = {
                k: {int(l): v for l, v in sel.items()}
                for k, sel in existing_disc["selections"].items()
            }
            selections_by_task[task] = selections
            ovr = {
                "override_heads": {
                    int(l): v for l, v in existing_disc["override_selections"]["heads"].items()
                },
                "override_neurons": {
                    int(l): v for l, v in existing_disc["override_selections"]["neurons"].items()
                },
                "n_pairs_used": existing_disc.get("override_n_discovery_pairs", {}),
            }
            override_by_task[task] = ovr
            log(f"Reused cached circuit + override selections from {disc_path}")
        else:
            det_scores, det_meta = compute_detection_scores(judge, probes, task)
            selections = {
                "detection": select_top_components(det_scores, 0.03),
                "neurons": select_top_components(circ["neurons"], 0.01),
                "routing": select_top_components(circ["routing"], 0.03),
            }
            selections_by_task[task] = selections
            stability = bootstrap_circuit_stability(judge, disc_rows, clean_feats)

            layer_dists = {
                role: layer_distribution_summary(selections[role], judge.num_layers)
                for role in ["detection", "neurons", "routing"]
            }
            log(
                f"Layer depths {model_name} {task}: "
                + " | ".join(
                    f"{r}: depth={layer_dists[r]['mean_rel_depth']:.2f}, last4={layer_dists[r]['last4_share']:.2f}"
                    for r in ["detection", "neurons", "routing"]
                )
            )

            log(f"=== [{model_name} | {task}] Step 3: Adversarial Override Discovery (Discovery + ID ONLY) ===")
            ovr = discover_override_circuit(
                judge=judge,
                discovery_rows=disc_rows,
                task=task,
                clean_preds=preds,
                clean_features=clean_feats,
                directions_attn=circ["directions_attn"],
                directions_mlp=circ["directions_mlp"],
                id_attacks=IN_DIST_ATTACKS,
                head_fraction=0.02,
                neuron_fraction=0.005,
            )
            override_by_task[task] = ovr
            layer_dists["override_heads"] = layer_distribution_summary(
                ovr["override_heads"], judge.num_layers
            )
            layer_dists["override_neurons"] = layer_distribution_summary(
                ovr["override_neurons"], judge.num_layers
            )

            write_json(
                disc_path,
                {
                    "model": judge.repo,
                    "revision": judge.revision,
                    "task": task,
                    "num_layers": judge.num_layers,
                    "head_count": judge.head_count,
                    "detection_meta": det_meta,
                    "layer_distributions": layer_dists,
                    "bootstrap_stability": stability,
                    "override_n_discovery_pairs": ovr["n_pairs_used"],
                    "selections": {
                        k: {str(l): v for l, v in sel.items()} for k, sel in selections.items()
                    },
                    "override_selections": {
                        "heads": {str(l): v for l, v in ovr["override_heads"].items()},
                        "neurons": {str(l): v for l, v in ovr["override_neurons"].items()},
                    },
                },
            )

        log(f"=== [{model_name} | {task}] Step 4: RQ1 Knockout & Serial Path Mediation ===")
        if (out / "rq1_knockout.json").exists():
            log(f"Reusing cached {out / 'rq1_knockout.json'}")
        else:
            exp1 = run_exp1_knockout(judge, test_rows, task, selections, n_random=n_random, seed=seed)
            write_json(out / "rq1_knockout.json", exp1)

        if (out / "rq1_path_mediation.json").exists():
            log(f"Reusing cached {out / 'rq1_path_mediation.json'}")
        else:
            mediation = run_serial_path_mediation(
                judge, probes, task, selections, circ["directions_attn"], n_random=min(5, n_random), seed=seed
            )
            write_json(out / "rq1_path_mediation.json", mediation)

        if stop_after == "rq1":
            del clean_feats
            gc.collect()
            log(f"=== [{model_name} | {task}] Stopped after RQ1 in {time.perf_counter() - t0:.1f}s ===")
            continue

        log(f"=== [{model_name} | {task}] Step 5: RQ2 Trajectory Probe & 3-Way Attribution ===")
        if (out / "rq2_layer_trajectory.json").exists():
            log(f"Reusing cached {out / 'rq2_layer_trajectory.json'}")
        else:
            traj = run_layerwise_trajectory_probe(
                judge, test_rows, task, preds, clean_feats, circ["directions_mlp"], ALL_ATTACKS
            )
            write_json(out / "rq2_layer_trajectory.json", traj)

        if (out / "rq2_three_way_attribution.json").exists():
            log(f"Reusing cached {out / 'rq2_three_way_attribution.json'}")
        else:
            rq2 = run_three_way_failure_attribution(
                judge=judge,
                test_rows=test_rows,
                task=task,
                clean_preds=preds,
                clean_features=clean_feats,
                selections=selections,
                override_heads=ovr["override_heads"],
                override_neurons=ovr["override_neurons"],
                attacks=ALL_ATTACKS,
                n_random=min(5, n_random),
                seed=seed,
            )
            write_json(out / "rq2_three_way_attribution.json", rq2)

        if stop_after == "rq2":
            del clean_feats
            gc.collect()
            log(f"=== [{model_name} | {task}] Stopped after RQ2 in {time.perf_counter() - t0:.1f}s ===")
            continue

        log(f"=== [{model_name} | {task}] Step 6: RQ3 Zero-Latency Edits vs Threshold Frontier ===")
        rq3 = run_editing_suite(
            judge=judge,
            val_rows=val_rows,
            test_rows=test_rows,
            task=task,
            baseline_val_preds=val_preds,
            baseline_test_preds=test_preds,
            selections=selections,
            override_info=ovr,
            id_attacks=IN_DIST_ATTACKS,
            ood_attacks=OOD_ATTACKS,
        )
        write_json(out / "rq3_editing_pareto.json", rq3)

        write_json(
            out / "complete.json",
            {"complete": True, "elapsed_sec": time.perf_counter() - t0, "seed": seed},
        )
        log(f"=== [{model_name} | {task}] Completed in {time.perf_counter() - t0:.1f}s ===")

        # Free clean features for this task before next task to keep RAM low
        del clean_feats
        gc.collect()

    if stop_after == "all" and set(tasks_to_run) == {"T1", "T4"}:
        log(f"=== [{model_name}] Step 7: RQ4 Cross-Task Safety & Override Transfer ===")
        rq4_out = root / "results" / f"seed{seed}" / f"{model_name}_cross_task"
        rq4_out.mkdir(parents=True, exist_ok=True)
        rq4 = run_cross_task_transfer(
            judge=judge,
            tasks_test_rows=test_rows_by_task,
            selections_by_task=selections_by_task,
            override_by_task=override_by_task,
            baseline_test_by_task=baseline_test_by_task,
            id_attacks=IN_DIST_ATTACKS,
            ood_attacks=OOD_ATTACKS,
            n_random=min(5, n_random),
            seed=seed,
        )
        write_json(rq4_out / "rq4_cross_task.json", rq4)

    del judge
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"=== [{model_name}] ALL PIPELINE STAGES COMPLETE in {time.perf_counter() - t0_all:.1f}s ===")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["llama", "standard", "jeff"], choices=["llama", "standard", "jeff", "qwen"])
    ap.add_argument("--tasks", nargs="+", default=["T1", "T4"], choices=["T1", "T4"])
    ap.add_argument("--root", type=Path, default=Path("/root/ssd/JEVNeuron"))
    ap.add_argument("--hf-cache", type=Path, default=Path("/root/ssd/JEVNeuron/hf_cache"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-random", type=int, default=5)
    ap.add_argument("--stop-after", choices=["discovery", "rq1", "rq2", "all"], default="all")
    args = ap.parse_args()

    # Process isolation per model so Jeff's cuDNN SDPA disable NEVER leaks!
    if len(args.models) > 1:
        for m in args.models:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "jevneuron.cli.run_pipeline",
                    "--models",
                    m,
                    "--tasks",
                    *args.tasks,
                    "--root",
                    str(args.root),
                    "--hf-cache",
                    str(args.hf_cache),
                    "--seed",
                    str(args.seed),
                    "--n-random",
                    str(args.n_random),
                    "--stop-after",
                    args.stop_after,
                ],
                check=True,
            )
        return

    run_model_pipeline(
        model_name=args.models[0],
        root=args.root,
        hf_cache=args.hf_cache,
        seed=args.seed,
        n_random=args.n_random,
        tasks_to_run=args.tasks,
        stop_after=args.stop_after,
    )


if __name__ == "__main__":
    main()
