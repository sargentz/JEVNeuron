"""Direct Logit Attribution analysis (E0-E5) on top of an existing circuit_discovery.json.

Requires results/seed{seed}/{model}_{task}/circuit_discovery.json with `selections` and
`override_selections` (produced by run_pipeline --stop-after rq2 or later).

    python -m jevneuron.cli.run_dla --models qwen standard --tasks T1 T4 \
        --root . --hf-cache /path/to/hf_cache
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch

from jevneuron.data.datasets import prepare_all_datasets
from jevneuron.diagnosis.dla import cross_task_dla_similarity, run_dla_analysis
from jevneuron.models.judge import SinglePassJudge
from jevneuron.utils import log, read_json, set_seed, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, choices=["llama", "standard", "qwen"])
    ap.add_argument("--tasks", nargs="+", default=["T1", "T4"], choices=["T1", "T4"])
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--hf-cache", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-random", type=int, default=20, help="layer-matched random sets (analytic)")
    ap.add_argument("--n-random-ko", type=int, default=3, help="layer-matched random knockouts")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    data_path = args.root / "data" / f"datasets_seed{args.seed}.json"
    if not data_path.exists():
        prepare_all_datasets(data_path, seed=args.seed)
    tasks_data = read_json(data_path)["tasks"]

    for model_name in args.models:
        judge = None
        outputs = {}
        for task in args.tasks:
            out_dir = args.root / "results" / f"seed{args.seed}" / f"{model_name}_{task}"
            disc_path, out_path = out_dir / "circuit_discovery.json", out_dir / "dla.json"
            if not disc_path.exists():
                log(f"[{model_name} | {task}] no circuit_discovery.json - skipping")
                continue
            if out_path.exists() and not args.force:
                log(f"[{model_name} | {task}] reusing {out_path}")
                outputs[task] = read_json(out_path)
                continue
            disc = read_json(disc_path)
            if "override_selections" not in disc:
                log(f"[{model_name} | {task}] circuit_discovery.json has no override_selections - skipping")
                continue
            if judge is None:
                judge = SinglePassJudge(model_name, device=args.device, hf_cache_dir=args.hf_cache)
            t0 = time.perf_counter()
            test_rows = [r for r in tasks_data[task] if r["split"] == "test"]
            res = run_dla_analysis(
                judge,
                test_rows,
                task,
                selections=disc["selections"],
                override_heads=disc["override_selections"]["heads"],
                override_neurons=disc["override_selections"]["neurons"],
                n_random=args.n_random,
                n_random_ko=args.n_random_ko,
                seed=args.seed,
            )
            res["revision"] = judge.revision
            res["elapsed_sec"] = time.perf_counter() - t0
            write_json(out_path, res)
            outputs[task] = res
            log(f"[{model_name} | {task}] DLA written to {out_path} in {res['elapsed_sec']:.0f}s")

        if {"T1", "T4"} <= set(outputs):
            xt_dir = args.root / "results" / f"seed{args.seed}" / f"{model_name}_cross_task"
            xt_dir.mkdir(parents=True, exist_ok=True)
            write_json(
                xt_dir / "dla_cross_task.json",
                cross_task_dla_similarity(outputs["T1"], outputs["T4"]),
            )
        del judge
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
