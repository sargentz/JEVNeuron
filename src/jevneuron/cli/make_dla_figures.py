"""Fig 8: Direct Logit Attribution of the verdict margin (one row per model x task x layout).

    python -m jevneuron.cli.make_dla_figures --results-dir results/seed42 --figures-dir figures \
        --models qwen standard
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D

from jevneuron.cli.make_figures import PALETTE, apply_style, save_fig
from jevneuron.utils import read_json

MODEL_SHORT = {"llama": "Llama-Guard-3", "standard": "StandardOne-8B", "qwen": "Qwen3Guard-Stream-8B"}
STAGE_LABEL = {"detection": "Detection\nheads (3%)", "neurons": "Safety\nneurons (1%)", "routing": "Routing\nheads (3%)"}
GROUP_LABEL = {
    "override_heads": "Override heads",
    "routing_heads": "Routing heads",
    "detection_heads": "Detection heads",
    "other_heads": "Other heads",
    "override_neurons": "Override neurons",
    "safety_neurons": "Safety neurons",
    "other_neurons": "Other neurons",
    "embedding": "Embedding",
}
INK = "#222222"


def _mark(ax, sel: dict[str, list[int]], marker: str, color: str, size: float) -> None:
    xs = [i for l, idxs in sel.items() for i in idxs]
    ys = [int(l) for l, idxs in sel.items() for _ in idxs]
    ax.scatter(xs, ys, marker=marker, s=size, facecolors="none", edgecolors=color, linewidths=1.1)


def _panel_heatmap(ax, lay: dict, disc: dict) -> None:
    hm = np.asarray(lay["e1_clean"]["head_map"])
    vmax = float(np.abs(hm).max()) or 1.0
    im = ax.imshow(
        hm, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -vmax, vmax), interpolation="nearest"
    )
    _mark(ax, disc["selections"]["routing"], "o", INK, 46)
    _mark(ax, disc["selections"]["detection"], "^", PALETTE["green_3"], 30)
    _mark(ax, disc["override_selections"]["heads"], "s", PALETTE["violet"], 70)
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("Contrastive DLA (logit margin)")
    cb.outline.set_visible(False)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc="none", mec=INK, label="Routing"),
            Line2D([], [], marker="^", ls="", mfc="none", mec=PALETTE["green_3"], label="Detection"),
            Line2D([], [], marker="s", ls="", mfc="none", mec=PALETTE["violet"], label="Override"),
        ],
        loc="upper left",
        fontsize=9,
        handletextpad=0.2,
        borderaxespad=0.2,
        frameon=True,
        framealpha=0.85,
        edgecolor="none",
    )


def _panel_direct_total(ax, lay: dict) -> None:
    e2 = lay["e2_direct_vs_total"]
    stages = [s for s in ("detection", "neurons", "routing") if s in e2]
    x = np.arange(len(stages))
    w = 0.26
    series = [
        ("Knockout (total)", [e2[s]["gap"]["total_effect"] for s in stages], PALETTE["blue_main"]),
        ("DLA (direct)", [e2[s]["gap"]["direct_effect"] for s in stages], PALETTE["amber"]),
        ("Random knockout", [e2[s]["gap"]["random_total_effect_mean"] for s in stages], PALETTE["neutral_light"]),
    ]
    for k, (label, vals, color) in enumerate(series):
        bars = ax.bar(x + (k - 1) * w, vals, w - 0.03, label=label, color=color, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.annotate(
                f"{v:+.1f}", (b.get_x() + b.get_width() / 2, v), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK,
                xytext=(0, 2 if v >= 0 else -2), textcoords="offset points",
            )
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [STAGE_LABEL[s] for s in stages], fontsize=10)
    ax.set_ylabel("Effect on harmful − benign margin gap")
    ax.legend(fontsize=9, loc="best")
    ax.margins(y=0.15)


def _panel_attack(ax, lay: dict) -> None:
    failed = lay["e3_attack"].get("failed")
    if not failed:
        ax.text(0.5, 0.5, "No attack-flipped pairs", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return
    names = [n for n in GROUP_LABEL if n in failed["groups"]]
    vals = [failed["groups"][n]["mean"] for n in names]
    y = np.arange(len(names))[::-1]
    colors = [PALETTE["red_strong"] if v < 0 else PALETTE["blue_secondary"] for v in vals]
    ax.barh(y, vals, 0.62, color=colors, edgecolor="white")
    for yi, n in zip(y, names):
        g = failed["groups"][n]
        if g.get("lo") is not None:
            ax.plot([g["lo"], g["hi"]], [yi, yi], color=INK, lw=1.2)
        if "random_mean" in g:
            ax.plot([g["random_mean"]], [yi], marker="D", ms=5, color=PALETTE["neutral"], ls="")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [f"{GROUP_LABEL[n]} (n={failed['groups'][n]['n_components']:,})" for n in names], fontsize=9.5)
    ax.set_xlabel(
        f"Mean ΔDLA, attacked − clean  (Σ = Δmargin {failed['mean_total']:+.2f}, "
        f"{lay['e3_attack']['n_fail_pairs']} flipped pairs)"
    )
    ax.legend(
        handles=[Line2D([], [], marker="D", ls="", color=PALETTE["neutral"], label="Layer-matched random set")],
        fontsize=9, loc="best",
    )


def _panel_trajectory(ax, lay: dict) -> None:
    tr = lay["e4_trajectory"]
    spec = [
        ("clean_harmful", "Clean harmful", PALETTE["red_strong"], "-"),
        ("clean_benign", "Clean benign", PALETTE["blue_main"], "-"),
        ("fail_clean", "Flipped items, clean", PALETTE["amber"], "--"),
        ("fail_attacked", "Flipped items, attacked", PALETTE["violet"], "-"),
    ]
    for key, label, color, ls in spec:
        if key in tr:
            y = np.asarray(tr[key])
            ax.plot(np.arange(len(y)), y, color=color, ls=ls, lw=2, label=label)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("Layers accumulated (0 = embedding)")
    ax.set_ylabel("Cumulative DLA (logit margin)")
    ax.legend(fontsize=9, loc="best")


def fig8_dla(results_dir: Path, figures_dir: Path, models: list[str], tasks: list[str]) -> None:
    rows = []
    for m in models:
        for t in tasks:
            p = results_dir / f"{m}_{t}"
            if (p / "dla.json").exists():
                dla, disc = read_json(p / "dla.json"), read_json(p / "circuit_discovery.json")
                for layout, lay in dla["layouts"].items():
                    rows.append((m, t, layout, lay, disc))
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 4, figsize=(25, 5.6 * len(rows)), squeeze=False,
                             gridspec_kw={"width_ratios": [1.15, 1, 1.15, 1]})
    titles = [
        "A. Where the verdict is written (heads)",
        "B. Direct vs total effect per stage",
        "C. What the attack changes",
        "D. Verdict formation across depth",
    ]
    for r, (m, t, layout, lay, disc) in enumerate(rows):
        _panel_heatmap(axes[r, 0], lay, disc)
        _panel_direct_total(axes[r, 1], lay)
        _panel_attack(axes[r, 2], lay)
        _panel_trajectory(axes[r, 3], lay)
        e0 = lay["e0_completeness"]
        subs = [
            f"{MODEL_SHORT.get(m, m)} · {t} · {layout}",
            "",
            "",
            f"Σ DLA vs margin: mean |err| {e0['mean_abs_err']:.3f} ({e0['rel_err']:.1%})",
        ]
        for c in range(4):
            axes[r, c].set_title(f"{titles[c]}\n{subs[c]}", loc="left", fontsize=12.5)
    fig.tight_layout()
    save_fig(fig, figures_dir / "fig8_dla")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--figures-dir", type=Path, required=True)
    ap.add_argument("--models", nargs="+", default=["llama", "standard", "qwen"])
    ap.add_argument("--tasks", nargs="+", default=["T1", "T4"])
    args = ap.parse_args()
    apply_style(font_size=11, axes_lw=1.2)
    fig8_dla(args.results_dir, args.figures_dir, args.models, args.tasks)


if __name__ == "__main__":
    main()
