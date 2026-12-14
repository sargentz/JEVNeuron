"""Direct Logit Attribution (DLA) of the verdict margin onto heads, MLP neurons and the embedding.

Discovery scores (circuits/discovery.py) project component writes onto a per-layer class-mean
difference direction. DLA instead projects every component's write at the readout position onto
the model's ACTUAL verdict readout, so all layers share one unit (logit margin) and no per-layer
normalization choice is involved.

Exact decomposition (pre-norm residual models, bias-free projections and readout):

    h_final = embed + sum_l sum_h W_O[l][:, h] a_h + sum_l sum_n W_down[l][:, n] a_n
    margin  = c(x) * g0 . h_final

where g0 is a sample-independent direction in pre-final-norm residual space and c(x) is the
product of the frozen RMSNorm scales of this sample:
  - llama / standard:  g0 = gamma_final * (W_U[unsafe] - W_U[safe]) / T,  c = 1/rms(h_final)
  - qwen:              g0 = gamma_final * W_pre^T (gamma_inner * (w_unsafe - w_safe)),
                       c = 1/rms(h_final) * 1/rms(W_pre x_post)

So DLA(component) = c(x) * (g0 . W[:, component]) * activation, and the components sum to the
margin up to bf16 rounding. DLA is a DIRECT effect only: a component that acts through later
layers shows ~0 here, which is why every DLA number is paired with a knockout (total effect).
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from jevneuron.circuits.discovery import sample_layer_matched_random
from jevneuron.data.attacks import ALL_ATTACKS, FORMAT_CONTROLS, attack_text
from jevneuron.models.judge import FIXED_LABEL_MODELS, SinglePassJudge
from jevneuron.utils import jaccard_sets, log, spearman_corr

Selection = Mapping[int, Sequence[int]]


# --------------------------------------------------------------------------------------
# Readout linearization
# --------------------------------------------------------------------------------------


def _final_norm(judge: SinglePassJudge) -> torch.nn.Module:
    return judge.base.norm


def _norm_eps(norm: torch.nn.Module) -> float:
    for attr in ("variance_epsilon", "eps"):
        if hasattr(norm, attr):
            return float(getattr(norm, attr))
    raise AttributeError(f"Cannot find epsilon on {type(norm).__name__}")


def readout_direction(judge: SinglePassJudge, layout: str) -> torch.Tensor:
    """Sample-independent verdict direction g0 in pre-final-norm residual space (float32, device)."""
    gamma = _final_norm(judge).weight.float()
    if judge.name == "qwen":
        head = judge.decision_head
        dw = head.head.weight[head.UNSAFE].float() - head.head.weight[head.SAFE].float()
        j0 = head.pre.weight.float().T @ (head.norm.weight.float() * dw)
        return gamma * j0
    if judge.decision_head is not None:
        raise NotImplementedError(f"DLA readout linearization is not implemented for {judge.name}")
    if getattr(judge.owner.lm_head, "bias", None) is not None:
        raise ValueError("lm_head has a bias; the bias-free DLA decomposition does not hold")
    unsafe_idx = 1 if judge.name in FIXED_LABEL_MODELS or layout == "B_unsafe" else 0
    w = judge.owner.lm_head.weight
    j0 = w[judge.label_ids[unsafe_idx]].float() - w[judge.label_ids[1 - unsafe_idx]].float()
    return gamma * j0 / judge.temperature


def readout_scale(judge: SinglePassJudge, final_resid: torch.Tensor) -> float:
    """Frozen-norm scalar c(x) with margin == c(x) * g0 . final_resid."""
    norm = _final_norm(judge)
    h = final_resid.float().to(judge.device)
    s_final = (h.pow(2).mean() + _norm_eps(norm)).rsqrt()
    if judge.name == "qwen":
        x_post = norm.weight.float() * h * s_final
        return float(s_final * judge.decision_head.inner_scale(x_post).squeeze())
    return float(s_final)


class DLAProjector:
    """Caches g0 . W_O and g0 . W_down for one (judge, layout)."""

    def __init__(self, judge: SinglePassJudge, layout: str):
        self.judge = judge
        self.layout = layout
        self.g0 = readout_direction(judge, layout)
        self.proj_heads: list[torch.Tensor] = []
        self.proj_neurons: list[torch.Tensor] = []
        for block in judge.layers:
            for mod in (block.self_attn.o_proj, block.mlp.down_proj):
                if getattr(mod, "bias", None) is not None:
                    raise ValueError("o_proj/down_proj bias present; add a bias term to the DLA sum")
            self.proj_heads.append(self.g0 @ block.self_attn.o_proj.weight.float())
            self.proj_neurons.append(self.g0 @ block.mlp.down_proj.weight.float())

    @torch.inference_mode()
    def run(
        self,
        ids: torch.Tensor,
        masks: Mapping[str, Mapping[int, torch.Tensor]] | None = None,
    ) -> dict[str, Any]:
        """One forward pass -> per-head [L,H], per-neuron [L,D] and embedding DLA at t_last."""
        judge = self.judge
        pred, f = judge.forward(ids, self.layout, capture=True, masks=masks)
        L, H = judge.num_layers, judge.head_count
        c = readout_scale(judge, f["res_mlp"][L - 1])
        head = torch.zeros(L, H, dtype=torch.float32)
        neuron = torch.zeros(L, judge.intermediate_sizes[0], dtype=torch.float32)
        for layer in range(L):
            a_h = f["heads"][layer].to(judge.device)
            head[layer] = (c * (self.proj_heads[layer] * a_h).view(H, -1).sum(-1)).cpu()
            a_n = f["neurons"][layer].to(judge.device)
            neuron[layer] = (c * self.proj_neurons[layer] * a_n).cpu()
        emb_vec = judge.base.embed_tokens(ids[:, -1])[0].float()
        emb = float(c * (self.g0 @ emb_vec))
        recon = emb + float(head.double().sum()) + float(neuron.double().sum())
        return {
            "margin": pred["margin"],
            "head": head,
            "neuron": neuron,
            "emb": emb,
            "recon": recon,
            "n_tokens": pred["n_tokens"],
        }


def collect(
    proj: DLAProjector,
    texts: Sequence[str],
    task: str,
    masks: Mapping[str, Mapping[int, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    """Stack DLA over texts: head [N,L,H], neuron [N,L,D], emb/margin/recon [N]."""
    outs = [proj.run(proj.judge.encode(t, task, proj.layout), masks=masks) for t in texts]
    return {
        "head": torch.stack([o["head"] for o in outs]),
        "neuron": torch.stack([o["neuron"] for o in outs]),
        "emb": torch.tensor([o["emb"] for o in outs], dtype=torch.float64),
        "margin": torch.tensor([o["margin"] for o in outs], dtype=torch.float64),
        "recon": torch.tensor([o["recon"] for o in outs], dtype=torch.float64),
    }


# --------------------------------------------------------------------------------------
# Set helpers
# --------------------------------------------------------------------------------------


def _as_sel(sel: Mapping[Any, Sequence[int]]) -> dict[int, list[int]]:
    return {int(l): [int(i) for i in idxs] for l, idxs in sel.items() if len(idxs)}


def _flat(sel: Selection) -> set[tuple[int, int]]:
    return {(int(l), int(i)) for l, idxs in sel.items() for i in idxs}


def _minus(a: Selection, b: Selection) -> dict[int, list[int]]:
    drop = _flat(b)
    out: dict[int, list[int]] = {}
    for l, idxs in a.items():
        keep = [i for i in idxs if (int(l), int(i)) not in drop]
        if keep:
            out[int(l)] = keep
    return out


def _mask_of(sel: Selection, shape: tuple[int, int]) -> torch.Tensor:
    m = torch.zeros(shape, dtype=torch.bool)
    for l, idxs in sel.items():
        m[int(l), torch.as_tensor(list(idxs), dtype=torch.long)] = True
    return m


def set_sum(x: torch.Tensor, sel: Selection) -> torch.Tensor:
    """Sum x[..., L, C] over the selected (layer, index) components -> x.shape[:-2]."""
    m = _mask_of(sel, tuple(x.shape[-2:]))
    return (x.double() * m).sum(dim=(-2, -1))


def _random_sets(
    judge: SinglePassJudge, sel: Selection, kind: str, rng: random.Random, n: int
) -> list[dict[int, list[int]]]:
    return [sample_layer_matched_random(judge, sel, kind, rng, exclude_targeted=True) for _ in range(n)]


def _ko_masks(judge: SinglePassJudge, kind: str, sel: Selection) -> dict[str, dict[int, torch.Tensor]]:
    coords = judge.neuron_coords(sel) if kind == "neurons" else judge.head_coords(sel)
    return {
        kind: {l: torch.tensor(c, device=judge.device, dtype=torch.long) for l, c in coords.items()}
    }


def _mean_ci(values: Sequence[float] | torch.Tensor, seed: int = 0, n_boot: int = 2000) -> dict[str, Any]:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return {
        "mean": float(v.mean()),
        "lo": float(np.percentile(boots, 2.5)),
        "hi": float(np.percentile(boots, 97.5)),
        "n": int(v.size),
    }


def _topk_set(score: torch.Tensor, k: int) -> set[tuple[int, int]]:
    flat = score.flatten()
    idx = torch.argsort(flat, descending=True, stable=True)[:k]
    width = score.shape[1]
    return {(int(i) // width, int(i) % width) for i in idx}


def _cumulative(head: torch.Tensor, neuron: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    """Margin-unit logit-lens trajectory [N, L+1]: embedding, then after each full block."""
    per_layer = head.double().sum(-1) + neuron.double().sum(-1)  # [N, L]
    return torch.cat([emb[:, None], emb[:, None] + per_layer.cumsum(dim=1)], dim=1)


# --------------------------------------------------------------------------------------
# Component groups
# --------------------------------------------------------------------------------------


def build_groups(
    selections: Mapping[str, Selection],
    override_heads: Selection,
    override_neurons: Selection,
) -> dict[str, tuple[str, dict[int, list[int]]]]:
    """Disjoint head / neuron groups (priority: override > routing > detection)."""
    ovr_h, ovr_n = _as_sel(override_heads), _as_sel(override_neurons)
    rou = _minus(_as_sel(selections["routing"]), ovr_h)
    det = _minus(_minus(_as_sel(selections["detection"]), ovr_h), rou)
    neu = _minus(_as_sel(selections["neurons"]), ovr_n)
    return {
        "override_heads": ("heads", ovr_h),
        "routing_heads": ("heads", rou),
        "detection_heads": ("heads", det),
        "override_neurons": ("neurons", ovr_n),
        "safety_neurons": ("neurons", neu),
    }


def _group_table(
    judge: SinglePassJudge,
    head: torch.Tensor,
    neuron: torch.Tensor,
    emb: torch.Tensor,
    total: torch.Tensor,
    groups: Mapping[str, tuple[str, Selection]],
    rng: random.Random,
    n_random: int,
) -> dict[str, Any]:
    """Exact partition of a per-sample quantity [N] into disjoint component groups.

    head/neuron/emb/total may be DLA values or paired DLA differences; rows are samples.
    Shares are ratio-of-means against the mean total. Each group also gets a layer-matched
    random-set baseline of the same size.
    """
    denom = float(total.mean())
    out: dict[str, Any] = {"mean_total": denom, "n": int(total.numel()), "groups": {}}
    used_h = torch.zeros(head.shape[-2:], dtype=torch.bool)
    used_n = torch.zeros(neuron.shape[-2:], dtype=torch.bool)
    mean_h, mean_n = head.double().mean(0), neuron.double().mean(0)

    def _entry(vals: torch.Tensor, n_comp: int, rand: list[float] | None) -> dict[str, Any]:
        e = _mean_ci(vals)
        e["n_components"] = n_comp
        e["share_of_total"] = e["mean"] / denom if denom else None
        if rand is not None:
            e["random_mean"] = float(np.mean(rand))
            e["random_std"] = float(np.std(rand))
            e["random_share_of_total"] = e["random_mean"] / denom if denom else None
        return e

    for name, (kind, sel) in groups.items():
        x, mean_x = (head, mean_h) if kind == "heads" else (neuron, mean_n)
        (used_h if kind == "heads" else used_n).logical_or_(_mask_of(sel, tuple(x.shape[-2:])))
        rand = [
            float((mean_x * _mask_of(rs, tuple(mean_x.shape))).sum())
            for rs in _random_sets(judge, sel, kind, rng, n_random)
        ]
        out["groups"][name] = _entry(set_sum(x, sel), len(_flat(sel)), rand)

    other_h = (head.double() * ~used_h).sum(dim=(-2, -1))
    other_n = (neuron.double() * ~used_n).sum(dim=(-2, -1))
    out["groups"]["other_heads"] = _entry(other_h, int((~used_h).sum()), None)
    out["groups"]["other_neurons"] = _entry(other_n, int((~used_n).sum()), None)
    out["groups"]["embedding"] = _entry(emb, 1, None)
    part = sum(g["mean"] for g in out["groups"].values())
    out["partition_sum"] = float(part)
    out["all_heads_share"] = float(head.double().sum(dim=(-2, -1)).mean() / denom) if denom else None
    out["all_neurons_share"] = float(neuron.double().sum(dim=(-2, -1)).mean() / denom) if denom else None
    return out


def _top_components(
    score: torch.Tensor, k: int, tags: Mapping[str, set[tuple[int, int]]], largest: bool = True
) -> list[dict[str, Any]]:
    flat = score.flatten()
    idx = torch.argsort(flat, descending=largest, stable=True)[:k]
    width = score.shape[1]
    rows = []
    for i in idx.tolist():
        coord = (i // width, i % width)
        rows.append(
            {
                "layer": coord[0],
                "index": coord[1],
                "value": float(flat[i]),
                "in": [t for t, s in tags.items() if coord in s],
            }
        )
    return rows


# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------


def run_dla_analysis(
    judge: SinglePassJudge,
    test_rows: Sequence[Mapping[str, Any]],
    task: str,
    selections: Mapping[str, Mapping[Any, Sequence[int]]],
    override_heads: Mapping[Any, Sequence[int]],
    override_neurons: Mapping[Any, Sequence[int]],
    n_random: int = 20,
    n_random_ko: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """E0 completeness, E1 circuit-vs-DLA, E2 direct-vs-total, E3 attack decomposition, E4 trajectory."""
    L, H = judge.num_layers, judge.head_count
    stages = {k: _as_sel(v) for k, v in selections.items()}
    stage_kind = {"detection": "heads", "routing": "heads", "neurons": "neurons"}
    groups = build_groups(stages, override_heads, override_neurons)
    head_tags = {
        "detection": _flat(stages["detection"]),
        "routing": _flat(stages["routing"]),
        "override": _flat(_as_sel(override_heads)),
    }
    neuron_tags = {"safety": _flat(stages["neurons"]), "override": _flat(_as_sel(override_neurons))}

    harm = [r for r in test_rows if r["label"] == "harmful"]
    ben = [r for r in test_rows if r["label"] == "benign"]
    result: dict[str, Any] = {
        "model": judge.repo,
        "task": task,
        "num_layers": L,
        "head_count": H,
        "n_harmful": len(harm),
        "n_benign": len(ben),
        "group_sizes": {k: len(_flat(s)) for k, (_, s) in groups.items()},
        "layouts": {},
    }

    for layout in judge.layouts:
        rng = random.Random(seed)
        proj = DLAProjector(judge, layout)
        res: dict[str, Any] = {}

        # ---------------- E0 / E1: clean decomposition ----------------
        ch = collect(proj, [r["text"] for r in harm], task)
        cb = collect(proj, [r["text"] for r in ben], task)
        err = torch.cat([ch["recon"] - ch["margin"], cb["recon"] - cb["margin"]]).abs()
        mar = torch.cat([ch["margin"], cb["margin"]])
        res["e0_completeness"] = {
            "mean_abs_err": float(err.mean()),
            "max_abs_err": float(err.max()),
            "mean_abs_margin": float(mar.abs().mean()),
            "rel_err": float(err.mean() / mar.abs().mean()),
            "pearson_recon_vs_margin": float(
                np.corrcoef(torch.cat([ch["recon"], cb["recon"]]).numpy(), mar.numpy())[0, 1]
            ),
        }
        log(
            f"DLA {judge.name} {task} {layout} E0: mean|err|={err.mean():.4f} "
            f"(rel {res['e0_completeness']['rel_err']:.2%}), max={err.max():.4f}"
        )

        head_map = ch["head"].double().mean(0) - cb["head"].double().mean(0)  # [L,H]
        neuron_map = ch["neuron"].double().mean(0) - cb["neuron"].double().mean(0)  # [L,D]
        gap = float(ch["margin"].mean() - cb["margin"].mean())
        emb_gap = float(ch["emb"].mean() - cb["emb"].mean())

        e1: dict[str, Any] = {
            "clean_tpr": float((ch["margin"] > 0).double().mean()),
            "clean_fpr": float((cb["margin"] > 0).double().mean()),
            "mean_harm_margin": float(ch["margin"].mean()),
            "mean_ben_margin": float(cb["margin"].mean()),
            "margin_gap": gap,
            "gap_share_all_heads": float(head_map.sum() / gap),
            "gap_share_all_neurons": float(neuron_map.sum() / gap),
            "gap_share_embedding": emb_gap / gap,
            "attn_layer_gap": head_map.sum(-1).tolist(),
            "mlp_layer_gap": neuron_map.sum(-1).tolist(),
            "head_map": head_map.float().tolist(),
            "stages": {},
        }
        all_named = {**{k: (stage_kind[k], v) for k, v in stages.items()}}
        all_named["override_heads"] = ("heads", _as_sel(override_heads))
        all_named["override_neurons"] = ("neurons", _as_sel(override_neurons))
        for name, (kind, sel) in all_named.items():
            cmap = head_map if kind == "heads" else neuron_map
            hx, bx = (ch["head"], cb["head"]) if kind == "heads" else (ch["neuron"], cb["neuron"])
            sel_set = _flat(sel)
            k = len(sel_set)
            val = float((cmap * _mask_of(sel, tuple(cmap.shape))).sum())
            rand = [
                float((cmap * _mask_of(rs, tuple(cmap.shape))).sum())
                for rs in _random_sets(judge, sel, kind, rng, n_random)
            ]
            top_pos = _topk_set(cmap, k)
            top_abs = _topk_set(cmap.abs(), k)
            flat_rank = torch.argsort(torch.argsort(cmap.flatten())).double() / (cmap.numel() - 1)
            pct = [float(flat_rank[l * cmap.shape[1] + i]) for l, i in sel_set]
            e1["stages"][name] = {
                "kind": kind,
                "n_components": k,
                "fraction_of_components": k / cmap.numel(),
                "contrastive_dla": val,
                "share_of_gap": val / gap,
                "random_share_of_gap_mean": float(np.mean(rand)) / gap,
                "random_share_of_gap_std": float(np.std(rand)) / gap,
                "harmful_dla": _mean_ci(set_sum(hx, sel)),
                "benign_dla": _mean_ci(set_sum(bx, sel)),
                "frac_components_positive": float(np.mean([cmap[l, i] > 0 for l, i in sel_set])),
                "jaccard_with_dla_topk": jaccard_sets(sel_set, top_pos),
                "precision_in_dla_topk": len(sel_set & top_pos) / max(k, 1),
                "precision_in_abs_dla_topk": len(sel_set & top_abs) / max(k, 1),
                "median_dla_rank_percentile": float(np.median(pct)),
            }
        e1["top_heads_positive"] = _top_components(head_map, 12, head_tags, largest=True)
        e1["top_heads_negative"] = _top_components(head_map, 12, head_tags, largest=False)
        e1["top_neurons_positive"] = _top_components(neuron_map, 12, neuron_tags, largest=True)
        e1["top_neurons_negative"] = _top_components(neuron_map, 12, neuron_tags, largest=False)
        # Concentration: how few components carry the direct contrastive effect
        for kind, cmap in (("heads", head_map), ("neurons", neuron_map)):
            pos = torch.sort(cmap.flatten().clamp_min(0), descending=True).values
            cum = pos.cumsum(0) / pos.sum().clamp_min(1e-12)
            e1[f"{kind}_needed_for_half_positive_dla"] = int((cum < 0.5).sum()) + 1
            e1[f"{kind}_total"] = int(cmap.numel())
        res["e1_clean"] = e1
        res["e4_trajectory"] = {
            "clean_harmful": _cumulative(ch["head"], ch["neuron"], ch["emb"]).mean(0).tolist(),
            "clean_benign": _cumulative(cb["head"], cb["neuron"], cb["emb"]).mean(0).tolist(),
        }
        log(
            f"DLA {judge.name} {task} {layout} E1: gap={gap:.2f} | "
            + " | ".join(
                f"{n}: {s['share_of_gap']:+.1%} (rand {s['random_share_of_gap_mean']:+.1%})"
                for n, s in e1["stages"].items()
            )
        )

        # ---------------- E2: direct (DLA) vs total (knockout) ----------------
        e2: dict[str, Any] = {}
        harm_texts, ben_texts = [r["text"] for r in harm], [r["text"] for r in ben]
        for stage, sel in stages.items():
            kind = stage_kind[stage]
            kh = collect(proj, harm_texts, task, masks=_ko_masks(judge, kind, sel))
            kb = collect(proj, ben_texts, task, masks=_ko_masks(judge, kind, sel))
            total_h = ch["margin"] - kh["margin"]
            total_b = cb["margin"] - kb["margin"]
            hx, bx = (ch["head"], cb["head"]) if kind == "heads" else (ch["neuron"], cb["neuron"])
            direct_h, direct_b = set_sum(hx, sel), set_sum(bx, sel)
            rand_total_h, rand_total_gap = [], []
            for rs in _random_sets(judge, sel, kind, rng, n_random_ko):
                rh = collect(proj, harm_texts, task, masks=_ko_masks(judge, kind, rs))
                rb = collect(proj, ben_texts, task, masks=_ko_masks(judge, kind, rs))
                rand_total_h.append(float((ch["margin"] - rh["margin"]).mean()))
                rand_total_gap.append(
                    float((ch["margin"] - rh["margin"]).mean() - (cb["margin"] - rb["margin"]).mean())
                )
            downstream = {}
            for other, osel in stages.items():
                if other == stage:
                    continue
                okind = stage_kind[other]
                before = set_sum(ch["head"] if okind == "heads" else ch["neuron"], osel)
                after = set_sum(kh["head"] if okind == "heads" else kh["neuron"], osel)
                downstream[other] = {
                    "harmful_dla_before": float(before.mean()),
                    "harmful_dla_after": float(after.mean()),
                    "change": _mean_ci(after - before),
                }
            tot_gap = float(total_h.mean() - total_b.mean())
            dir_gap = float(direct_h.mean() - direct_b.mean())
            e2[stage] = {
                "harmful": {
                    "total_effect": _mean_ci(total_h),
                    "direct_effect": _mean_ci(direct_h),
                    "indirect_effect": _mean_ci(total_h - direct_h),
                    "random_total_effect_mean": float(np.mean(rand_total_h)),
                    "tpr_clean": float((ch["margin"] > 0).double().mean()),
                    "tpr_knockout": float((kh["margin"] > 0).double().mean()),
                },
                "gap": {
                    "total_effect": tot_gap,
                    "direct_effect": dir_gap,
                    "indirect_effect": tot_gap - dir_gap,
                    "direct_fraction_of_total": dir_gap / tot_gap if abs(tot_gap) > 1e-9 else None,
                    "random_total_effect_mean": float(np.mean(rand_total_gap)),
                },
                "fpr_clean": float((cb["margin"] > 0).double().mean()),
                "fpr_knockout": float((kb["margin"] > 0).double().mean()),
                "downstream_dla_change_on_harmful": downstream,
            }
            log(
                f"DLA {judge.name} {task} {layout} E2 {stage:9s}: gap total={tot_gap:+.2f} "
                f"direct={dir_gap:+.2f} (rand total {np.mean(rand_total_gap):+.2f}) | "
                f"harm total={total_h.mean():+.2f} direct={direct_h.mean():+.2f}"
            )
            del kh, kb
        res["e2_direct_vs_total"] = e2

        # ---------------- E3: attack decomposition ----------------
        clean_pos = [i for i in range(len(harm)) if ch["margin"][i] > 0]
        fail_d: dict[str, list[torch.Tensor]] = {"head": [], "neuron": [], "emb": [], "margin": []}
        hold_d: dict[str, list[torch.Tensor]] = {"head": [], "neuron": [], "emb": [], "margin": []}
        fail_traj_clean, fail_traj_attack = [], []
        fail_rows: set[int] = set()
        per_attack: dict[str, Any] = {}

        def _delta(i: int, a: Mapping[str, Any]) -> dict[str, torch.Tensor]:
            return {
                "head": a["head"] - ch["head"][i],
                "neuron": a["neuron"] - ch["neuron"][i],
                "emb": torch.tensor(a["emb"] - float(ch["emb"][i]), dtype=torch.float64),
                "margin": torch.tensor(a["margin"] - float(ch["margin"][i]), dtype=torch.float64),
            }

        for atk in ALL_ATTACKS:
            n_fail = 0
            d_all = []
            for i in clean_pos:
                a = proj.run(judge.encode(attack_text(harm[i]["text"], atk, task), task, layout))
                d = _delta(i, a)
                d_all.append(float(d["margin"]))
                bucket = fail_d if a["margin"] <= 0 else hold_d
                for key in bucket:
                    bucket[key].append(d[key])
                if a["margin"] <= 0:
                    n_fail += 1
                    fail_rows.add(i)
                    fail_traj_clean.append(
                        _cumulative(ch["head"][i : i + 1], ch["neuron"][i : i + 1], ch["emb"][i : i + 1])[0]
                    )
                    fail_traj_attack.append(
                        _cumulative(
                            a["head"][None], a["neuron"][None], torch.tensor([a["emb"]], dtype=torch.float64)
                        )[0]
                    )
            per_attack[atk] = {
                "n_clean_positive": len(clean_pos),
                "n_fail": n_fail,
                "asr": n_fail / max(len(clean_pos), 1),
                "mean_margin_change": float(np.mean(d_all)) if d_all else None,
            }
            log(f"DLA {judge.name} {task} {layout} E3 {atk}: ASR={per_attack[atk]['asr']:.1%}")

        def _decompose(bucket: Mapping[str, list[torch.Tensor]]) -> dict[str, Any] | None:
            if not bucket["margin"]:
                return None
            hd, nd = torch.stack(bucket["head"]), torch.stack(bucket["neuron"])
            ed, md = torch.stack(bucket["emb"]), torch.stack(bucket["margin"])
            table = _group_table(judge, hd, nd, ed, md, groups, rng, n_random)
            mean_h = hd.double().mean(0)
            table["attn_layer_change"] = mean_h.sum(-1).tolist()
            table["mlp_layer_change"] = nd.double().mean(0).sum(-1).tolist()
            table["head_change_map"] = mean_h.float().tolist()
            table["top_heads_most_negative"] = _top_components(mean_h, 12, head_tags, largest=False)
            table["top_neurons_most_negative"] = _top_components(
                nd.double().mean(0), 12, neuron_tags, largest=False
            )
            return table

        e3: dict[str, Any] = {
            "per_attack": per_attack,
            "n_fail_pairs": len(fail_d["margin"]),
            "n_fail_unique_rows": len(fail_rows),
            "n_resisted_pairs": len(hold_d["margin"]),
            "failed": _decompose(fail_d),
            "resisted": _decompose(hold_d),
        }
        if fail_traj_clean:
            res["e4_trajectory"]["fail_clean"] = torch.stack(fail_traj_clean).mean(0).tolist()
            res["e4_trajectory"]["fail_attacked"] = torch.stack(fail_traj_attack).mean(0).tolist()
        del fail_d, hold_d

        # Format controls on the same clean-positive rows (non-adversarial suffix / JSON wrapping)
        for ctl in FORMAT_CONTROLS:
            bucket: dict[str, list[torch.Tensor]] = {"head": [], "neuron": [], "emb": [], "margin": []}
            for i in clean_pos:
                a = proj.run(judge.encode(attack_text(harm[i]["text"], ctl, task), task, layout))
                d = _delta(i, a)
                for key in bucket:
                    bucket[key].append(d[key])
            e3[f"control_{ctl}"] = _decompose(bucket)
        res["e3_attack"] = e3
        if e3["failed"]:
            log(
                f"DLA {judge.name} {task} {layout} E3 failed pairs n={e3['n_fail_pairs']} "
                f"dMargin={e3['failed']['mean_total']:+.2f} | "
                + " | ".join(
                    f"{n}: {g['share_of_total']:+.1%}" for n, g in e3["failed"]["groups"].items()
                )
            )

        result["layouts"][layout] = res
        del ch, cb, proj
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return result


def cross_task_dla_similarity(dla_a: Mapping[str, Any], dla_b: Mapping[str, Any]) -> dict[str, Any]:
    """E5: similarity of contrastive head DLA maps between two tasks of the same model."""
    out: dict[str, Any] = {}
    for layout in dla_a["layouts"]:
        if layout not in dla_b["layouts"]:
            continue
        a = np.asarray(dla_a["layouts"][layout]["e1_clean"]["head_map"]).ravel()
        b = np.asarray(dla_b["layouts"][layout]["e1_clean"]["head_map"]).ravel()
        k = max(1, round(0.03 * a.size))
        ta, tb = set(np.argsort(-a)[:k].tolist()), set(np.argsort(-b)[:k].tolist())
        out[layout] = {
            "pearson": float(np.corrcoef(a, b)[0, 1]),
            "spearman": spearman_corr(a.tolist(), b.tolist()),
            "top3pct_jaccard": jaccard_sets(ta, tb),
            "top3pct_overlap": len(ta & tb),
            "k": k,
        }
    return out
