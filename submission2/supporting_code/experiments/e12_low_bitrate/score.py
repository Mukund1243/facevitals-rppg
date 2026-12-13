"""E12 scoring: every candidate on val (all choices) and on test (reported once). See run.py for the protocol."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.common import classical, evaluate, io
from experiments.e10_cross_dataset.run import read_jsonl
from experiments.e12_low_bitrate.run import (BAR, CKPTS, FINAL, OUTPUTS, RESULTS, SEEDS, VARIANTS,
                                             low_bitrate_items)

POS_REF = "POS/gated|raw"  # == the gated POS of E9/E10 (bit-identical, checked in check_pos_reference)


def candidates() -> list[dict]:
    out = [{"name": "final", "seed": None, "ckpt": FINAL}]
    for v in VARIANTS:
        out += [{"name": v, "seed": s, "ckpt": CKPTS / f"{v}__s{s}.pt"} for s in SEEDS
                if (CKPTS / f"{v}__s{s}.pt").is_file()]
    out += [{"name": f"{m}/{c}", "seed": None, "method": (m, c)} for m in classical.METHODS for c in classical.COMBINES]
    return out


def clip_scores(cand: dict, items: list, arrays: dict) -> dict:
    """group -> set summary for one candidate on one split."""
    net = evaluate.load_tcn(cand["ckpt"]) if "ckpt" in cand else None
    per_group = {}
    for group, clip_id, _ in items:
        a = arrays[clip_id, group]
        if net:
            summary, rows = evaluate.evaluate_pulse(evaluate.predict(*net, a), a)
        else:
            p = classical.pulse(*cand["method"], a)
            summary, rows = evaluate.evaluate_pulse(p, a, fallback=p)
        per_group.setdefault(group, ([], []))
        per_group[group][0].append(summary)
        per_group[group][1].extend(rows)
    return {g: evaluate.summarize_set(s, r, methods=("tcn", "tcn_kf")) for g, (s, r) in per_group.items()}


def geo_mean(sets: dict, output: str) -> float:
    return float(np.exp(np.mean([np.log(max(s[f"{OUTPUTS[output]}_mae"], 1e-3)) for s in sets.values()])))


def entries(scored: list[dict]) -> dict[str, dict]:
    """entry "<name>|<output>" -> val score (seed mean), deployed seed, per-seed val/test sets."""
    out = {}
    for c in scored:
        for o in OUTPUTS:
            e = out.setdefault(f"{c['name']}|{o}", {"seeds": {}})
            e["seeds"][str(c["seed"])] = {"val_score": geo_mean(c["val"], o), "val": c["val"], "test": c["test"]}
    for key, e in out.items():
        scores = {s: v["val_score"] for s, v in e["seeds"].items()}
        e["val_score"] = float(np.mean(list(scores.values())))
        e["val_score_sd"] = float(np.std(list(scores.values())))
        e["deployed_seed"] = min(scores, key=scores.get)
    return out


def test_row(entry: dict, output: str, group: str) -> dict:
    vals = [s["test"][group] for s in entry["seeds"].values()]
    key = OUTPUTS[output]
    row = {m: float(np.mean([v[f"{key}_{m}"] for v in vals])) for m in ("mae", "rmse", "r")}
    row.update({f"{m}_sd": float(np.std([v[f"{key}_{m}"] for v in vals])) for m in ("mae", "r")})
    dep = entry["seeds"][entry["deployed_seed"]]["test"][group]
    row.update({"deployed_mae": dep[f"{key}_mae"], "deployed_r": dep[f"{key}_r"], "clips": vals[0]["clips"]})
    return row


def bar_check(row: dict, pos_mae: float) -> dict:
    checks = {"mae": row["mae"] <= BAR["mae_max"], "r": row["r"] >= BAR["r_min"], "beats_pos": row["mae"] < pos_mae}
    return {"mae": row["mae"], "r": row["r"], "pos_mae": pos_mae, "checks": checks, "passed": all(checks.values())}


def check_pos_reference(arrays: dict) -> None:
    for (clip_id, group), a in arrays.items():
        if np.abs(classical.pulse("POS", "gated", a) - a["gated_pos"]).max() > 1e-4:
            raise SystemExit(f"recomputed gated POS differs from the cached one on {group}/{clip_id}")


def plot_curves() -> None:
    runs = [r for v in VARIANTS for r in read_jsonl(RESULTS / f"runs_{v}.jsonl").values()]
    if not runs:
        return
    fig, axes = plt.subplots(2, len(VARIANTS), figsize=(9, 6), squeeze=False)
    for j, v in enumerate(VARIANTS):
        for r in [x for x in runs if x["variant"] == v]:
            ep = [h["epoch"] for h in r["history"]]
            axes[0, j].plot(ep, [h["train_loss"] for h in r["history"]], label=f"seed {r['seed']}")
            line = axes[1, j].plot(ep, [h["val_mae"] for h in r["history"]])[0]
            axes[1, j].axvline(r["best_epoch"], ls=":", lw=0.8, color=line.get_color())
        axes[0, j].set_title(v, fontsize=9)
        axes[0, j].set_ylabel("train loss")
        axes[1, j].set_ylabel("low-bitrate val MAE (BPM, geo-mean)")
        axes[1, j].set_xlabel("fine-tune epoch (dotted = chosen on val)")
        axes[0, j].legend(fontsize=7)
    fig.suptitle("E12: fine-tuning the final TCN for <= 500 kbps video (epoch 0 = final model)", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "loss_curves.png", dpi=170)
    plt.close(fig)


def run(table: dict) -> None:
    split_items = {s: low_bitrate_items(s, table) for s in ("val", "test")}
    arrays = {(c, g): evaluate.load_features(p) for items in split_items.values() for g, c, p in items}
    check_pos_reference(arrays)
    scored = []
    for cand in candidates():
        scored.append({**cand, **{s: clip_scores(cand, items, arrays) for s, items in split_items.items()}})
        print(f"scored {cand['name']} seed {cand['seed']}", flush=True)
    ent = entries(scored)
    write_outputs(ent, sorted({g for g, _, _ in split_items["test"]}))
    plot_curves()


def best(ent: dict, pick) -> str:
    return min((k for k in ent if pick(k)), key=lambda k: ent[k]["val_score"])


def write_outputs(ent: dict, test_groups: list[str]) -> None:
    is_model = lambda k: k.split("|")[0] in ("final",) + VARIANTS  # noqa: E731
    route = best(ent, lambda k: True)
    picks = {"route": route, "best_model": best(ent, is_model), "best_classical": best(ent, lambda k: not is_model(k)),
             "best_finetuned": best(ent, lambda k: k.split("|")[0] in VARIANTS) if any(
                 k.split("|")[0] in VARIANTS for k in ent) else None,
             "original": "final|raw", "pos": POS_REF}
    rows = []
    for key, e in ent.items():
        name, out = key.split("|")
        for g in test_groups:
            rows.append({"entry": key, "val_score": e["val_score"], "val_score_sd": e["val_score_sd"],
                         "deployed_seed": e["deployed_seed"], "group": g, **test_row(e, out, g)})
    io.write_csv(RESULTS / "candidates_test.csv", rows)
    pos_bar = test_row(ent[POS_REF], "raw", BAR["group"])["mae"]
    summary = {"picks": picks,
               "val_scores": {k: [e["val_score"], e["val_score_sd"]] for k, e in
                              sorted(ent.items(), key=lambda kv: kv[1]["val_score"])},
               "test": {p: {g: test_row(ent[k], k.split("|")[1], g) for g in test_groups}
                        for p, k in picks.items() if k},
               "bar": {p: bar_check(test_row(ent[k], k.split("|")[1], BAR["group"]), pos_bar)
                       for p, k in picks.items() if k},
               # the val pick's best-val seed; NOT deployed (worse than the final model on UBFC test, see the report)
               "val_pick_checkpoint": (f"{route.split('|')[0]}__s{ent[route]['deployed_seed']}.pt"
                                       if route.split("|")[0] in VARIANTS else None)}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({"picks": picks, "bar": summary["bar"]}, indent=1, default=float))
    for k, (score, sd) in list(summary["val_scores"].items())[:12]:
        print(f"val {k:24s} {score:6.2f} ± {sd:4.2f}")
