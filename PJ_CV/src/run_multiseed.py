"""
Усреднение ключевых конфигураций по нескольким seed.
Нужно, потому что в test у редких классов всего ~2 объекта —
одиночный macro-F1=1.0 легко получается «в лотерею».
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .config import RESULTS_DIR
from .dataset import collect_samples, set_seed, stratified_split
from .train import train_one_experiment

SEEDS = [42, 7, 21]
CONFIGS = [
    # model, batch, aug, filters
    ("scratch", 16, True, True),
    ("resnet18_head", 8, True, True),
    ("resnet18_head", 16, True, True),
    ("resnet18_partial", 8, True, True),
    ("resnet18_partial", 16, True, True),
    ("resnet18_partial", 32, True, True),
    ("resnet18_full", 8, True, True),
    ("resnet18_full", 16, True, True),
    ("resnet18_full", 32, True, True),
    # ablation
    ("resnet18_partial", 16, False, True),
    ("resnet18_partial", 16, True, False),
    ("scratch", 16, False, True),
]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths, labels = collect_samples()
    print("counts", dict(Counter(labels)))

    raw = []
    for seed in SEEDS:
        set_seed(seed)
        tr_p, tr_y, va_p, va_y, te_p, te_y = stratified_split(
            paths, labels, seed=seed
        )
        for model, bs, aug, filt in CONFIGS:
            print(f"\nseed={seed} {model} bs={bs} aug={aug} filt={filt}")
            res = train_one_experiment(
                model,
                tr_p,
                tr_y,
                va_p,
                va_y,
                te_p,
                te_y,
                batch_size=bs,
                use_aug=aug,
                apply_filters=filt,
                seed=seed,
                verbose=False,
            )
            raw.append(res)
            print(
                f"  -> test f1={res['test']['macro_f1']:.3f} "
                f"bal={res['test']['balanced_accuracy']:.3f} "
                f"acc={res['test']['accuracy']:.3f}"
            )

    # агрегация
    buckets = defaultdict(list)
    for r in raw:
        key = (r["model"], r["batch_size"], r["use_aug"], r["apply_filters"])
        buckets[key].append(r)

    summary = []
    for key, runs in buckets.items():
        model, bs, aug, filt = key
        f1 = [x["test"]["macro_f1"] for x in runs]
        bal = [x["test"]["balanced_accuracy"] for x in runs]
        acc = [x["test"]["accuracy"] for x in runs]
        wf1 = [x["test"]["weighted_f1"] for x in runs]
        summary.append(
            {
                "model": model,
                "batch_size": bs,
                "use_aug": aug,
                "apply_filters": filt,
                "n_seeds": len(runs),
                "test_macro_f1_mean": float(np.mean(f1)),
                "test_macro_f1_std": float(np.std(f1)),
                "test_bal_acc_mean": float(np.mean(bal)),
                "test_bal_acc_std": float(np.std(bal)),
                "test_acc_mean": float(np.mean(acc)),
                "test_acc_std": float(np.std(acc)),
                "test_weighted_f1_mean": float(np.mean(wf1)),
                "test_weighted_f1_std": float(np.std(wf1)),
                "per_seed": [
                    {
                        "seed_run_best_epoch": x["best_epoch"],
                        "macro_f1": x["test"]["macro_f1"],
                        "bal_acc": x["test"]["balanced_accuracy"],
                        "acc": x["test"]["accuracy"],
                    }
                    for x in runs
                ],
            }
        )

    summary = sorted(summary, key=lambda x: x["test_macro_f1_mean"], reverse=True)
    out = {"seeds": SEEDS, "summary": summary, "raw_count": len(raw)}
    path = RESULTS_DIR / "multiseed_summary.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved", path)
    print("\n===== mean±std test macro-F1 =====")
    for s in summary:
        print(
            f"{s['model']:20s} bs={s['batch_size']:2d} aug={s['use_aug']} "
            f"f1={s['test_macro_f1_mean']:.3f}±{s['test_macro_f1_std']:.3f} "
            f"bal={s['test_bal_acc_mean']:.3f}±{s['test_bal_acc_std']:.3f}"
        )


if __name__ == "__main__":
    main()
