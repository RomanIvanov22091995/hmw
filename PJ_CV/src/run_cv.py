"""
Стратифицированный 5-fold CV — основная таблица сравнения.
На одном split у minority в test всего ~2 объекта, macro-F1=1.0 получается слишком часто.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .config import RESULTS_DIR, SEED
from .dataset import collect_samples, set_seed
from .train import train_one_experiment

N_SPLITS = 5

# (model, batch, aug, filters)
CONFIGS = [
    ("scratch", 8, True, True),
    ("scratch", 16, True, True),
    ("scratch", 32, True, True),
    ("resnet18_head", 8, True, True),
    ("resnet18_head", 16, True, True),
    ("resnet18_head", 32, True, True),
    ("resnet18_partial", 8, True, True),
    ("resnet18_partial", 16, True, True),
    ("resnet18_partial", 32, True, True),
    ("resnet18_full", 8, True, True),
    ("resnet18_full", 16, True, True),
    ("resnet18_full", 32, True, True),
    # ablation @ bs=16
    ("scratch", 16, False, True),
    ("resnet18_head", 16, False, True),
    ("resnet18_partial", 16, False, True),
    ("resnet18_full", 16, False, True),
    ("scratch", 16, True, False),
    ("resnet18_partial", 16, True, False),
]


def main():
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    paths, labels = collect_samples()
    y = np.array(labels)
    idx = np.arange(len(paths))
    print("counts", dict(Counter(labels)))

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    raw = []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(idx, y), start=1):
        # внутри train ещё отрежем val (стратифицированно ~20%)
        y_tr = y[tr_idx]
        # 80/20 внутри fold-train
        from sklearn.model_selection import train_test_split

        tr2, va2 = train_test_split(
            tr_idx, test_size=0.2, stratify=y_tr, random_state=SEED + fold
        )
        tr_p = [paths[i] for i in tr2]
        tr_y = [int(labels[i]) for i in tr2]
        va_p = [paths[i] for i in va2]
        va_y = [int(labels[i]) for i in va2]
        te_p = [paths[i] for i in te_idx]
        te_y = [int(labels[i]) for i in te_idx]

        print(f"\n===== FOLD {fold}/{N_SPLITS} =====")
        print("train", Counter(tr_y), "val", Counter(va_y), "test", Counter(te_y))

        for model, bs, aug, filt in CONFIGS:
            print(f"fold={fold} {model} bs={bs} aug={aug} filt={filt}")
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
                seed=SEED + fold,
                verbose=False,
            )
            res["fold"] = fold
            raw.append(res)
            print(
                f"  f1={res['test']['macro_f1']:.3f} "
                f"bal={res['test']['balanced_accuracy']:.3f} "
                f"acc={res['test']['accuracy']:.3f}"
            )
            _checkpoint(raw)

    buckets = defaultdict(list)
    for r in raw:
        key = (r["model"], r["batch_size"], r["use_aug"], r["apply_filters"])
        buckets[key].append(r)

    summary = []
    for key, runs in buckets.items():
        model, bs, aug, filt = key
        f1 = np.array([x["test"]["macro_f1"] for x in runs])
        bal = np.array([x["test"]["balanced_accuracy"] for x in runs])
        acc = np.array([x["test"]["accuracy"] for x in runs])
        wf1 = np.array([x["test"]["weighted_f1"] for x in runs])
        summary.append(
            {
                "model": model,
                "batch_size": bs,
                "use_aug": aug,
                "apply_filters": filt,
                "n_folds": len(runs),
                "test_macro_f1_mean": float(f1.mean()),
                "test_macro_f1_std": float(f1.std()),
                "test_bal_acc_mean": float(bal.mean()),
                "test_bal_acc_std": float(bal.std()),
                "test_acc_mean": float(acc.mean()),
                "test_acc_std": float(acc.std()),
                "test_weighted_f1_mean": float(wf1.mean()),
                "test_weighted_f1_std": float(wf1.std()),
                "folds": [
                    {
                        "fold": x["fold"],
                        "macro_f1": x["test"]["macro_f1"],
                        "bal_acc": x["test"]["balanced_accuracy"],
                        "acc": x["test"]["accuracy"],
                        "best_epoch": x["best_epoch"],
                    }
                    for x in runs
                ],
            }
        )

    summary = sorted(summary, key=lambda s: s["test_macro_f1_mean"], reverse=True)
    out = {
        "n_splits": N_SPLITS,
        "seed": SEED,
        "summary": summary,
        "raw": [
            {
                "fold": r["fold"],
                "model": r["model"],
                "batch_size": r["batch_size"],
                "use_aug": r["use_aug"],
                "apply_filters": r["apply_filters"],
                "best_epoch": r["best_epoch"],
                "test": {
                    k: r["test"][k]
                    for k in (
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                        "weighted_f1",
                    )
                },
            }
            for r in raw
        ],
    }
    path = RESULTS_DIR / "cv_summary.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved", path)
    print("\n===== CV mean±std macro-F1 =====")
    for s in summary:
        print(
            f"{s['model']:20s} bs={s['batch_size']:2d} aug={s['use_aug']} "
            f"filt={s['apply_filters']} "
            f"f1={s['test_macro_f1_mean']:.3f}±{s['test_macro_f1_std']:.3f} "
            f"bal={s['test_bal_acc_mean']:.3f}±{s['test_bal_acc_std']:.3f} "
            f"acc={s['test_acc_mean']:.3f}±{s['test_acc_std']:.3f}"
        )


def _checkpoint(raw):
    # промежуточное сохранение сырых fold-результатов
    path = RESULTS_DIR / "cv_raw_partial.json"
    slim = [
        {
            "fold": r["fold"],
            "model": r["model"],
            "batch_size": r["batch_size"],
            "use_aug": r["use_aug"],
            "apply_filters": r["apply_filters"],
            "test_macro_f1": r["test"]["macro_f1"],
            "test_bal_acc": r["test"]["balanced_accuracy"],
            "test_acc": r["test"]["accuracy"],
        }
        for r in raw
    ]
    path.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
