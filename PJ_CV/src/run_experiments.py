"""
Прогон всех экспериментов для сравнительного анализа.

Запуск из корня PJ_CV:
  python -m src.run_experiments
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .config import BATCH_SIZES, RESULTS_DIR, SEED
from .dataset import collect_samples, set_seed, stratified_split
from .train import train_one_experiment


def main():
    set_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    paths, labels = collect_samples()
    print("Class counts:", dict(Counter(labels)))
    tr_p, tr_y, va_p, va_y, te_p, te_y = stratified_split(paths, labels)

    split_info = {
        "train": dict(Counter(tr_y)),
        "val": dict(Counter(va_y)),
        "test": dict(Counter(te_y)),
        "n_train": len(tr_y),
        "n_val": len(va_y),
        "n_test": len(te_y),
    }
    print("Split:", split_info)

    experiments = []

    # 1) Архитектуры x batch sizes (с аугментациями и фильтрами)
    model_names = [
        "scratch",
        "resnet18_head",
        "resnet18_partial",
        "resnet18_full",
    ]
    for model_name in model_names:
        for bs in BATCH_SIZES:
            print("\n" + "=" * 60)
            print(f"RUN {model_name} batch={bs} aug=True")
            res = train_one_experiment(
                model_name,
                tr_p,
                tr_y,
                va_p,
                va_y,
                te_p,
                te_y,
                batch_size=bs,
                use_aug=True,
                apply_filters=True,
                verbose=True,
            )
            experiments.append(res)
            _dump_partial(experiments, split_info)

    # 2) Ablation: без аугментаций (фиксируем batch=16)
    for model_name in model_names:
        print("\n" + "=" * 60)
        print(f"RUN {model_name} batch=16 aug=False")
        res = train_one_experiment(
            model_name,
            tr_p,
            tr_y,
            va_p,
            va_y,
            te_p,
            te_y,
            batch_size=16,
            use_aug=False,
            apply_filters=True,
            verbose=True,
        )
        experiments.append(res)
        _dump_partial(experiments, split_info)

    # 3) Ablation: без фильтров предобработки (batch=16, aug=True)
    for model_name in ["scratch", "resnet18_partial"]:
        print("\n" + "=" * 60)
        print(f"RUN {model_name} batch=16 filters=False")
        res = train_one_experiment(
            model_name,
            tr_p,
            tr_y,
            va_p,
            va_y,
            te_p,
            te_y,
            batch_size=16,
            use_aug=True,
            apply_filters=False,
            verbose=True,
        )
        experiments.append(res)
        _dump_partial(experiments, split_info)

    out = {
        "split": split_info,
        "experiments": experiments,
    }
    out_path = RESULTS_DIR / "all_experiments.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")
    _print_summary(experiments)


def _dump_partial(experiments, split_info):
    path = RESULTS_DIR / "all_experiments.json"
    path.write_text(
        json.dumps(
            {"split": split_info, "experiments": experiments},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _print_summary(experiments):
    print("\n===== SUMMARY (test macro_f1) =====")
    rows = sorted(
        experiments,
        key=lambda r: r["test"]["macro_f1"],
        reverse=True,
    )
    for r in rows:
        print(
            f"{r['model']:20s} bs={r['batch_size']:2d} aug={str(r['use_aug']):5s} "
            f"filt={str(r['apply_filters']):5s} "
            f"f1={r['test']['macro_f1']:.3f} "
            f"bal={r['test']['balanced_accuracy']:.3f} "
            f"acc={r['test']['accuracy']:.3f}"
        )


if __name__ == "__main__":
    main()
