"""Строит графики по cv_summary.json и single-split результатам."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from .config import CLASS_NAMES, FIGURES_DIR, RESULTS_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cv_path = RESULTS_DIR / "cv_summary.json"
    single_path = RESULTS_DIR / "all_experiments.json"

    if cv_path.exists():
        cv = json.loads(cv_path.read_text(encoding="utf-8"))
        df = pd.DataFrame(cv["summary"])
        main_df = df[(df["use_aug"] == True) & (df["apply_filters"] == True)].copy()

        # batch vs f1
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for model, g in main_df.groupby("model"):
            g = g.sort_values("batch_size")
            ax.errorbar(
                g["batch_size"],
                g["test_macro_f1_mean"],
                yerr=g["test_macro_f1_std"],
                marker="o",
                capsize=3,
                label=model,
            )
        ax.set_xlabel("batch size")
        ax.set_ylabel("test macro-F1 (CV mean ± std)")
        ax.set_title("Влияние batch size (5-fold CV)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "cv_batch_vs_f1.png", dpi=150)
        plt.close(fig)

        # best per model
        best = (
            main_df.sort_values("test_macro_f1_mean", ascending=False)
            .groupby("model", as_index=False)
            .first()
        )
        order = ["scratch", "resnet18_head", "resnet18_partial", "resnet18_full"]
        best = best.set_index("model").loc[[m for m in order if m in best["model"].values]]
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        x = np.arange(len(best))
        w = 0.35
        ax.bar(x - w / 2, best["test_macro_f1_mean"], w, yerr=best["test_macro_f1_std"], capsize=3, label="macro-F1")
        ax.bar(x + w / 2, best["test_bal_acc_mean"], w, yerr=best["test_bal_acc_std"], capsize=3, label="balanced acc")
        ax.set_xticks(x)
        ax.set_xticklabels(best.index, rotation=15, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_title("Лучший batch для каждой стратегии (CV)")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "cv_ft_strategies.png", dpi=150)
        plt.close(fig)

        # aug ablation
        abl = df[(df["batch_size"] == 16) & (df["apply_filters"] == True)]
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        models = sorted(abl["model"].unique())
        x = np.arange(len(models))
        w = 0.35
        on = abl[abl["use_aug"] == True].set_index("model").loc[models]
        off = abl[abl["use_aug"] == False].set_index("model").loc[models]
        ax.bar(x - w / 2, on["test_macro_f1_mean"], w, yerr=on["test_macro_f1_std"], capsize=3, label="aug=on")
        ax.bar(x + w / 2, off["test_macro_f1_mean"], w, yerr=off["test_macro_f1_std"], capsize=3, label="aug=off")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylabel("macro-F1")
        ax.set_title("Ablation: аугментации (batch=16)")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "cv_aug_ablation.png", dpi=150)
        plt.close(fig)

        print("CV figures saved")

    if single_path.exists():
        data = json.loads(single_path.read_text(encoding="utf-8"))
        cands = [e for e in data["experiments"] if e["use_aug"] and e["apply_filters"]]
        best = max(cands, key=lambda e: (e["test"]["macro_f1"], e["test"]["balanced_accuracy"]))
        cm = confusion_matrix(best["test_y_true"], best["test_y_pred"])
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
        plt.xticks(rotation=20, ha="right")
        ax.set_title(f"CM test: {best['model']} bs={best['batch_size']}")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "cm_best_single_split.png", dpi=150)
        plt.close(fig)
        print("single-split CM saved:", best["model"], best["batch_size"])


if __name__ == "__main__":
    main()
