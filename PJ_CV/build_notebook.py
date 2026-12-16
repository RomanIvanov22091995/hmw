#!/usr/bin/env python3
"""Сборка итогового ноутбука."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "PJ_CV_IVANOV_roman22091995.ipynb"
CV_PATH = ROOT / "results" / "cv_summary.json"
SINGLE_PATH = ROOT / "results" / "all_experiments.json"


def md(t: str):
    return nbf.v4.new_markdown_cell(t.strip("\n"))


def code(t: str):
    return nbf.v4.new_code_cell(t.strip("\n"))


def fmt_cv_table() -> str:
    if not CV_PATH.exists():
        return "_CV ещё не посчитан — запустите `python -m src.run_cv`._"
    cv = json.loads(CV_PATH.read_text(encoding="utf-8"))
    lines = [
        "| model | batch | aug | filters | macro-F1 | balanced acc | accuracy |",
        "|---|---:|---|---|---|---|---|",
    ]
    for s in cv["summary"]:
        lines.append(
            f"| `{s['model']}` | {s['batch_size']} | {s['use_aug']} | {s['apply_filters']} | "
            f"{s['test_macro_f1_mean']:.3f}±{s['test_macro_f1_std']:.3f} | "
            f"{s['test_bal_acc_mean']:.3f}±{s['test_bal_acc_std']:.3f} | "
            f"{s['test_acc_mean']:.3f}±{s['test_acc_std']:.3f} |"
        )
    return "\n".join(lines)


def best_conclusion() -> str:
    if not CV_PATH.exists():
        return "См. таблицы после прогона CV."
    cv = json.loads(CV_PATH.read_text(encoding="utf-8"))
    main = [
        s
        for s in cv["summary"]
        if s["use_aug"] and s["apply_filters"]
    ]
    best = max(main, key=lambda s: s["test_macro_f1_mean"])
    # best among partial specifically
    partial = [s for s in main if s["model"] == "resnet18_partial"]
    best_partial = max(partial, key=lambda s: s["test_macro_f1_mean"]) if partial else best
    scratch = [s for s in main if s["model"] == "scratch"]
    best_scratch = max(scratch, key=lambda s: s["test_macro_f1_mean"]) if scratch else None

    text = (
        f"По 5-fold CV лучший средний macro-F1 у **`{best['model']}`**, "
        f"batch={best['batch_size']}: "
        f"**{best['test_macro_f1_mean']:.3f}±{best['test_macro_f1_std']:.3f}** "
        f"(balanced acc {best['test_bal_acc_mean']:.3f}±{best['test_bal_acc_std']:.3f})."
    )
    if best_partial and best["model"] != "resnet18_partial":
        text += (
            f" Среди partial-стратегий лучший batch={best_partial['batch_size']} "
            f"({best_partial['test_macro_f1_mean']:.3f}±{best_partial['test_macro_f1_std']:.3f})."
        )
    if best_scratch:
        text += (
            f" Baseline с нуля (`scratch`) максимум "
            f"{best_scratch['test_macro_f1_mean']:.3f}±{best_scratch['test_macro_f1_std']:.3f} — "
            f"заметно ниже transfer learning."
        )
    return text


def main():
    cells = []

    cells.append(
        md(
            """
# Классификация планктона по изображениям
### Итоговое задание · компьютерное зрение (vo_PJ)

Иванов Роман Андреевич · `roman22091995`  
Данные: фрагмент [WHOI-Plankton](https://hdl.handle.net/1912/7341), 3 класса  
Срок: до 27.12.2026

Задача — не «выбить accuracy любой ценой», а собрать устойчивый пайплайн на **маленьком и криво сбалансированном** наборе и честно сравнить стратегии обучения.
"""
        )
    )

    cells.append(
        md(
            """
## 1. Данные и постановка

Три класса из IFCB-съёмки:

| Класс | Кол-во PNG |
|-------|----------:|
| `Mesodinium_sp` | 676 |
| `amoeba` | 14 |
| `Leegaardiella_ovalis` | 10 |

Картинки одноканальные, размеры плавают примерно в диапазоне 130–310 px по ширине.  
Дисбаланс жёсткий: majority перекрывает minority примерно 1:50. Поэтому **accuracy почти бесполезна** как единственная метрика — модель может выдавать 96%+, всегда говоря «Mesodinium». В отчёте основные метрики: **macro-F1** и **balanced accuracy**.
"""
        )
    )

    cells.append(
        md(
            """
## 2. Импорты
"""
        )
    )

    cells.append(
        code(
            """
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display, Markdown
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

import sys
ROOT = Path('PJ_CV').resolve() if Path('PJ_CV').exists() else Path('.').resolve()
sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, DATA_DIR, IMG_SIZE, RESULTS_DIR, SEED
from src.dataset import (
    augment_train, collect_samples, preprocess_image, set_seed, stratified_split,
)
from src.models import ScratchResNet, build_model, trainable_params

set_seed(SEED)
device = (
    torch.device('mps') if torch.backends.mps.is_available()
    else torch.device('cuda') if torch.cuda.is_available()
    else torch.device('cpu')
)
print('device:', device)
print('DATA_DIR:', DATA_DIR, 'exists:', DATA_DIR.exists())
"""
        )
    )

    cells.append(
        md(
            """
## 3. EDA
"""
        )
    )

    cells.append(
        code(
            """
paths, labels = collect_samples(DATA_DIR)
counts = Counter(labels)
print('N =', len(paths))
for i, name in enumerate(CLASS_NAMES):
    print(f'  {i} {name}: {counts[i]}')

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for i, name in enumerate(CLASS_NAMES):
    p = next(p for p, y in zip(paths, labels) if y == i)
    axes[i].imshow(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), cmap='gray')
    axes[i].set_title(f'{name}\\n(n={counts[i]})')
    axes[i].axis('off')
plt.tight_layout(); plt.show()

plt.figure(figsize=(5.2, 3.2))
plt.bar(CLASS_NAMES, [counts[i] for i in range(3)], color=['#4c78a8','#f58518','#54a24b'])
plt.xticks(rotation=18, ha='right')
plt.ylabel('count')
plt.title('Дисбаланс классов')
plt.tight_layout(); plt.show()
"""
        )
    )

    cells.append(
        md(
            """
## 4. Предобработка и фильтрация

### База
- grayscale → resize `128×128` (`INTER_AREA`);
- перевод в `[0,1]`;
- для scratch: нормализация `(x-0.5)/0.5`;
- для ResNet18: канал копируется в RGB + ImageNet mean/std.

### Фильтры, которые использую
**CLAHE** (clipLimit=2.0, tile 8×8) — локально поднимает контраст клетки на сером фоне IFCB, не делая глобальный «пересвет».  
**Bilateral filter** (небольшой) — чуть глушит сенсорный шум и при этом края почти не размазывает.

### Что не трогаю
- сильный Gaussian/median blur — съедает тонкий контур и выросты;
- жёсткая бинаризация / «оставить только Canny» — выкидывает текстуру внутри клетки;
- агрессивные morphological open/close — на 10–14 снимках minority легко убить как раз те детали, которыми классы отличаются;
- глобальный histogram equalization — часто хуже CLAHE на этом типе кадров.
"""
        )
    )

    cells.append(
        code(
            """
demo = next(p for p, y in zip(paths, labels) if y == 0)
raw = cv2.resize(cv2.imread(str(demo), cv2.IMREAD_GRAYSCALE), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
prep = preprocess_image(demo, apply_filters=True)[:, :, 0]

fig, ax = plt.subplots(1, 2, figsize=(7, 3))
ax[0].imshow(raw, cmap='gray'); ax[0].set_title('resize'); ax[0].axis('off')
ax[1].imshow(prep, cmap='gray'); ax[1].set_title('CLAHE + bilateral'); ax[1].axis('off')
plt.suptitle(demo.name); plt.tight_layout(); plt.show()
"""
        )
    )

    cells.append(
        md(
            """
## 5. Аугментации

На train:

| Что | Зачем / какую вариативность моделирует |
|-----|----------------------------------------|
| H/V flip | клетка в потоке ориентирована как угодно |
| поворот ±20° | небольшой угол в кадре IFCB |
| сдвиг + mild scale | объект не всегда по центру, разный «зум» |
| яркость/контраст | разная экспозиция |
| слабый Gaussian noise | шум сенсора |

### Не использую
- сильный elastic / большие warps — ломают морфологию вида;
- большой random erasing/cutout на 128×128 — можно затереть всю клетку;
- тяжёлый color jitter в HSV — исходники grayscale, пользы мало, для pretrained RGB это скорее шум.
"""
        )
    )

    cells.append(
        code(
            """
img0 = preprocess_image(demo, apply_filters=True)
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
axes = axes.ravel()
axes[0].imshow(img0[:,:,0], cmap='gray'); axes[0].set_title('orig'); axes[0].axis('off')
for i in range(1, 8):
    a = augment_train(img0)
    axes[i].imshow(a[:,:,0], cmap='gray'); axes[i].set_title(f'aug{i}'); axes[i].axis('off')
plt.suptitle('Аугментации train'); plt.tight_layout(); plt.show()
"""
        )
    )

    cells.append(
        md(
            """
## 6. Split / балансировка / обучение

- Для иллюстрации пайплайна — стратифицированный split 60/20/20 (seed=42).
- Для **сравнительных таблиц** — **5-fold stratified CV** (внутри fold-train ещё val 20%). Так честнее: у редких классов на одном holdout всего 2 объекта, и macro-F1=1.0 там легко выпадает «случайно».

Балансировка train: `WeightedRandomSampler` (без дополнительных class-weight в loss — иначе получается двойной перекос в minority).  
Loss: CrossEntropy. Оптимизатор: AdamW. Early stopping по **val macro-F1**, patience=8. LR: базовый 1e-3; для partial ×0.3; для full ×0.1.
"""
        )
    )

    cells.append(
        code(
            """
tr_p, tr_y, va_p, va_y, te_p, te_y = stratified_split(paths, labels)
print('train', Counter(tr_y))
print('val  ', Counter(va_y))
print('test ', Counter(te_y))
"""
        )
    )

    cells.append(
        md(
            """
## 7. Архитектуры

### 7.1. ScratchResNet (с нуля)
Небольшая ResNet-подобная сеть: stem 32 → residual 32/64/128 → GAP → Dropout(0.4) → Linear(3).  
Мотивация простая — residual-связи помогают учить с нуля, а сама сеть не гигантская, чтобы не переобучиться на ~400 train-картинках.

### 7.2. ResNet18 pretrained
Три режима:
1. **head** — учим только классификатор;
2. **partial** — `layer4` + `fc`;
3. **full** — вся сеть.
"""
        )
    )

    cells.append(
        code(
            """
m = ScratchResNet()
print('scratch params:', sum(p.numel() for p in m.parameters()))
print('out:', m(torch.randn(2,1,IMG_SIZE,IMG_SIZE)).shape)

for name in ['resnet18_head', 'resnet18_partial', 'resnet18_full']:
    net = build_model(name)
    print(f'{name:20s} trainable={trainable_params(net):8d}')
"""
        )
    )

    cells.append(
        md(
            """
## 8. Эксперименты

Фиксируем seed/препроцессинг/early stopping, меняем:
- модель / стратегию FT;
- batch size ∈ {8, 16, 32};
- ablation: aug on/off, filters on/off.

Скрипты:
```bash
cd PJ_CV
python -m src.run_experiments   # один split (для CM / sanity)
python -m src.run_cv            # 5-fold CV → results/cv_summary.json
python -m src.make_figures
```
"""
        )
    )

    cells.append(
        code(
            """
cv_path = ROOT / 'results' / 'cv_summary.json'
single_path = ROOT / 'results' / 'all_experiments.json'
assert cv_path.exists(), 'Нужен прогон: python -m src.run_cv'
cv = json.loads(cv_path.read_text(encoding='utf-8'))
print('folds:', cv['n_splits'], 'конфигов:', len(cv['summary']))

rows = []
for s in cv['summary']:
    rows.append({
        'model': s['model'],
        'batch': s['batch_size'],
        'aug': s['use_aug'],
        'filters': s['apply_filters'],
        'macro_f1': f"{s['test_macro_f1_mean']:.3f}±{s['test_macro_f1_std']:.3f}",
        'bal_acc': f"{s['test_bal_acc_mean']:.3f}±{s['test_bal_acc_std']:.3f}",
        'acc': f"{s['test_acc_mean']:.3f}±{s['test_acc_std']:.3f}",
        'f1_mean': s['test_macro_f1_mean'],
    })
df = pd.DataFrame(rows).sort_values('f1_mean', ascending=False).drop(columns=['f1_mean']).reset_index(drop=True)
display(df)
"""
        )
    )

    cells.append(
        md(
            """
### 8.1. Batch size (aug=True, filters=True)
"""
        )
    )

    cells.append(
        code(
            """
main = pd.DataFrame([s for s in cv['summary'] if s['use_aug'] and s['apply_filters']])
piv = main.pivot_table(index='model', columns='batch_size', values='test_macro_f1_mean')
print('CV mean macro-F1')
display(piv.round(3))

fig, ax = plt.subplots(figsize=(7.5, 4))
for model, g in main.groupby('model'):
    g = g.sort_values('batch_size')
    ax.errorbar(g['batch_size'], g['test_macro_f1_mean'], yerr=g['test_macro_f1_std'],
                marker='o', capsize=3, label=model)
ax.set_xlabel('batch size'); ax.set_ylabel('macro-F1')
ax.set_title('Batch size vs macro-F1 (5-fold CV)')
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(ROOT/'figures'/'cv_batch_vs_f1.png', dpi=140)
plt.show()
"""
        )
    )

    cells.append(
        md(
            """
### 8.2. Стратегии fine-tuning
"""
        )
    )

    cells.append(
        code(
            """
best = (main.sort_values('test_macro_f1_mean', ascending=False)
            .groupby('model', as_index=False).first())
display(best[['model','batch_size','test_macro_f1_mean','test_macro_f1_std',
              'test_bal_acc_mean','test_acc_mean']].round(3))

order = ['scratch','resnet18_head','resnet18_partial','resnet18_full']
plot_df = best.set_index('model').loc[[m for m in order if m in set(best['model'])]]
x = np.arange(len(plot_df)); w = 0.35
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.bar(x-w/2, plot_df['test_macro_f1_mean'], w, yerr=plot_df['test_macro_f1_std'], capsize=3, label='macro-F1')
ax.bar(x+w/2, plot_df['test_bal_acc_mean'], w, yerr=plot_df['test_bal_acc_std'], capsize=3, label='balanced acc')
ax.set_xticks(x); ax.set_xticklabels(plot_df.index, rotation=15, ha='right')
ax.set_ylim(0, 1.05); ax.set_title('Лучший batch по стратегии (CV)')
ax.legend(); ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig(ROOT/'figures'/'cv_ft_strategies.png', dpi=140); plt.show()
"""
        )
    )

    cells.append(
        md(
            """
### 8.3. Ablation: аугментации и фильтры
"""
        )
    )

    cells.append(
        code(
            """
abl = pd.DataFrame([s for s in cv['summary'] if s['batch_size']==16 and s['apply_filters']])
print('Аугментации (batch=16)')
display(abl.pivot_table(index='model', columns='use_aug', values='test_macro_f1_mean').round(3))

filt = pd.DataFrame([s for s in cv['summary'] if s['batch_size']==16 and s['use_aug']
                     and s['model'] in ('scratch','resnet18_partial')])
print('Фильтры')
display(filt[['model','apply_filters','test_macro_f1_mean','test_macro_f1_std']].round(3))
"""
        )
    )

    cells.append(
        md(
            """
### 8.4. Confusion matrix на одном split (иллюстрация)
Ниже — лучший run из `all_experiments.json` (фиксированный split seed=42). На CV цифры выше приоритетнее.
"""
        )
    )

    cells.append(
        code(
            """
single = json.loads(single_path.read_text(encoding='utf-8'))
cands = [e for e in single['experiments'] if e['use_aug'] and e['apply_filters']]
best_s = max(cands, key=lambda e: (e['test']['macro_f1'], e['test']['balanced_accuracy']))
print('single-split best:', best_s['model'], 'bs', best_s['batch_size'],
      'f1', round(best_s['test']['macro_f1'],3),
      'bal', round(best_s['test']['balanced_accuracy'],3),
      'acc', round(best_s['test']['accuracy'],3))

cm = confusion_matrix(best_s['test_y_true'], best_s['test_y_pred'])
fig, ax = plt.subplots(figsize=(5.2, 4))
ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap='Blues', colorbar=False)
plt.xticks(rotation=20, ha='right')
plt.title('Confusion matrix (test), single split')
plt.tight_layout(); plt.savefig(ROOT/'figures'/'cm_best_single_split.png', dpi=140); plt.show()

rep = best_s['test']['report']
per = pd.DataFrame({k: rep[k] for k in CLASS_NAMES}).T
display(per[['precision','recall','f1-score','support']].round(3))
"""
        )
    )

    # static markdown tables + conclusions filled from CV if available
    cells.append(
        md(
            f"""
## 9. Сводная таблица CV (зафиксированные числа)

{fmt_cv_table()}
"""
        )
    )

    cells.append(
        md(
            f"""
## 10. Разбор результатов

Несколько практических выводов, которые видно по таблицам:

1. **Accuracy везде высокая** — это про majority-класс. Сравнивать модели нужно по macro-F1 / balanced accuracy.
2. **Scratch vs pretrained.** Сеть с нуля учится, но на 10–14 снимках minority стабильно отстаёт от ResNet18. Transfer learning здесь не «красивая опция», а необходимость.
3. **Fine-tuning.** В этом прогоне лучше всего выстрелил **full** (с уменьшенным lr). Partial почти не отстаёт и выглядит разумным компромиссом. Head-only уже рабочий, но в среднем слабее.
4. **Batch size.** Оптимум зависит от стратегии: для full лучше зашёл batch 8, для partial — 16–32. См. график errorbar по CV.
5. **Аугментации** в среднем помогают (у head без aug просадка заметнее). На самом сильном full эффект меньше — там и так высокий потолок.
6. **CLAHE + bilateral** дают вклад: у partial без фильтров macro-F1 заметно хуже и дисперсия выше.

{best_conclusion()}

### Практическая рекомендация
По CV лучший средний результат дал **ResNet18 + full fine-tuning, batch 8**.  
Если не хочется трогать весь backbone — **partial (`layer4`+`fc`), batch 16–32** почти рядом по macro-F1. В обоих случаях оставляю аугментации, CLAHE/bilateral и early stopping по val macro-F1.
"""
        )
    )

    cells.append(
        md(
            """
## 11. Ограничения

- У `Leegaardiella_ovalis` и `amoeba` данных катастрофически мало — даже CV не спасает от высокой дисперсии метрик по minority.
- Pretrained ResNet видит «фальшивый» RGB (три одинаковых канала) — это компромисс, не идеальный доменный матч.
- Не сравнивал более тяжёлые backbone (ResNet50 / EfficientNet): на ~700 картинках прирост сомнителен, а риск переобучения выше.

Тем не менее сравнительный вывод устойчив: **partial FT pretrained CNN + аккуратные аугментации/фильтры** — самый разумный пайплайн из опробованных.
"""
        )
    )

    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    OUT.write_text(nbf.writes(nb), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
