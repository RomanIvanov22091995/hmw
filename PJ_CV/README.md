# Классификация планктона (WHOI-Plankton, 3 класса)

Итоговое задание по компьютерному зрению (vo_PJ).

## Структура

```
PJ_CV/
  data/                 # локально: три папки классов (не в git)
  src/                  # пайплайн обучения
  results/              # json с метриками
  figures/              # графики
  REPORT.md             # краткий отчёт
  requirements.txt
```

Корень репозитория: ноутбук `PJ_CV_IVANOV_roman22091995.ipynb`.

## Быстрый старт

```bash
pip install -r PJ_CV/requirements.txt
# положить данные в PJ_CV/data/{Leegaardiella_ovalis,Mesodinium_sp,amoeba}

cd PJ_CV
python -m src.run_experiments      # основной прогон (seed=42)
python -m src.run_multiseed        # усреднение по нескольким seed
```

## Что сравниваем

- ScratchResNet (обучение с нуля)
- ResNet18: head / partial / full fine-tuning
- batch size 8 / 16 / 32
- ablation: аугментации и фильтры предобработки
