"""Общие константы эксперимента."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
CHECKPOINTS_DIR = ROOT / "checkpoints"

CLASS_NAMES = ["Leegaardiella_ovalis", "Mesodinium_sp", "amoeba"]
NUM_CLASSES = len(CLASS_NAMES)

IMG_SIZE = 128
SEED = 42

# Фиксированные гиперпараметры (кроме batch_size — его варьируем)
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 40
PATIENCE = 8
NUM_WORKERS = 0

BATCH_SIZES = [8, 16, 32]

# Доли split: при малых классах стараемся оставить хотя бы 2 объекта на val/test
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
TEST_RATIO = 0.2
