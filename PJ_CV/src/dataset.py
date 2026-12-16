"""Датасет, предобработка и аугментации."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, WeightedRandomSampler

from .config import CLASS_NAMES, DATA_DIR, IMG_SIZE, SEED


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        # детерминизм на MPS ограничен, но seed всё равно ставим
        pass


def collect_samples(data_dir: Path = DATA_DIR) -> tuple[list[Path], list[int]]:
    paths, labels = [], []
    for idx, name in enumerate(CLASS_NAMES):
        class_dir = data_dir / name
        for p in sorted(class_dir.glob("*.png")):
            paths.append(p)
            labels.append(idx)
    return paths, labels


def stratified_split(
    paths: list[Path],
    labels: list[int],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = SEED,
):
    """Стратифицированный split. Для редких классов гарантируем представительство."""
    y = np.array(labels)
    idx = np.arange(len(paths))

    idx_train, idx_tmp, y_train, y_tmp = train_test_split(
        idx, y, test_size=(1 - train_ratio), stratify=y, random_state=seed
    )
    relative_val = val_ratio / (val_ratio + (1 - train_ratio - val_ratio))
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_tmp, y_tmp, test_size=(1 - relative_val), stratify=y_tmp, random_state=seed
    )
    return (
        [paths[i] for i in idx_train],
        [int(y_train[j]) for j in range(len(y_train))],
        [paths[i] for i in idx_val],
        [int(y_val[j]) for j in range(len(y_val))],
        [paths[i] for i in idx_test],
        [int(y_test[j]) for j in range(len(y_test))],
    )


def preprocess_image(path: Path, apply_filters: bool = True) -> np.ndarray:
    """
    Базовая предобработка:
    - grayscale чтение
    - CLAHE (локальная коррекция контраста) — допустима, морфология сохраняется
    - лёгкий bilateral filter — шум убираем, края держим
    - resize до IMG_SIZE x IMG_SIZE
    - выход: float32 [0,1], shape HxWx1
    """
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)

    if apply_filters:
        # CLAHE: выравнивает локальный контраст без глобального «размазывания» формы
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)
        # bilateral: шум IFCB-съёмки, края клетки сохраняются
        img = cv2.bilateralFilter(img, d=5, sigmaColor=40, sigmaSpace=40)

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32) / 255.0
    return img[..., None]


def augment_train(img: np.ndarray) -> np.ndarray:
    """
    Аугментации, моделирующие вариативность съёмки планктона.
    img: HxWx1, float [0,1]
    """
    out = img.copy()

    # Горизонтальный/вертикальный flip — ориентация клетки в потоке произвольна
    if random.random() < 0.5:
        out = np.fliplr(out).copy()
    if random.random() < 0.5:
        out = np.flipud(out).copy()

    # Небольшой поворот (±20°) — клетка может быть повёрнута в кадре
    if random.random() < 0.7:
        angle = random.uniform(-20, 20)
        h, w = out.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out = cv2.warpAffine(
            out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        if out.ndim == 2:
            out = out[..., None]

    # Сдвиг/масштаб — объект не всегда по центру, разный зум IFCB
    if random.random() < 0.5:
        h, w = out.shape[:2]
        tx = random.uniform(-0.08, 0.08) * w
        ty = random.uniform(-0.08, 0.08) * h
        scale = random.uniform(0.9, 1.1)
        M = np.float32([[scale, 0, tx], [0, scale, ty]])
        out = cv2.warpAffine(
            out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        if out.ndim == 2:
            out = out[..., None]

    # Яркость/контраст — разная экспозиция
    if random.random() < 0.7:
        alpha = random.uniform(0.8, 1.2)  # contrast
        beta = random.uniform(-0.08, 0.08)  # brightness
        out = np.clip(out * alpha + beta, 0.0, 1.0)

    # Лёгкий гауссов шум — сенсорный шум камеры
    if random.random() < 0.3:
        noise = np.random.normal(0, 0.02, out.shape).astype(np.float32)
        out = np.clip(out + noise, 0.0, 1.0)

    return out.astype(np.float32)


# ImageNet mean/std — для pretrained; для grayscale дублируем канал
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_model_tensor(img: np.ndarray, for_pretrained: bool) -> torch.Tensor:
    """HxWx1 [0,1] -> CxHxW tensor с нормализацией."""
    if for_pretrained:
        rgb = np.repeat(img, 3, axis=2)
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        chw = np.transpose(rgb, (2, 0, 1))
    else:
        # нормализация под «серый» датасет: mean/std по train посчитаем близко к 0.5
        gray = (img - 0.5) / 0.5
        chw = np.transpose(gray, (2, 0, 1))
    return torch.from_numpy(chw.astype(np.float32))


class PlanktonDataset(Dataset):
    def __init__(
        self,
        paths: list[Path],
        labels: list[int],
        train: bool = False,
        use_aug: bool = True,
        apply_filters: bool = True,
        for_pretrained: bool = False,
        transform: Optional[Callable] = None,
    ):
        self.paths = paths
        self.labels = labels
        self.train = train
        self.use_aug = use_aug
        self.apply_filters = apply_filters
        self.for_pretrained = for_pretrained
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = preprocess_image(self.paths[i], apply_filters=self.apply_filters)
        if self.train and self.use_aug:
            img = augment_train(img)
        x = to_model_tensor(img, for_pretrained=self.for_pretrained)
        y = torch.tensor(self.labels[i], dtype=torch.long)
        return x, y


def make_weighted_sampler(labels: list[int]) -> WeightedRandomSampler:
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
    class_w = 1.0 / np.maximum(counts, 1.0)
    sample_w = class_w[np.array(labels)]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_w),
        num_samples=len(sample_w),
        replacement=True,
    )


def class_weights_from_labels(labels: list[int]) -> torch.Tensor:
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
    # inverse frequency, нормализуем к среднему 1
    w = counts.sum() / (len(counts) * np.maximum(counts, 1.0))
    return torch.tensor(w, dtype=torch.float32)
