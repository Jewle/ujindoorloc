"""Мультипликативное разложение вектора.

Вектор длины N = p0·p1·…·p(n-1) раскладывается в произведение
образующих функций:

    f(U) = φ0(u0) · φ1(u1) · … · φ(n-1)(u(n-1)) · fn

U = <u(n-1) … u1 u0> — номер элемента, u0 — младшая разрядная переменная.
Функция φm выбирается индексом i_m = <u(n-1) … u(m+1)>.
"""

from dataclasses import dataclass

import numpy as np

# 520 = 8·5·13, p0 = 8 — младший разряд
BASES = (8, 5, 13)


@dataclass
class Step:
    """Один шаг разложения. Строка массивов — номер выборки i_m."""

    samples: np.ndarray   # выборки на входе фильтра, (число выборок, p_m)
    mean: np.ndarray      # средние выборок
    norm: np.ndarray      # нормы образующих функций до нормирования
    output: np.ndarray    # выход фильтра f_(m+1) = среднее · норма
    phi: np.ndarray       # образующие функции единичной нормы
    is_zero: np.ndarray   # True — выборка нулевая


def filter_sample(sample):
    """Обработка одной выборки: (среднее, норма, выход фильтра, φ)."""
    mean = sample.mean()
    if not sample.any():             # нулевая выборка
        phi = np.zeros(len(sample))
        phi[0] = 1.0
        return 0.0, 1.0, 0.0, phi
    if mean == 0:                    # нулевой знаменатель
        mean = 1.0
    phi = sample / mean
    norm = np.sqrt((phi ** 2).sum())
    return mean, norm, mean * norm, phi / norm


def decompose(f, bases=BASES):
    """Разложение вектора f: (список шагов, fn)."""
    values = np.asarray(f, dtype=float)
    if values.shape != (int(np.prod(bases)),):
        raise ValueError(f"Длина вектора должна быть {int(np.prod(bases))}")
    steps = []
    for p in bases:
        samples = values.reshape(-1, p)
        rows = [filter_sample(s) for s in samples]
        mean, norm, output = (np.array([r[k] for r in rows]) for k in range(3))
        steps.append(Step(samples, mean, norm, output,
                          np.array([r[3] for r in rows]), ~samples.any(axis=1)))
        values = output
    return steps, float(values[0])


def compose(steps, fn):
    """Сборка вектора из образующих функций."""
    values = np.array([fn])
    for step in reversed(steps):
        values = (values[:, None] * step.phi).ravel()
    return values


def digits(number, bases=BASES):
    """Разрядные переменные номера, от младшей к старшей."""
    out = []
    for p in bases:
        out.append(int(number % p))
        number //= p
    return out
