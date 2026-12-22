"""Ядра комнаты и матрица преобразования.

Каждое измерение комнаты раскладывается на 65 + 13 + 1 функций φ.
Функции с одинаковым шагом m и номером i^m всех измерений образуют класс.
Собственные векторы класса с наибольшими собственными значениями — столбцы
ядра W(u_m, v_m), размер ядра p_m × r. Строки матрицы преобразования:

    H(v, u) = W_i0(u0, v0) · W_i1(u1, v1) · W_i2(u2, v2),
    v = <v2 v1 v0>, u = <u2 u1 u0>.
"""

from dataclasses import dataclass

import numpy as np

from decomposition import BASES, decompose

EPS = 1e-10


@dataclass
class Layer:
    """Ядра одного шага. Первый индекс массивов — номер класса i^m."""

    kernels: np.ndarray      # (число классов, p_m, r)
    eigenvalues: np.ndarray  # (число классов, p_m), по убыванию
    nonzero: np.ndarray      # число измерений с ненулевой выборкой


def functions(vectors, bases=BASES):
    """Функции φ всех векторов: для каждого шага (классы, векторы, p_m).

    Нулевая выборка остаётся нулевой строкой.
    """
    steps = [decompose(f, bases)[0] for f in vectors]
    return [np.stack([np.where(s[m].is_zero[:, None], 0.0, s[m].phi) for s in steps], axis=1)
            for m in range(len(bases))]


def layer(phi, rank):
    """Ядра одного шага по функциям φ (классы, векторы, p_m)."""
    values, vectors = np.linalg.eigh(phi.transpose(0, 2, 1) @ phi)
    values, vectors = values[:, ::-1], vectors[:, :, ::-1]
    # знак собственного вектора произволен: сумма элементов неотрицательна
    vectors = vectors * np.where(vectors.sum(axis=1) < 0, -1.0, 1.0)[:, None, :]
    rank = min(rank, phi.shape[2])
    # направлениям с нулевым собственным значением соответствуют нулевые столбцы
    kernels = vectors[:, :, :rank] * (values[:, :rank] > EPS)[:, None, :]
    return Layer(kernels, np.where(values > EPS, values, 0.0), phi.any(axis=2).sum(axis=1))


def room_layers(phi_steps, rank):
    """Ядра всех шагов комнаты."""
    return [layer(phi, rank) for phi in phi_steps]


def matrix(layers):
    """Матрица преобразования комнаты: строки — v, столбцы — u."""
    h = np.ones((1, 1, 1))                       # (старшие разряды u, младшие u, v)
    for item in layers:
        w = item.kernels
        groups, p, r = w.shape
        h = h.reshape(groups, p, h.shape[1], h.shape[2]) if h.shape[0] > 1 else \
            np.ones((groups, p, 1, 1))
        # разряд u_m старше уже собранных, v_m — также
        h = np.einsum("gpuv,gpw->gpuwv", h, w)
        h = h.reshape(groups, p * h.shape[2], r * h.shape[4])
    return h[0].T


def projection(h, f):
    """Сумма квадратов выходных координат."""
    return float(((h @ f) ** 2).sum())
