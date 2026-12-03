# -*- coding: utf-8 -*-
"""!
@file fnn_core.py
@brief Математика быстрых нейронных сетей (БНС) А. Ю. Дорогова для
определения комнаты (зоны) внутри класса «здание + этаж».

@details Модуль работает только с массивами numpy. Классы:

- FactorBases — выбор оснований разрядов p = (4, 4, …, 4) под длину вектора;
- MultiplicativeDecomposition — мультипликативное разложение вектора
  f = θ0·θ1·…·θ(n-1) (формулы 6.1–6.2 книги) и обратная сборка;
- PyramidFnn — пирамидальная БНС с K выходами (гл. 8): ядра выхода k —
  сомножители разложения модели k, выход k равен скалярному произведению
  входа с моделью k;
- CosineKMeans — k-средних по косинусной мере (несколько эталонов на зону);
- RoomZoning — объединение соседних комнат класса в зоны по координатам.

Вектор длины N = p0·p1·…·p(n-1) рассматривается как массив с разрядами
u0 … u(n-1), u0 — младший разряд. Сомножитель θm имеет форму
(p(n-1), …, p(m)): последняя ось — разряд u_m, остальные — старшие разряды,
по которым выбирается ядро слоя m.
"""

from typing import List, Sequence, Tuple

import numpy as np


class FactorBases:
    """!
    @brief Основания разрядов для входа БНС.
    """

    @staticmethod
    def for_length(n: int, base: int = 4) -> Tuple[int, ...]:
        """!
        @brief Наименьшая длина base^k, не меньшая n, в виде оснований.
        @param n Число признаков (WAP), n >= 1.
        @param base Основание каждого разряда.
        @return Кортеж (base, …, base) длины k >= 1; вход дополняется нулями
        до base^k.
        """
        k = 1
        while base ** k < n:
            k += 1
        return (base,) * k


class MultiplicativeDecomposition:
    """!
    @brief Мультипликативное разложение вектора и обратная сборка.

    @details Шаг m: массив суммируется по разряду u_m (фрактальный фильтр),
    сомножитель θm = F / сумма, дальше раскладывается массив сумм. Последний
    сомножитель умножается на оставшуюся сумму, поэтому произведение
    сомножителей в точности равно исходному вектору. Блок из одних нулей
    даёт сомножитель (1, 0, …, 0) и нулевую сумму.
    """

    @staticmethod
    def decompose(f: np.ndarray, p: Sequence[int]) -> List[np.ndarray]:
        """!
        @brief Разложить вектор на сомножители.
        @param f Вектор длины prod(p).
        @param p Основания разрядов (p0 — младший).
        @return Список θ0 … θ(n-1); θm имеет форму (p(n-1), …, p(m)).
        """
        F = np.asarray(f, dtype=np.float64).reshape(tuple(p)[::-1])
        factors = []
        for _ in range(len(p)):
            s = F.sum(-1)
            zero = np.all(F == 0, axis=-1)
            den = np.where(np.abs(s) < 1e-12, 1.0, s)
            th = F / den[..., None]
            th[zero] = 0.0
            th[zero, 0] = 1.0
            factors.append(th)
            F = np.where(zero, 0.0, den)
        factors[-1] = factors[-1] * F
        return factors

    @staticmethod
    def compose(factors: Sequence[np.ndarray], p: Sequence[int]) -> np.ndarray:
        """!
        @brief Собрать вектор из сомножителей.
        @param factors θ0 … θ(n-1) в формате decompose().
        @param p Основания разрядов.
        @return Вектор длины prod(p).
        """
        v = factors[-1]
        for th in factors[-2::-1]:
            v = v[..., None] * th
        return v.reshape(int(np.prod(p)))

    @classmethod
    def median_factors(cls, rows: np.ndarray, p: Sequence[int],
                       eps: float) -> List[np.ndarray]:
        """!
        @brief Медиана сомножителей по нескольким измерениям.
        @details Каждое измерение раскладывается отдельно (нули заменяются
        на eps), затем берётся поэлементная медиана каждого θm.
        @param rows Матрица измерений (S x prod(p)).
        @param p Основания разрядов.
        @param eps Значение вместо нуля (невидимый WAP).
        @return Список медианных сомножителей θ0 … θ(n-1).
        """
        all_f = [cls.decompose(np.maximum(r, eps), p) for r in rows]
        return [np.median(np.stack([f[m] for f in all_f]), axis=0)
                for m in range(len(p))]

    @classmethod
    def unit_factors(cls, factors: List[np.ndarray],
                     p: Sequence[int]) -> Tuple[List[np.ndarray], np.ndarray]:
        """!
        @brief Масштабировать сомножители так, чтобы модель имела длину 1.
        @param factors Сомножители θ0 … θ(n-1).
        @param p Основания разрядов.
        @return (новые сомножители, собранный вектор единичной длины).
        """
        v = cls.compose(factors, p)
        n = np.linalg.norm(v)
        n = n if n > 0 else 1.0
        out = list(factors)
        out[-1] = out[-1] / n
        return out, v / n


class PyramidFnn:
    """!
    @brief Пирамидальная БНС с K выходами.

    @details Слой m сворачивает разряд u_m: для каждого выхода k вход
    поэлементно умножается на ядра θm модели k и суммируется по u_m. После
    n слоёв у каждого выхода остаётся одно число — скалярное произведение
    входа с моделью k. Число умножений на вход:
    K · (N + N/p0 + N/(p0·p1) + …).
    """

    def __init__(self, factor_sets: Sequence[Sequence[np.ndarray]], p: Sequence[int]):
        """!
        @brief Строит сеть из сомножителей моделей.
        @param factor_sets Для каждого выхода — список θ0 … θ(n-1).
        @param p Основания разрядов.
        """
        ## @brief Основания разрядов.
        self.p = tuple(int(x) for x in p)
        ## @brief Число выходов K.
        self.outputs = len(factor_sets)
        ## @brief Ядра по слоям: weights[m] формы (K, p(n-1), …, p(m)).
        self.weights = [np.stack([fs[m] for fs in factor_sets])
                        for m in range(len(self.p))]

    @classmethod
    def from_templates(cls, templates: np.ndarray, p: Sequence[int]) -> "PyramidFnn":
        """!
        @brief Сеть, выходы которой — скалярные произведения с эталонами.
        @param templates Матрица эталонов (K x prod(p)).
        @param p Основания разрядов.
        @return Новая сеть.
        """
        return cls([MultiplicativeDecomposition.decompose(t, p) for t in templates], p)

    @property
    def length(self) -> int:
        """!
        @brief Длина входа N.
        @return prod(p).
        """
        return int(np.prod(self.p))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """!
        @brief Прямой проход для пакета входов.
        @param x Матрица (S x N).
        @return Матрица выходов (S x K).
        """
        s = x.shape[0]
        y = x.reshape((s, 1) + self.p[::-1])
        for w in self.weights:
            y = (y * w[None]).sum(-1)
        return y.reshape(s, self.outputs)

    def models(self) -> np.ndarray:
        """!
        @brief Векторы, с которыми сеть считает скалярные произведения.
        @return Матрица (K x N).
        """
        return np.stack([MultiplicativeDecomposition.compose(
            [w[k] for w in self.weights], self.p) for k in range(self.outputs)])

    def multiplications(self) -> int:
        """!
        @brief Число умножений сети на один вход.
        @return Сумма размеров ядер всех слоёв.
        """
        return int(sum(w.size for w in self.weights))

    def direct_multiplications(self) -> int:
        """!
        @brief Число умножений при прямом умножении на матрицу моделей.
        @return K · N.
        """
        return self.outputs * self.length


class CosineKMeans:
    """!
    @brief k-средних по косинусной мере для векторов единичной длины.
    """

    @staticmethod
    def fit(x: np.ndarray, k: int, rng: np.random.Generator,
            iterations: int = 30) -> np.ndarray:
        """!
        @brief Центры кластеров.
        @param x Матрица (S x N), строки единичной длины.
        @param k Число кластеров (не больше S).
        @param rng Генератор случайных чисел.
        @param iterations Число итераций.
        @return Матрица центров (k x N), строки единичной длины.
        """
        k = min(k, len(x))
        c = x[rng.choice(len(x), k, replace=False)].copy()
        for _ in range(iterations):
            lab = np.argmax(x @ c.T, axis=1)
            for j in range(k):
                if np.any(lab == j):
                    v = x[lab == j].mean(0)
                    n = np.linalg.norm(v)
                    c[j] = v / n if n > 0 else v
        return c


class RoomZoning:
    """!
    @brief Зоны из соседних комнат одного класса.
    """

    @staticmethod
    def zones(centers: np.ndarray, rooms_per_zone: int, rng: np.random.Generator,
              iterations: int = 100) -> np.ndarray:
        """!
        @brief Номер зоны для каждой комнаты.
        @details k-средних по координатам центров комнат,
        k = round(число комнат / rooms_per_zone), не меньше 1. При
        rooms_per_zone = 1 каждая комната — своя зона.
        @param centers Координаты центров комнат (R x 2), м.
        @param rooms_per_zone Желаемое число комнат в зоне.
        @param rng Генератор случайных чисел.
        @param iterations Число итераций.
        @return Вектор номеров зон длины R (0 … k-1).
        """
        n = len(centers)
        if rooms_per_zone <= 1:
            return np.arange(n)
        k = max(1, int(round(n / rooms_per_zone)))
        m = centers[rng.choice(n, k, replace=False)].copy()
        lab = np.zeros(n, dtype=int)
        for _ in range(iterations):
            lab = np.argmin(((centers[:, None] - m[None]) ** 2).sum(-1), axis=1)
            for j in range(k):
                if np.any(lab == j):
                    m[j] = centers[lab == j].mean(0)
        _, lab = np.unique(lab, return_inverse=True)
        return lab
