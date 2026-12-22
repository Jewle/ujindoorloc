# -*- coding: utf-8 -*-
"""!
@file fnn_core.py
@brief Математика быстрых нейронных сетей (БНС) А. Ю. Дорогова для
определения комнаты внутри класса (здание + этаж).

@details Модуль работает только с массивами numpy. Классы:

- FactorBases — основания разрядов p = (4, 4, …, 4) под длину вектора;
- MultiplicativeDecomposition — мультипликативное разложение вектора
  f = α·θ0·θ1·…·θ(n-1) с ядрами единичной длины и обратная сборка;
- GradedIndex — мультииндексы строк k = (k0, …, k(n-1)), степень
  |k| = Σ km и порядок строк по возрастанию степени;
- OrthogonalKernels — ортогональные ядра комнаты (SVD одноимённых ядер
  измерений), строки матрицы H и послойная проекция (БНС).

Вектор длины N = p0·p1·…·p(n-1) рассматривается как массив с разрядами
u0 … u(n-1), u0 — младший разряд (reshape(p[::-1]) numpy). Ядро слоя m
имеет форму (p(n-1), …, p(m)): последняя ось — разряд u_m, остальные —
старшие разряды (префикс), по которым выбирается ядро.
"""

from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

## @brief Отбор строк H: сумма цифр метки |k| <= d.
SELECT_DEGREE = "d"
## @brief Отбор строк H: каждая цифра метки k_m < t (первые t столбцов каждой U).
SELECT_DIRECTIONS = "t"


class FactorBases:
    """!
    @brief Основания разрядов для входа БНС.
    """
    ## @brief Основания полного отпечатка: 520 = 8·5·13, p0 = 8 — младший разряд.
    FULL_520: Tuple[int, ...] = (8, 5, 13)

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

    @details Шаг m: для каждой группы из p_m чисел (фиксированы старшие
    разряды) считается евклидова длина S_m; ядро θm = группа / S_m; дальше
    раскладывается вектор длин. После последнего шага остаётся число α.
    Группа из одних нулей даёт ядро (1, 0, …, 0) и длину 0.
    """

    @staticmethod
    def decompose(f: np.ndarray, p: Sequence[int]) -> Tuple[List[np.ndarray], float]:
        """!
        @brief Разложить вектор на ядра.
        @param f Вектор длины prod(p).
        @param p Основания разрядов (p0 — младший).
        @return (θ0 … θ(n-1), α); θm имеет форму (p(n-1), …, p(m)).
        """
        F = np.asarray(f, dtype=np.float64).reshape(tuple(p)[::-1])
        thetas = []
        for _ in range(len(p)):
            s = np.sqrt((F * F).sum(-1))
            zero = np.abs(s) < 1e-300
            th = F / np.where(zero, 1.0, s)[..., None]
            th[zero] = 0.0
            th[zero, 0] = 1.0
            thetas.append(th)
            F = np.where(zero, 0.0, s)
        return thetas, float(F)

    @staticmethod
    def compose(thetas: Sequence[np.ndarray], alpha: float,
                p: Sequence[int]) -> np.ndarray:
        """!
        @brief Собрать вектор: f(t) = α · Π_m θm(u_m | старшие разряды).
        @param thetas θ0 … θ(n-1) в формате decompose().
        @param alpha Число α.
        @param p Основания разрядов.
        @return Вектор длины prod(p).
        """
        v = np.array(alpha, dtype=np.float64)
        for th in thetas[::-1]:
            v = v[..., None] * th
        return v.reshape(int(np.prod(p)))


class GradedIndex:
    """!
    @brief Мультииндексы строк матрицы H и их порядок по степени.

    @details Строка с номером i имеет разряды k0 … k(n-1) (k0 — младший),
    запись строки — k(n-1)…k0, например «0100». Степень строки
    |k| = k0 + … + k(n-1). Строки упорядочены по возрастанию степени,
    внутри одной степени — 1000, 0100, 0010, 0001, 2000, 1100, …
    """

    @staticmethod
    def digits(i: np.ndarray, p: Sequence[int]) -> np.ndarray:
        """!
        @brief Разряды номеров.
        @param i Номер или массив номеров.
        @param p Основания разрядов.
        @return Массив (len(i) x n): столбец m — разряд m.
        """
        i = np.atleast_1d(np.asarray(i, dtype=np.int64))
        out = np.empty((len(i), len(p)), dtype=np.int64)
        for m, b in enumerate(p):
            out[:, m] = i % b
            i = i // b
        return out

    @classmethod
    def grades(cls, p: Sequence[int]) -> np.ndarray:
        """!
        @brief Степень каждой строки.
        @param p Основания разрядов.
        @return Вектор длины prod(p).
        """
        return cls.digits(np.arange(int(np.prod(p))), p).sum(1)

    @classmethod
    def order(cls, p: Sequence[int]) -> np.ndarray:
        """!
        @brief Номера строк по возрастанию степени.
        @param p Основания разрядов.
        @return Перестановка номеров 0 … prod(p)-1.
        """
        g = cls.grades(p)
        idx = np.arange(len(g))
        return idx[np.lexsort((-idx, g))]

    @classmethod
    def count(cls, d: int, p: Sequence[int]) -> int:
        """!
        @brief Число строк степени не выше d.
        @details При d <= min(p) - 1 равно C(d + n, n): 1, 5, 15, 35 для n = 4.
        @param d Степень.
        @param p Основания разрядов.
        @return r(d).
        """
        return int((cls.grades(p) <= d).sum())

    @classmethod
    def select(cls, p: Sequence[int], mode: str, value: int) -> np.ndarray:
        """!
        @brief Номера отобранных строк H в порядке order().
        @param p Основания разрядов.
        @param mode SELECT_DEGREE: |k| <= value; SELECT_DIRECTIONS: все k_m < value.
        @param value d или t.
        @return Номера строк.
        """
        order = cls.order(p)
        if mode == SELECT_DEGREE:
            return order[:cls.count(value, p)]
        if mode == SELECT_DIRECTIONS:
            return order[(cls.digits(order, p) < value).all(1)]
        raise ValueError(f"Неизвестный отбор строк: {mode}")

    @staticmethod
    def max_value(p: Sequence[int], mode: str) -> int:
        """!
        @brief Наибольшее осмысленное значение d или t.
        @param p Основания разрядов.
        @param mode SELECT_DEGREE или SELECT_DIRECTIONS.
        @return Σ(p_m − 1) для d, min(p) для t.
        """
        return sum(b - 1 for b in p) if mode == SELECT_DEGREE else min(p)

    @classmethod
    def label(cls, i: int, p: Sequence[int]) -> str:
        """!
        @brief Запись строки k(n-1)…k0.
        @param i Номер строки.
        @param p Основания разрядов.
        @return Строка, например «0100».
        """
        return "".join(str(x) for x in cls.digits(i, p)[0][::-1])


class OrthogonalKernels:
    """!
    @brief Ортогональные ядра комнаты и матрица H.

    @details По J измерениям комнаты (нули заменяются на eps):
      1. каждое измерение раскладывается мультипликативно;
      2. для слоя m и префикса v одноимённые ядра J измерений образуют
         матрицу B (p_m x J); SVD B = U·Σ·Vᵀ, столбцы U по убыванию σ —
         ортогональное ядро U_m,v; столбец k_m — «направление k_m»;
      3. строка H с мультииндексом k:
         H[k, t] = Π_m U_m,v_m(t)[u_m(t), k_m].
    H ортогональна при любых ортогональных U. Знак столбца U выбирается
    так, чтобы его сумма была неотрицательной.
    """

    def __init__(self, x: np.ndarray, p: Sequence[int], eps: float = 1e-3):
        """!
        @brief Строит ядра по измерениям комнаты.
        @param x Матрица измерений (J x prod(p)).
        @param p Основания разрядов.
        @param eps Значение вместо нуля перед разложением.
        """
        ## @brief Основания разрядов.
        self.p = tuple(int(b) for b in p)
        ## @brief Число слоёв n.
        self.n = len(self.p)
        ## @brief Длина вектора N.
        self.length = int(np.prod(self.p))
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        dec = [MultiplicativeDecomposition.decompose(np.maximum(r, eps), self.p)[0]
               for r in x]
        ## @brief Ядра по слоям: kernels[m] формы (префикс…, p_m, p_m), оси [u_m, k_m].
        self.kernels: List[np.ndarray] = []
        ## @brief Сингулярные числа по слоям: sigmas[m] формы (префикс…, p_m).
        self.sigmas: List[np.ndarray] = []
        for m in range(self.n):
            b_all = np.stack([d[m] for d in dec], axis=-1)
            pm = self.p[m]
            flat = b_all.reshape(-1, pm, len(x))
            u, s, _ = np.linalg.svd(flat, full_matrices=True)
            sign = np.where(u.sum(1) < 0, -1.0, 1.0)
            u = u * sign[:, None, :]
            sig = np.zeros((len(flat), pm))
            sig[:, :s.shape[1]] = s
            self.kernels.append(u.reshape(b_all.shape[:-2] + (pm, pm)))
            self.sigmas.append(sig.reshape(b_all.shape[:-2] + (pm,)))

    def rows(self, k: Sequence[int]) -> np.ndarray:
        """!
        @brief Строки H с заданными номерами.
        @param k Номера строк.
        @return Матрица (len(k) x N).
        """
        k = np.asarray(k, dtype=np.int64)
        kd = GradedIndex.digits(k, self.p)
        td = GradedIndex.digits(np.arange(self.length), self.p)
        out = np.ones((len(k), self.length))
        for m in range(self.n):
            higher = self.p[m + 1:]
            pref = np.zeros(self.length, dtype=np.int64)
            for j in range(self.n - 1, m, -1):
                pref = pref * self.p[j] + td[:, j]
            um = self.kernels[m].reshape(int(np.prod(higher)) if higher else 1,
                                         self.p[m], self.p[m])
            out *= um[pref[None, :], td[None, :, m], kd[:, m][:, None]]
        return out

    def matrix(self) -> np.ndarray:
        """!
        @brief Матрица H целиком (строки в порядке номеров).
        @return Матрица (N x N).
        """
        return self.rows(np.arange(self.length))

    def _row_ids(self, r: Union[int, Sequence[int]]) -> np.ndarray:
        """!
        @brief Номера строк: число r — первые r в порядке GradedIndex.order().
        @param r Число строк или номера строк.
        @return Номера строк.
        """
        if np.ndim(r) == 0:
            return GradedIndex.order(self.p)[:int(r)]
        return np.asarray(r, dtype=np.int64)

    def basis(self, r: Union[int, Sequence[int]]) -> np.ndarray:
        """!
        @brief Строки H: первые r в порядке GradedIndex.order() или заданные номера.
        @param r Число строк или номера строк.
        @return Матрица (q x N) с ортонормированными строками.
        """
        return self.rows(self._row_ids(r))

    def project(self, x: np.ndarray, r: Union[int, Sequence[int]]) -> Tuple[np.ndarray, int]:
        """!
        @brief Коэффициенты проекции на строки H по слоям (БНС).
        @details g_0 = x; g_(m+1)(k_0…k_m; v) = Σ_(u_m) U_m,v[u_m, k_m]·g_m(k_0…k_(m-1); u_m, v).
        Вычисляются только ветви (k_0…k_m), которые входят в нужные строки.
        @param x Матрица входов (S x N).
        @param r Число строк (первые r по order()) или номера строк.
        @return (коэффициенты S x q в порядке строк,
        число умножений на один вход без возведения в квадрат).
        """
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        s = len(x)
        order = self._row_ids(r)
        need = [tuple(int(v) for v in row) for row in GradedIndex.digits(order, self.p)]
        g: Dict[Tuple[int, ...], np.ndarray] = {(): x.reshape((s,) + self.p[::-1])}
        mults = 0
        for m in range(self.n):
            um = self.kernels[m]
            keep = {row[:m + 1] for row in need}
            nxt = {}
            for key, arr in g.items():
                for k in range(self.p[m]):
                    if key + (k,) not in keep:
                        continue
                    nxt[key + (k,)] = (arr * um[..., :, k][None]).sum(-1)
                    mults += arr.size // s
            g = nxt
        return np.column_stack([g[row].reshape(s) for row in need]), mults

    def layered_multiplications(self, r: Union[int, Sequence[int]]) -> int:
        """!
        @brief Умножений на один вход: послойная проекция и квадраты q коэффициентов.
        @param r Число строк или номера строк.
        @return Число умножений.
        """
        return self.project(np.zeros((1, self.length)), r)[1] + len(self._row_ids(r))

    @staticmethod
    def direct_multiplications(r: int, n_len: int) -> int:
        """!
        @brief Умножений на один вход при прямом умножении на r строк: r·N + r.
        @param r Число строк.
        @param n_len Длина вектора N.
        @return Число умножений.
        """
        return r * n_len + r
