# -*- coding: utf-8 -*-
"""!
@file fnn_core.py
@brief Математика быстрых нейронных сетей (БНС) А. Ю. Дорогова для
определения комнаты внутри класса (здание + этаж).

@details Модуль работает только с массивами numpy. Классы:

- FactorBases — основания разрядов p = (4, 4, …, 4) под длину вектора;
- MultiplicativeDecomposition — мультипликативное разложение вектора
  f = α·θ0·θ1·…·θ(n-1) с нормировкой ядер по длине или по сумме и
  обратная сборка;
- GradedIndex — мультииндексы строк k = (k0, …, k(n-1)), степень
  |k| = Σ km и порядок строк по возрастанию степени;
- OrthogonalKernels — ортогональные ядра комнаты (SVD одноимённых ядер
  измерений), строки матрицы H и послойная проекция (БНС);
- RoomBases — базисы сравнения: SVD измерений комнаты и средний эталон;
- ProjectionEnergy — энергия проекции векторов на базисы.

Вектор длины N = p0·p1·…·p(n-1) рассматривается как массив с разрядами
u0 … u(n-1), u0 — младший разряд (reshape(p[::-1]) numpy). Ядро слоя m
имеет форму (p(n-1), …, p(m)): последняя ось — разряд u_m, остальные —
старшие разряды (префикс), по которым выбирается ядро.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

## @brief Нормировка ядер: по евклидовой длине.
NORM_LEN = "len"
## @brief Нормировка ядер: по сумме компонент.
NORM_SUM = "sum"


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

    @details Шаг m: для каждой группы из p_m чисел (фиксированы старшие
    разряды) считается норма S_m — евклидова длина (NORM_LEN) или сумма
    (NORM_SUM); ядро θm = группа / S_m; дальше раскладывается вектор норм.
    После последнего шага остаётся число α. Группа из одних нулей даёт ядро
    (1, 0, …, 0) и норму 0.
    """

    @staticmethod
    def _norm(a: np.ndarray, norm: str) -> np.ndarray:
        """!
        @brief Норма групп по последней оси.
        @param a Массив.
        @param norm NORM_LEN или NORM_SUM.
        @return Массив без последней оси.
        """
        if norm == NORM_LEN:
            return np.sqrt((a * a).sum(-1))
        if norm == NORM_SUM:
            return a.sum(-1)
        raise ValueError(f"Неизвестная нормировка ядер: {norm}")

    @classmethod
    def decompose(cls, f: np.ndarray, p: Sequence[int],
                  norm: str = NORM_LEN) -> Tuple[List[np.ndarray], float]:
        """!
        @brief Разложить вектор на ядра.
        @param f Вектор длины prod(p).
        @param p Основания разрядов (p0 — младший).
        @param norm NORM_LEN или NORM_SUM.
        @return (θ0 … θ(n-1), α); θm имеет форму (p(n-1), …, p(m)).
        """
        F = np.asarray(f, dtype=np.float64).reshape(tuple(p)[::-1])
        thetas = []
        for _ in range(len(p)):
            s = cls._norm(F, norm)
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

    def __init__(self, x: np.ndarray, p: Sequence[int], norm: str = NORM_LEN,
                 eps: float = 1e-3):
        """!
        @brief Строит ядра по измерениям комнаты.
        @param x Матрица измерений (J x prod(p)).
        @param p Основания разрядов.
        @param norm Нормировка ядер разложения (NORM_LEN или NORM_SUM).
        @param eps Значение вместо нуля перед разложением.
        """
        ## @brief Основания разрядов.
        self.p = tuple(int(b) for b in p)
        ## @brief Число слоёв n.
        self.n = len(self.p)
        ## @brief Длина вектора N.
        self.length = int(np.prod(self.p))
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        dec = [MultiplicativeDecomposition.decompose(np.maximum(r, eps), self.p, norm)[0]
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

    def basis(self, d: int) -> np.ndarray:
        """!
        @brief Строки H степени не выше d в порядке GradedIndex.order().
        @param d Степень.
        @return Матрица (r(d) x N) с ортонормированными строками.
        """
        order = GradedIndex.order(self.p)
        return self.rows(order[:GradedIndex.count(d, self.p)])

    def project(self, x: np.ndarray, d: int) -> Tuple[np.ndarray, int]:
        """!
        @brief Коэффициенты проекции на строки степени не выше d по слоям (БНС).
        @details g_0 = x; g_(m+1)(k_0…k_m; v) = Σ_(u_m) U_m,v[u_m, k_m]·g_m(k_0…k_(m-1); u_m, v).
        Ветви с k_0 + … + k_m > d не вычисляются.
        @param x Матрица входов (S x N).
        @param d Степень.
        @return (коэффициенты S x r(d) в порядке GradedIndex.order(),
        число умножений на один вход без возведения в квадрат).
        """
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        s = len(x)
        g: Dict[Tuple[int, ...], np.ndarray] = {(): x.reshape((s,) + self.p[::-1])}
        mults = 0
        for m in range(self.n):
            um = self.kernels[m]
            nxt = {}
            for key, arr in g.items():
                for k in range(self.p[m]):
                    if sum(key) + k > d:
                        continue
                    nxt[key + (k,)] = (arr * um[..., :, k][None]).sum(-1)
                    mults += arr.size // s
            g = nxt
        num = {}
        for key, val in g.items():
            i, w = 0, 1
            for m, km in enumerate(key):
                i += km * w
                w *= self.p[m]
            num[i] = val.reshape(s)
        order = GradedIndex.order(self.p)[:GradedIndex.count(d, self.p)]
        return np.column_stack([num[int(i)] for i in order]), mults

    def layered_multiplications(self, d: int) -> int:
        """!
        @brief Умножений на один вход: послойная проекция и квадраты r(d) коэффициентов.
        @param d Степень.
        @return Число умножений.
        """
        return self.project(np.zeros((1, self.length)), d)[1] + GradedIndex.count(d, self.p)

    @staticmethod
    def direct_multiplications(r: int, n_len: int) -> int:
        """!
        @brief Умножений на один вход при прямом умножении на r строк: r·N + r.
        @param r Число строк.
        @param n_len Длина вектора N.
        @return Число умножений.
        """
        return r * n_len + r


class RoomBases:
    """!
    @brief Базисы комнаты для сравнения с ядрами.
    """

    @staticmethod
    def svd(x: np.ndarray, r: int) -> np.ndarray:
        """!
        @brief Первые r левых сингулярных векторов матрицы измерений.
        @param x Матрица измерений (J x N).
        @param r Ранг; ограничивается рангом матрицы min(J, N).
        @return Матрица (r' x N) с ортонормированными строками, r' = min(r, J, N).
        """
        u, _, _ = np.linalg.svd(np.asarray(x, dtype=np.float64).T, full_matrices=False)
        return u[:, :min(r, u.shape[1])].T

    @staticmethod
    def mean_template(x: np.ndarray) -> np.ndarray:
        """!
        @brief Средний эталон единичной длины.
        @param x Матрица измерений (J x N).
        @return Матрица (1 x N).
        """
        w = np.asarray(x, dtype=np.float64).mean(0)
        n = np.linalg.norm(w)
        return (w / (n if n > 0 else 1.0))[None, :]


class ProjectionEnergy:
    """!
    @brief Энергия проекции на базисы с ортонормированными строками.
    """

    @staticmethod
    def energies(x: np.ndarray, bases: Sequence[np.ndarray]) -> np.ndarray:
        """!
        @brief E = ‖W·x‖² для каждого входа и каждого базиса.
        @param x Матрица входов (S x N).
        @param bases Базисы W (r_i x N).
        @return Матрица (S x число базисов).
        """
        x = np.atleast_2d(x)
        return np.column_stack([((x @ w.T) ** 2).sum(1) for w in bases])

    @staticmethod
    def from_coefficients(c: np.ndarray) -> np.ndarray:
        """!
        @brief Энергия по коэффициентам проекции.
        @param c Матрица коэффициентов (S x r).
        @return Вектор длины S.
        """
        return (c ** 2).sum(1)
