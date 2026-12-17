# -*- coding: utf-8 -*-
"""!
@file test_kernels.py
@brief Ортогональные ядра, матрица H, порядок строк по степени, послойная
проекция и число умножений.
"""

import itertools
import math

import numpy as np
import pytest

from ujiapp.fnn_core import GradedIndex, MultiplicativeDecomposition, OrthogonalKernels

P4 = (4, 4, 4, 4)


def room(seed, j=20, n=256, zeros=0.5):
    """!
    @brief Случайные измерения комнаты с нулями.
    """
    rng = np.random.default_rng(seed)
    base = rng.random(n) * (rng.random(n) > zeros)
    x = base[None] * (1 + 0.2 * rng.standard_normal((j, n)))
    x = np.clip(x, 0, None)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("j", [1, 3, 20])
def test_kernels_are_orthogonal(seed, j):
    """!
    @brief Каждое U_m,v — ортогональная матрица 4 × 4, сумма столбцов ≥ 0,
    сингулярные числа по убыванию.
    """
    k = OrthogonalKernels(room(seed, j), P4)
    for u, s in zip(k.kernels, k.sigmas):
        flat = u.reshape(-1, 4, 4)
        eye = np.einsum("aik,ail->akl", flat, flat)
        assert np.allclose(eye, np.eye(4)[None], atol=1e-12)
        assert np.all(flat.sum(1) >= -1e-12)
        assert np.all(np.diff(s.reshape(-1, 4), axis=1) <= 1e-12)


def test_h_is_orthogonal(seed):
    """!
    @brief H·Hᵀ = I.
    """
    h = OrthogonalKernels(room(seed), P4).matrix()
    assert h.shape == (256, 256)
    assert np.abs(h @ h.T - np.eye(256)).max() < 1e-12


def test_h_entries_match_formula(seed):
    """!
    @brief H[k, t] = Π_m U_m,v_m(t)[u_m(t), k_m], проверка по определению.
    """
    p = (4, 4, 4)
    rng = np.random.default_rng(seed)
    k = OrthogonalKernels(rng.random((7, 64)) + 0.01, p)
    h = k.matrix()
    for _ in range(50):
        row, col = rng.integers(64, size=2)
        kd = GradedIndex.digits(row, p)[0]
        u = GradedIndex.digits(col, p)[0]
        val = 1.0
        for m in range(3):
            prefix = tuple(u[j] for j in range(2, m, -1))
            val *= k.kernels[m][prefix + (u[m], kd[m])]
        assert np.isclose(h[row, col], val, atol=1e-14)


def test_graded_order_and_counts():
    """!
    @brief r(d) = C(d+4, 4) = 1, 5, 15, 35; первые строки 0000, 1000, 0100,
    0010, 0001, затем степень 2; степени не убывают.
    """
    assert [GradedIndex.count(d, P4) for d in range(4)] == [1, 5, 15, 35]
    assert all(GradedIndex.count(d, P4) == math.comb(d + 4, 4) for d in range(4))
    order = GradedIndex.order(P4)
    labels = [GradedIndex.label(i, P4) for i in order[:6]]
    assert labels == ["0000", "1000", "0100", "0010", "0001", "2000"]
    g = GradedIndex.grades(P4)[order]
    assert np.all(np.diff(g) >= 0)
    assert sorted(order.tolist()) == list(range(256))
    shell2 = {GradedIndex.label(i, P4) for i in order[5:15]}
    expected = {"".join(map(str, t)) for t in itertools.product(range(3), repeat=4)
                if sum(t) == 2}
    assert shell2 == expected


@pytest.mark.parametrize("r", [1, 2, 5, 7, 15, 35, 60])
def test_layered_projection_equals_direct(seed, r):
    """!
    @brief Послойная проекция (БНС) равна прямому умножению на первые r строк H.
    """
    k = OrthogonalKernels(room(seed), P4)
    x = room(seed + 100, 9)
    c, _ = k.project(x, r)
    w = k.basis(r)
    assert w.shape == (r, 256)
    assert np.allclose(w @ w.T, np.eye(r), atol=1e-12)
    assert np.abs(c - x @ w.T).max() < 1e-12


def test_multiplication_counts():
    """!
    @brief Послойно 341, 793, 1387, 2159 при r = 1, 5, 15, 35; прямо
    r·N + r = 257, 1285, 3855, 8995; при r = 2 — между значениями для r = 1 и r = 5.
    """
    k = OrthogonalKernels(room(0), P4)
    assert [k.layered_multiplications(r) for r in (1, 5, 15, 35)] == [341, 793, 1387, 2159]
    assert [OrthogonalKernels.direct_multiplications(r, 256)
            for r in (1, 5, 15, 35)] == [257, 1285, 3855, 8995]
    assert 341 < k.layered_multiplications(2) < 793


def test_identical_measurements_give_row_0000():
    """!
    @brief Все измерения одинаковы: строка 0000 пропорциональна измерению
    (косинус 1).
    """
    rng = np.random.default_rng(3)
    v = rng.random(256) + 0.05
    v /= np.linalg.norm(v)
    k = OrthogonalKernels(np.tile(v, (5, 1)), P4)
    assert np.isclose(abs(k.basis(1)[0] @ v), 1.0, atol=1e-12)


def test_energy_bounded_and_full_basis(seed):
    """!
    @brief Энергия проекции единичного вектора от 0 до 1, не убывает с r;
    на всю H — ровно 1.
    """
    k = OrthogonalKernels(room(seed), P4)
    x = room(seed + 7, 4)
    prev = np.zeros(len(x))
    for r in (1, 5, 15, 35):
        e = (k.project(x, r)[0] ** 2).sum(1)
        assert np.all((e >= prev - 1e-12) & (e <= 1 + 1e-12))
        prev = e
    assert np.allclose(((x @ k.matrix().T) ** 2).sum(1), 1.0)


def test_eps_replaces_zeros():
    """!
    @brief Измерение с нулями раскладывается после замены нулей на eps:
    сборка из его ядер даёт вектор без нулей.
    """
    x = np.zeros(16)
    x[:3] = 1.0
    th, a = MultiplicativeDecomposition.decompose(np.maximum(x, 1e-3), (4, 4))
    assert np.all(MultiplicativeDecomposition.compose(th, a, (4, 4)) > 0)


def test_select_rows():
    """!
    @brief Отбор строк: по d — 1, 5, 15, 35 строк; по t — t^4 строк, у всех
    цифры меньше t; при t = 2 метки из 0 и 1.
    """
    from ujiapp.fnn_core import SELECT_DEGREE, SELECT_DIRECTIONS
    assert [len(GradedIndex.select(P4, SELECT_DEGREE, d)) for d in range(4)] == [1, 5, 15, 35]
    assert [len(GradedIndex.select(P4, SELECT_DIRECTIONS, t)) for t in range(1, 5)] == \
        [1, 16, 81, 256]
    labels = {GradedIndex.label(i, P4) for i in GradedIndex.select(P4, SELECT_DIRECTIONS, 2)}
    assert labels == {"".join(map(str, b)) for b in itertools.product((0, 1), repeat=4)}
    assert GradedIndex.max_value(P4, SELECT_DEGREE) == 12
    assert GradedIndex.max_value((2, 3, 4), SELECT_DIRECTIONS) == 2
    with pytest.raises(ValueError):
        GradedIndex.select(P4, "x", 1)


@pytest.mark.parametrize("p", [(2,) * 8, (16, 16), (4, 4, 16), (3, 3, 3, 3, 3)])
def test_other_bases(seed, p):
    """!
    @brief Другие основания: H ортогональна, послойная проекция на строки
    отбора t = 2 совпадает с прямой.
    """
    from ujiapp.fnn_core import SELECT_DIRECTIONS
    n = int(np.prod(p))
    rng = np.random.default_rng(seed)
    x = rng.random((6, n)) * (rng.random((6, n)) > 0.4)
    k = OrthogonalKernels(x, p)
    h = k.matrix()
    assert np.abs(h @ h.T - np.eye(n)).max() < 1e-12
    rows = GradedIndex.select(p, SELECT_DIRECTIONS, 2)
    c, _ = k.project(x, rows)
    assert np.abs(c - x @ k.basis(rows).T).max() < 1e-12
