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

from ujiapp.fnn_core import (NORM_LEN, NORM_SUM, GradedIndex, MultiplicativeDecomposition,
                             OrthogonalKernels, ProjectionEnergy, RoomBases)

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


@pytest.mark.parametrize("norm", [NORM_LEN, NORM_SUM])
@pytest.mark.parametrize("j", [1, 3, 20])
def test_kernels_are_orthogonal(seed, norm, j):
    """!
    @brief Каждое U_m,v — ортогональная матрица 4 × 4, сумма столбцов ≥ 0,
    сингулярные числа по убыванию.
    """
    k = OrthogonalKernels(room(seed, j), P4, norm)
    for u, s in zip(k.kernels, k.sigmas):
        flat = u.reshape(-1, 4, 4)
        eye = np.einsum("aik,ail->akl", flat, flat)
        assert np.allclose(eye, np.eye(4)[None], atol=1e-12)
        assert np.all(flat.sum(1) >= -1e-12)
        sf = s.reshape(-1, 4)
        assert np.all(np.diff(sf, axis=1) <= 1e-12)


@pytest.mark.parametrize("norm", [NORM_LEN, NORM_SUM])
def test_h_is_orthogonal(seed, norm):
    """!
    @brief H·Hᵀ = I при обеих нормировках.
    """
    h = OrthogonalKernels(room(seed), P4, norm).matrix()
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


@pytest.mark.parametrize("d", [0, 1, 2, 3])
@pytest.mark.parametrize("norm", [NORM_LEN, NORM_SUM])
def test_layered_projection_equals_direct(seed, d, norm):
    """!
    @brief Послойная проекция (БНС) равна прямому умножению на строки H.
    """
    k = OrthogonalKernels(room(seed), P4, norm)
    x = room(seed + 100, 9)
    c, _ = k.project(x, d)
    w = k.basis(d)
    assert w.shape == (GradedIndex.count(d, P4), 256)
    assert np.abs(c - x @ w.T).max() < 1e-12
    assert np.allclose(ProjectionEnergy.from_coefficients(c),
                       ProjectionEnergy.energies(x, [w])[:, 0])


def test_multiplication_counts():
    """!
    @brief Послойно 341, 793, 1387, 2159; прямо r·N + r = 257, 1285, 3855, 8995.
    """
    k = OrthogonalKernels(room(0), P4)
    assert [k.layered_multiplications(d) for d in range(4)] == [341, 793, 1387, 2159]
    assert [OrthogonalKernels.direct_multiplications(GradedIndex.count(d, P4), 256)
            for d in range(4)] == [257, 1285, 3855, 8995]


def test_identical_measurements_give_row_0000():
    """!
    @brief Все измерения одинаковы: при ядрах длины 1 строка 0000
    пропорциональна измерению (косинус 1), энергия проекции на неё равна 1.
    """
    rng = np.random.default_rng(3)
    v = rng.random(256) + 0.05
    v /= np.linalg.norm(v)
    k = OrthogonalKernels(np.tile(v, (5, 1)), P4, NORM_LEN)
    h0 = k.basis(0)[0]
    assert np.isclose(abs(h0 @ v), 1.0, atol=1e-12)


def test_energy_bounded_and_full_basis(seed):
    """!
    @brief Энергия проекции единичного вектора от 0 до 1; на всю H — ровно 1.
    """
    k = OrthogonalKernels(room(seed), P4)
    x = room(seed + 7, 4)
    for d in range(4):
        e = ProjectionEnergy.energies(x, [k.basis(d)])[:, 0]
        assert np.all((e >= -1e-12) & (e <= 1 + 1e-12))
    assert np.allclose(ProjectionEnergy.energies(x, [k.matrix()])[:, 0], 1.0)


def test_room_bases(seed):
    """!
    @brief SVD комнаты — ортонормированные строки, ранг не больше J;
    средний эталон единичной длины.
    """
    x = room(seed, 3)
    s = RoomBases.svd(x, 15)
    assert s.shape == (3, 256)
    assert np.allclose(s @ s.T, np.eye(3))
    t = RoomBases.mean_template(x)
    assert np.isclose(np.linalg.norm(t), 1.0)


def test_eps_replaces_zeros():
    """!
    @brief Измерение с нулями раскладывается после замены нулей на eps:
    сборка из его ядер даёт вектор без нулей.
    """
    x = np.zeros(16)
    x[:3] = 1.0
    th, a = MultiplicativeDecomposition.decompose(np.maximum(x, 1e-3), (4, 4))
    assert np.all(MultiplicativeDecomposition.compose(th, a, (4, 4)) > 0)
