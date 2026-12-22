# -*- coding: utf-8 -*-
"""!
@file test_decomposition.py
@brief Мультипликативное разложение: точная сборка, длина ядер, нулевые группы.
"""

import numpy as np
import pytest

from ujiapp.fnn_core import FactorBases, MultiplicativeDecomposition

P4 = (4, 4, 4, 4)


@pytest.mark.parametrize("p", [(4,), (4, 4), (4, 4, 4), P4, (2, 3, 4)])
def test_compose_restores_vector(seed, p):
    """!
    @brief Сборка из ядер и α восстанавливает вектор с нулями и без.
    """
    rng = np.random.default_rng(seed)
    x = rng.random(int(np.prod(p)))
    x[rng.random(len(x)) < 0.4] = 0.0
    th, a = MultiplicativeDecomposition.decompose(x, p)
    assert np.allclose(MultiplicativeDecomposition.compose(th, a, p), x, atol=1e-13)


def test_kernel_shapes_and_norms(seed):
    """!
    @brief Ядро слоя m имеет форму (4,)*(n−m), длина каждого ядра 1,
    α — длина вектора.
    """
    rng = np.random.default_rng(seed)
    x = rng.random(256) + 0.01
    th, a = MultiplicativeDecomposition.decompose(x, P4)
    assert len(th) == 4
    for m, t in enumerate(th):
        assert t.shape == (4,) * (4 - m)
        assert np.allclose(np.sqrt((t ** 2).sum(-1)), 1.0)
    assert np.isclose(a, np.linalg.norm(x))


def test_zero_group_gives_delta_kernel():
    """!
    @brief Группа из одних нулей даёт ядро (1, 0, 0, 0), сборка точна.
    """
    x = np.arange(1.0, 17.0)
    x[4:8] = 0.0
    th, a = MultiplicativeDecomposition.decompose(x, (4, 4))
    assert np.array_equal(th[0][1], [1.0, 0.0, 0.0, 0.0])
    assert np.allclose(MultiplicativeDecomposition.compose(th, a, (4, 4)), x)


def test_zero_vector():
    """!
    @brief Нулевой вектор: α = 0, сборка даёт нули.
    """
    th, a = MultiplicativeDecomposition.decompose(np.zeros(64), (4, 4, 4))
    assert a == 0.0
    assert np.all(MultiplicativeDecomposition.compose(th, a, (4, 4, 4)) == 0)


def test_kronecker_vector_has_identical_kernels(seed):
    """!
    @brief Вектор-произведение a⊗b: ядра слоя 0 одинаковы при всех префиксах.
    """
    rng = np.random.default_rng(seed)
    a, b = rng.random(4) + 0.1, rng.random(4) + 0.1
    x = np.kron(b, a)
    th, _ = MultiplicativeDecomposition.decompose(x, (4, 4))
    assert np.allclose(th[0], a / np.linalg.norm(a))


@pytest.mark.parametrize("n, expected", [(1, (4,)), (4, (4,)), (5, (4, 4)), (16, (4, 4)),
                                         (17, (4, 4, 4)), (88, (4, 4, 4, 4)),
                                         (256, (4, 4, 4, 4)), (257, (4,) * 5)])
def test_factor_bases(n, expected):
    """!
    @brief Наименьшая длина 4^k, не меньшая n.
    """
    assert FactorBases.for_length(n) == expected


def full_vector(seed):
    """!
    @brief Разреженный вектор из 520 элементов единичной длины.
    """
    rng = np.random.default_rng(seed)
    x = np.zeros(520)
    x[rng.choice(520, 17, replace=False)] = rng.random(17) + 0.05
    return x / np.linalg.norm(x)


def test_full_vector_decomposition(seed):
    """!
    @brief 520 = 8·5·13: 65 + 13 + 1 сомножителей, длина каждого 1, сборка точна.
    """
    x = full_vector(seed)
    p = FactorBases.FULL_520
    assert int(np.prod(p)) == 520
    th, a = MultiplicativeDecomposition.decompose(x, p)
    assert [t.shape for t in th] == [(13, 5, 8), (13, 5), (13,)]
    for t in th:
        assert np.allclose((t ** 2).sum(-1), 1.0)
    assert np.isclose(a, 1.0)
    assert np.allclose(MultiplicativeDecomposition.compose(th, a, p), x, atol=1e-15)


def test_full_vector_element_by_digits(seed):
    """!
    @brief Элемент u = 40·u2 + 8·u1 + u0 равен α·θ2(u2)·θ1(u1)·θ0(u0).
    """
    x = full_vector(seed)
    (t0, t1, t2), a = MultiplicativeDecomposition.decompose(x, FactorBases.FULL_520)
    for u in range(520):
        u2, u1, u0 = u // 40, u // 8 % 5, u % 8
        assert np.isclose(a * t2[u2] * t1[u2, u1] * t0[u2, u1, u0], x[u], atol=1e-15)


def test_full_vector_zero_samples(seed):
    """!
    @brief Нулевая выборка даёт единичный импульс.
    """
    x = full_vector(seed)
    (t0, _, _), _ = MultiplicativeDecomposition.decompose(x, FactorBases.FULL_520)
    zero = ~x.reshape(13, 5, 8).any(-1)
    assert zero.any()
    assert np.array_equal(t0[zero], np.tile(np.eye(8)[0], (zero.sum(), 1)))


def censored_mean_filter(f, p):
    """!
    @brief Разложение фильтром среднего с цензурированием нулей и нормированием
    образующих функций, выборка за выборкой.
    @param f Вектор длины prod(p).
    @param p Основания разрядов.
    @return (образующие функции по шагам, выход последнего фильтра).
    """
    values, phis = np.asarray(f, dtype=float), []
    for pm in p:
        samples = values.reshape(-1, pm)
        out, phi = np.zeros(len(samples)), np.zeros_like(samples)
        for i, q in enumerate(samples):
            mean = q.sum() / pm
            if np.abs(q).max() == 0:
                g = np.eye(pm)[0]
            elif mean == 0:
                g, mean = q, 1.0
            else:
                g = q / mean
            norm = np.sqrt((g ** 2).sum())
            out[i], phi[i] = mean * norm, g / norm
        phis.append(phi)
        values = out
    return phis, float(values[0])


def test_mean_filter_gives_same_factors(seed):
    """!
    @brief Для неотрицательного вектора фильтр среднего с нормированием и
    фильтр-норма дают одинаковые сомножители.
    """
    x, p = full_vector(seed), FactorBases.FULL_520
    th, a = MultiplicativeDecomposition.decompose(x, p)
    phis, fn = censored_mean_filter(x, p)
    assert np.isclose(a, fn)
    for t, phi in zip(th, phis):
        assert np.allclose(t.reshape(phi.shape), phi, atol=1e-13)
