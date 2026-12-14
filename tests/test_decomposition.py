# -*- coding: utf-8 -*-
"""!
@file test_decomposition.py
@brief Мультипликативное разложение: точная сборка, нормировка ядер, нулевые группы.
"""

import numpy as np
import pytest

from ujiapp.fnn_core import NORM_LEN, NORM_SUM, FactorBases, MultiplicativeDecomposition

P4 = (4, 4, 4, 4)


@pytest.mark.parametrize("norm", [NORM_LEN, NORM_SUM])
@pytest.mark.parametrize("p", [(4,), (4, 4), (4, 4, 4), P4, (2, 3, 4)])
def test_compose_restores_vector(seed, norm, p):
    """!
    @brief Сборка из ядер и α восстанавливает вектор с нулями и без.
    """
    rng = np.random.default_rng(seed)
    x = rng.random(int(np.prod(p)))
    x[rng.random(len(x)) < 0.4] = 0.0
    th, a = MultiplicativeDecomposition.decompose(x, p, norm)
    assert np.allclose(MultiplicativeDecomposition.compose(th, a, p), x, atol=1e-13)


@pytest.mark.parametrize("norm", [NORM_LEN, NORM_SUM])
def test_kernel_shapes_and_norms(seed, norm):
    """!
    @brief Ядро слоя m имеет форму (4,)*(n−m); каждое ненулевое ядро имеет
    длину 1 (NORM_LEN) или сумму 1 (NORM_SUM).
    """
    rng = np.random.default_rng(seed)
    x = rng.random(256) + 0.01
    th, a = MultiplicativeDecomposition.decompose(x, P4, norm)
    assert len(th) == 4
    for m, t in enumerate(th):
        assert t.shape == (4,) * (4 - m)
        v = np.sqrt((t ** 2).sum(-1)) if norm == NORM_LEN else t.sum(-1)
        assert np.allclose(v, 1.0)
    if norm == NORM_LEN:
        assert np.isclose(a, np.linalg.norm(x))
    else:
        assert np.isclose(a, x.sum())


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


def test_unknown_norm():
    """!
    @brief Неизвестная нормировка — ValueError.
    """
    with pytest.raises(ValueError):
        MultiplicativeDecomposition.decompose(np.ones(16), (4, 4), "max")


@pytest.mark.parametrize("n, expected", [(1, (4,)), (4, (4,)), (5, (4, 4)), (16, (4, 4)),
                                         (17, (4, 4, 4)), (88, (4, 4, 4, 4)),
                                         (256, (4, 4, 4, 4)), (257, (4,) * 5)])
def test_factor_bases(n, expected):
    """!
    @brief Наименьшая длина 4^k, не меньшая n.
    """
    assert FactorBases.for_length(n) == expected
