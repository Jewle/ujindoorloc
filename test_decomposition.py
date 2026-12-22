"""Проверки разложения: python3 -m pytest"""

import os

import numpy as np
import pytest

from decomposition import BASES, compose, decompose, digits
from fingerprints import Fingerprints

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "trainingData.csv")


@pytest.fixture(params=range(5))
def f(request):
    rng = np.random.default_rng(request.param)
    x = np.zeros(520)
    x[rng.choice(520, 17, replace=False)] = rng.random(17) + 0.05
    return x / np.linalg.norm(x)


def test_sizes_and_norms(f):
    steps, fn = decompose(f)
    assert [s.phi.shape for s in steps] == [(65, 8), (13, 5), (1, 13)]
    for s in steps:
        assert np.allclose((s.phi ** 2).sum(axis=1), 1)
    assert np.isclose(fn, 1)


def test_restores_vector(f):
    assert np.allclose(compose(*decompose(f)), f, atol=1e-15)


def test_signed_vector_with_zero_mean():
    x = np.random.default_rng(0).normal(size=520)
    x[:8] = [1, -1, 0, 0, 0, 0, 0, 0]
    assert np.allclose(compose(*decompose(x)), x, atol=1e-12)


def test_element_is_product_of_three(f):
    (s0, s1, s2), fn = decompose(f)
    for u in range(520):
        u0, u1, u2 = digits(u)
        assert u == 40 * u2 + 8 * u1 + u0
        assert np.isclose(s0.phi[5 * u2 + u1, u0] * s1.phi[u2, u1] * s2.phi[0, u2] * fn,
                          f[u], atol=1e-15)


def test_zero_sample_and_zero_vector(f):
    s0 = decompose(f)[0][0]
    assert s0.is_zero.any()
    assert np.all(s0.phi[s0.is_zero] == np.eye(8)[0])
    steps, fn = decompose(np.zeros(520))
    assert fn == 0 and not compose(steps, fn).any()


def test_wrong_length():
    with pytest.raises(ValueError):
        decompose(np.ones(256))


@pytest.mark.skipif(not os.path.exists(DATA), reason="нет data/trainingData.csv")
def test_real_data():
    data = Fingerprints.load(DATA)
    assert len(data.wap) == int(np.prod(BASES))
    assert len(data.classes()) == 13
    assert sum(len(data.rooms(*c)) for c in data.classes()) == 735
    for r in range(0, len(data.table), 40):
        x = data.vector(r)
        assert np.allclose(compose(*decompose(x)), x, atol=1e-14)
