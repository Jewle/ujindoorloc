import numpy as np
import pytest

from classification import RoomClassifier, split_random, splits_by_user
from decomposition import BASES, digits
from room_kernels import functions, layer, matrix, projection, room_layers


def fingerprints(count, seed=0, zeros=0.7):
    rng = np.random.default_rng(seed)
    base = rng.random(520) * (rng.random(520) > zeros)
    x = base * (1 + 0.2 * rng.normal(size=(count, 520))) * (rng.random((count, 520)) > 0.1)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def layers():
    return room_layers(functions(fingerprints(20)), 3)


def test_number_and_size_of_kernels(layers):
    assert [k.kernels.shape for k in layers] == [(65, 8, 3), (13, 5, 3), (1, 13, 3)]


def test_columns_are_orthonormal_or_zero(layers):
    for item in layers:
        gram = item.kernels.transpose(0, 2, 1) @ item.kernels
        for g in gram:
            assert np.allclose(g, np.diag(np.diag(g)), atol=1e-12)
            assert np.all(np.isclose(np.diag(g), 1) | (np.diag(g) == 0))


def test_eigenvalue_sum_is_number_of_nonzero_samples(layers):
    for item in layers:
        assert np.allclose(item.eigenvalues.sum(axis=1), item.nonzero)
        assert np.all(np.diff(item.eigenvalues, axis=1) <= 1e-9)


def test_matrix_element_is_product_of_kernel_elements(layers):
    h = matrix(layers)
    assert h.shape == (27, 520)
    w0, w1, w2 = (k.kernels for k in layers)
    for u in range(520):
        u0, u1, u2 = digits(u, BASES)
        for v in range(27):
            v0, v1, v2 = digits(v, (3, 3, 3))
            assert np.isclose(h[v, u], w0[5 * u2 + u1, u0, v0] * w1[u2, u1, v1] * w2[0, u2, v2],
                              atol=1e-14)


def test_matrix_rows_are_orthonormal_when_kernels_are_full():
    x = np.random.default_rng(2).random((20, 520))
    h = matrix(room_layers(functions(x), 3))
    assert np.allclose(h @ h.T, np.eye(27), atol=1e-12)


def test_rows_with_zero_kernel_columns(layers):
    gram = matrix(layers) @ matrix(layers).T
    assert np.all(np.diag(gram) <= 1 + 1e-12)
    v0 = np.arange(27) % 3
    assert np.allclose(gram[v0[:, None] != v0[None, :]], 0, atol=1e-12)


def test_full_kernels_keep_the_norm():
    x = np.random.default_rng(1).random((30, 520))
    h = matrix(room_layers(functions(x), 13))
    assert np.allclose(h @ h.T, np.diag(np.diag(h @ h.T)), atol=1e-10)
    f = x[0] / np.linalg.norm(x[0])
    assert np.isclose(projection(h, f), 1)


def test_single_measurement_is_restored():
    f = fingerprints(1)[0]
    h = matrix(room_layers(functions([f]), 1))
    assert np.allclose(h[0], f, atol=1e-14)


def test_zero_class_gives_zero_kernel():
    assert not layer(np.zeros((1, 4, 8)), 3).kernels.any()


def test_classifier_finds_rooms():
    x = np.concatenate([fingerprints(20, seed=s) for s in range(5)])
    rooms = np.repeat(np.arange(5), 20)
    train = np.tile(np.arange(20) < 14, 5)
    model = RoomClassifier([p[:, train] for p in functions(x)], rooms[train], 2)
    assert np.all(model.predict(x[~train]) == rooms[~train])
    h = model.h[:model.rows_per_room]
    assert np.isclose(model.projections(x[:1])[0, 0], projection(h, x[0]))


def test_splits():
    rooms, users = np.array([0, 0, 1, 1, 1]), np.array([1, 2, 1, 1, 1])
    pairs = list(splits_by_user(users, rooms))
    assert [test.tolist() for _, test in pairs] == [[True] + [False] * 4, [False, True] + [False] * 3]
    for train, test in split_random(np.zeros(100, dtype=int)):
        assert train.sum() == 70 and not (train & test).any()
