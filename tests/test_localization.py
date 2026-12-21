# -*- coding: utf-8 -*-
"""!
@file test_localization.py
@brief Уровень 2 и эксперимент целиком на синтетических данных формата UJIndoorLoc.
"""

import numpy as np
import pytest

from ujiapp.data import RssiNormalizer
from ujiapp.fnn_research import FnnConfig, FnnStudy, RoomLocalizer, TrainTestSplit


def class_data(ds, label):
    """!
    @brief RSSI в [0, 1], комната и USERID измерений одного класса.
    """
    m = ds.labels() == label
    z = RssiNormalizer().unit(ds.wap_matrix())[m]
    room = ds.df["SPACEID"].to_numpy()[m]
    user = ds.df["USERID"].to_numpy()[m]
    return z, room, user


def test_localizer_recognizes_rooms(synthetic_dataset, seed):
    """!
    @brief На разделимых комнатах комната измерения другого человека
    узнаётся не меньше чем в 80 % случаев; вычисления точны.
    """
    z, room, user = class_data(synthetic_dataset, 0)
    train = TrainTestSplit.by_user(room, user, np.random.default_rng(seed))
    loc = RoomLocalizer(z[train], room[train], FnnConfig())
    x = loc.prepare(z[~train])
    assert loc.p == (4, 4, 4) and loc.rank == 4
    assert (loc.predict(x) == room[~train]).mean() >= 0.8
    assert loc.check(x) < 1e-12
    assert loc.orthogonality() < 1e-12


@pytest.mark.parametrize("d, r", [(0, 1), (1, 4), (2, 10), (3, 20)])
def test_localizer_costs(synthetic_dataset, d, r):
    """!
    @brief При p = (4, 4, 4) степень d даёт r = 1, 4, 10, 20 строк;
    число умножений = комнаты · (послойно + r); r уровня 1 на это не влияет.
    """
    z, room, _ = class_data(synthetic_dataset, 1)
    loc = RoomLocalizer(z, room, FnnConfig(rank=2, degree=d))
    assert loc.rank == r
    assert all(b.shape == (r, 64) for b in loc.bases)
    assert loc.cost() == len(loc.rooms) * loc.layered_per_room()
    assert loc.layered_per_room() == loc.kernels[0].project(np.zeros((1, 64)), r)[1] + r


def test_prepare_unit_length(synthetic_dataset):
    """!
    @brief Вход уровня 2 — единичной длины, хвост после WAP класса нулевой.
    """
    z, room, _ = class_data(synthetic_dataset, 10)
    loc = RoomLocalizer(z, room, FnnConfig())
    x = loc.prepare(z)
    assert np.allclose(np.linalg.norm(x, axis=1), 1.0)
    assert np.all(x[:, len(loc.columns):] == 0)


def test_split_by_user(seed):
    """!
    @brief В комнате с двумя и больше людьми ровно один человек целиком в
    проверке, комната с одним человеком — в обучении.
    """
    rng = np.random.default_rng(seed)
    room = np.repeat([1, 2, 3], 12)
    user = np.concatenate([np.repeat([1, 2, 3], 4), np.repeat([4, 5], 6), np.full(12, 6)])
    train = TrainTestSplit.by_user(room, user, rng)
    for r in (1, 2):
        test_users = set(user[(room == r) & ~train])
        assert len(test_users) == 1
        assert not test_users & set(user[(room == r) & train])
    assert train[room == 3].all()


def test_study_on_synthetic(synthetic_dataset, seed):
    """!
    @brief Эксперимент целиком: уровень 1 почти без ошибок, комната выше
    85 %, сквозная не выше уровня 1, вычисления точны.
    """
    rep = FnnStudy(synthetic_dataset, FnnConfig(seed=seed)).run()
    assert rep.n_test > 0 and rep.n_train > rep.n_test
    assert rep.level1_acc >= 0.98
    assert rep.room_acc >= 0.85
    assert rep.end_to_end_acc <= rep.level1_acc + 1e-12
    assert rep.median_error_m < 3.0
    assert rep.max_check_error < 1e-12
    assert rep.max_orth_error < 1e-12
    assert rep.rows_per_room == 4
    assert rep.direct_per_room == 4 * 64 + 4
    assert any("Комната при верном классе" in line for line in rep.log_lines)
    assert not any("max|" in line for line in rep.log_lines)


def test_study_is_reproducible(synthetic_dataset, seed):
    """!
    @brief Одно зерно — одинаковые результаты.
    """
    a = FnnStudy(synthetic_dataset, FnnConfig(seed=seed)).run()
    b = FnnStudy(synthetic_dataset, FnnConfig(seed=seed)).run()
    assert (a.room_acc, a.end_to_end_acc) == (b.room_acc, b.end_to_end_acc)


@pytest.mark.parametrize("base, selection, value, q", [
    (4, "d", 1, 4), (4, "t", 2, 8), (2, "d", 1, 7), (2, "t", 1, 1), (8, "d", 2, 6)])
def test_bases_and_selection(synthetic_dataset, seed, base, selection, value, q):
    """!
    @brief Основание p и отбор строк: число строк q, точность вычислений,
    сквозная доля не выше уровня 1.
    """
    rep = FnnStudy(synthetic_dataset, FnnConfig(seed=seed, base=base, selection=selection,
                                                degree=value)).run()
    assert rep.rows_per_room == q
    assert rep.max_check_error < 1e-12
    assert rep.max_orth_error < 1e-12
    assert rep.end_to_end_acc <= rep.level1_acc + 1e-12


def test_study_rejects_bad_degree(synthetic_dataset):
    """!
    @brief Недопустимые d, t, p — понятная ошибка.
    """
    with pytest.raises(ValueError):
        FnnStudy(synthetic_dataset, FnnConfig(degree=-1)).run()
    with pytest.raises(ValueError):
        FnnStudy(synthetic_dataset, FnnConfig(selection="t", degree=0)).run()
    with pytest.raises(ValueError):
        FnnStudy(synthetic_dataset, FnnConfig(base=1)).run()


def test_study_requires_spaceid(synthetic_dataset):
    """!
    @brief Без SPACEID — понятная ошибка.
    """
    synthetic_dataset.df = synthetic_dataset.df.drop(columns=["SPACEID"])
    with pytest.raises(ValueError):
        FnnStudy(synthetic_dataset, FnnConfig()).run()
