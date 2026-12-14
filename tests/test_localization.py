# -*- coding: utf-8 -*-
"""!
@file test_localization.py
@brief Уровень 2 и эксперимент целиком на синтетических данных формата UJIndoorLoc.
"""

import numpy as np
import pytest

from ujiapp.data import RssiNormalizer
from ujiapp.fnn_core import NORM_LEN, NORM_SUM
from ujiapp.fnn_research import (KERNELS, MEAN, METHODS, NN, SVD, FnnConfig, FnnStudy,
                                 RoomLocalizer, TrainTestSplit)


def class_data(ds, label):
    """!
    @brief RSSI в [0, 1], комната и USERID измерений одного класса.
    """
    m = ds.labels() == label
    z = RssiNormalizer().unit(ds.wap_matrix())[m]
    room = ds.df["SPACEID"].to_numpy()[m]
    user = ds.df["USERID"].to_numpy()[m]
    return z, room, user


@pytest.mark.parametrize("norm", [NORM_LEN, NORM_SUM])
def test_localizer_recognizes_rooms(synthetic_dataset, seed, norm):
    """!
    @brief На разделимых комнатах методы уровня 2 узнают комнату измерения
    другого человека не меньше чем в 80 % случаев. Точность ядер с суммой 1
    не проверяется: на таких данных она неустойчива и зависит от зерна
    (от 0,05 до 1); для них проверяется только точность вычислений.
    """
    z, room, user = class_data(synthetic_dataset, 0)
    train = TrainTestSplit.by_user(room, user, np.random.default_rng(seed))
    loc = RoomLocalizer(z[train], room[train], FnnConfig(degree=1, kernel_norm=norm))
    x = loc.prepare(z[~train])
    assert loc.p == (4, 4, 4)
    for name in METHODS:
        if name == KERNELS and norm == NORM_SUM:
            continue
        acc = (loc.predict(name, x) == room[~train]).mean()
        assert acc >= 0.8, (name, acc)
    assert loc.check(x) < 1e-12
    assert loc.orthogonality() < 1e-12


def test_localizer_degrees_and_costs(synthetic_dataset):
    """!
    @brief Число строк по методам, ограничение степени, число умножений.
    """
    z, room, _ = class_data(synthetic_dataset, 1)
    loc = RoomLocalizer(z, room, FnnConfig(degree=3))
    n_rooms = len(loc.rooms)
    assert loc.max_degree == 3 and loc.degree == 3
    assert [loc.rank(d) for d in range(4)] == [1, 4, 10, 20]
    assert loc.rank_used(KERNELS) == 20
    assert loc.rank_used(SVD) == 18
    assert loc.rank_used(MEAN) == 1
    assert loc.cost(MEAN) == n_rooms * 64
    assert loc.cost(NN) == loc.x_train.size
    assert loc.cost(KERNELS) == n_rooms * loc.kernels[0].layered_multiplications(3)
    assert loc.cost(SVD) == n_rooms * (18 * 64 + 18)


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
    @brief Деление по людям: в комнате с двумя и больше людьми ровно один
    человек целиком в проверке, комната с одним человеком — в обучении.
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


def test_split_random(seed):
    """!
    @brief Случайное деление: в каждой комнате около 70 % в обучении.
    """
    room = np.repeat([1, 2], [10, 3])
    train = TrainTestSplit.random(room, 0.7, np.random.default_rng(seed))
    assert train[room == 1].sum() == 7
    assert train[room == 2].sum() == 2


@pytest.mark.parametrize("split", ["user", "random"])
def test_study_on_synthetic(synthetic_dataset, seed, split):
    """!
    @brief Эксперимент целиком: уровень 1 почти без ошибок, все методы
    уровня 2 выше 85 %, проверки точности вычислений, таблица степеней.
    """
    rep = FnnStudy(synthetic_dataset, FnnConfig(split=split, seed=seed)).run()
    assert rep.n_test > 0 and rep.n_train > rep.n_test
    assert rep.level1_acc >= 0.98
    assert [m.name for m in rep.methods] == list(METHODS)
    for m in rep.methods:
        assert m.acc_given_class >= 0.85, m
        assert m.acc_end_to_end <= rep.level1_acc + 1e-12
        assert m.median_error_m < 3.0
    assert rep.max_check_error < 1e-12
    assert rep.max_orth_error < 1e-12
    assert [r.degree for r in rep.degrees] == [0, 1, 2, 3]
    assert rep.system is not None
    assert any("Проверка: H·Hᵀ = I" in line for line in rep.log_lines)


def test_study_is_reproducible(synthetic_dataset, seed):
    """!
    @brief Одно зерно — одинаковые результаты.
    """
    a = FnnStudy(synthetic_dataset, FnnConfig(seed=seed)).run()
    b = FnnStudy(synthetic_dataset, FnnConfig(seed=seed)).run()
    assert [(m.acc_given_class, m.acc_end_to_end) for m in a.methods] == \
           [(m.acc_given_class, m.acc_end_to_end) for m in b.methods]


def test_system_check(synthetic_dataset, seed):
    """!
    @brief Проверка одной записи: комната из классов уровня 1, ошибка —
    расстояние до центра найденной комнаты.
    """
    rep = FnnStudy(synthetic_dataset, FnnConfig(seed=seed)).run()
    s = rep.system
    c = s.classes[0]
    rows = s.test_rows(c)
    assert rows
    for method in s.methods:
        res = s.check(rows[0], method)
        assert res.true_class == c
        assert res.pred_room // 1000 == res.pred_class
        assert np.isclose(res.error_m, np.linalg.norm(res.est_xy - res.true_xy))
    assert s.room_centers(c).shape[1] == 2


def test_study_requires_spaceid(synthetic_dataset):
    """!
    @brief Без SPACEID — понятная ошибка.
    """
    synthetic_dataset.df = synthetic_dataset.df.drop(columns=["SPACEID"])
    with pytest.raises(ValueError):
        FnnStudy(synthetic_dataset, FnnConfig()).run()
