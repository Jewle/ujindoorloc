# -*- coding: utf-8 -*-
"""!
@file test_real_data.py
@brief Эксперимент на части реальной trainingData (классы 0/0 и 0/1).

@details Пропускается, если нет data/trainingData.csv.
"""

import numpy as np
import pytest

from ujiapp.data import RssiNormalizer, UjiDataset
from ujiapp.fnn_core import FactorBases, MultiplicativeDecomposition
from ujiapp.fnn_research import FnnConfig, FnnStudy


@pytest.fixture
def subset(real_frame):
    """!
    @brief Записи классов 0/0 и 0/1.
    """
    return UjiDataset(real_frame[(real_frame.BUILDINGID == 0) & (real_frame.FLOOR <= 1)])


def test_real_subset(subset, seed):
    """!
    @brief Вход 256, при d = 1 (5 строк H) по слоям 793 умножения на комнату,
    прямо 1285;
    вычисления точны, точности в допустимых пределах.
    """
    rep = FnnStudy(subset, FnnConfig(seed=seed)).run()
    assert rep.length == 256
    assert rep.rows_per_room == 5
    assert rep.layered_per_room == 793 and rep.direct_per_room == 1285
    assert rep.max_check_error < 1e-10
    assert rep.max_orth_error < 1e-10
    assert rep.level1_acc > 0.8
    assert 0.0 < rep.room_acc < 1.0
    assert rep.end_to_end_acc <= rep.level1_acc + 1e-12
    assert np.isfinite(rep.median_error_m)
    assert rep.level2_mults == pytest.approx(793 * 60, rel=0.2)


def test_full_vectors_restored(real_frame):
    """!
    @brief Все отпечатки из 520 WAP восстанавливаются из сомножителей 8·5·13.
    """
    norm = RssiNormalizer()
    x = norm.normalize_rows(norm.unit(UjiDataset(real_frame).wap_matrix()))
    p = FactorBases.FULL_520
    assert x.shape[1] == 520
    err = 0.0
    for f in x:
        th, a = MultiplicativeDecomposition.decompose(f, p)
        err = max(err, np.abs(MultiplicativeDecomposition.compose(th, a, p) - f).max())
    assert err < 1e-14
