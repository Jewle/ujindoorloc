# -*- coding: utf-8 -*-
"""!
@file test_real_data.py
@brief Эксперимент на части реальной trainingData (два класса здания 0).

@details Пропускается, если нет data/trainingData.csv.
"""

import numpy as np
import pytest

from ujiapp.data import UjiDataset
from ujiapp.fnn_core import NORM_LEN, NORM_SUM
from ujiapp.fnn_research import KERNELS, FnnConfig, FnnStudy


@pytest.fixture
def subset(real_frame):
    """!
    @brief Записи классов 0/0 и 0/1.
    """
    return UjiDataset(real_frame[(real_frame.BUILDINGID == 0) & (real_frame.FLOOR <= 1)])


@pytest.mark.parametrize("norm", [NORM_LEN, NORM_SUM])
def test_real_subset(subset, seed, norm):
    """!
    @brief Вычисления точны (послойная проекция, ортогональность H), вход 256,
    степени 0…3, точности в допустимых пределах.
    """
    rep = FnnStudy(subset, FnnConfig(seed=seed, kernel_norm=norm)).run()
    assert rep.length == 256
    assert rep.max_check_error < 1e-10
    assert rep.max_orth_error < 1e-10
    assert rep.level1_acc > 0.8
    assert [r.rank for r in rep.degrees] == [1, 5, 15, 35]
    assert [r.layered for r in rep.degrees] == [341, 793, 1387, 2159]
    for m in rep.methods:
        assert 0.0 < m.acc_given_class < 1.0
        assert m.acc_end_to_end <= rep.level1_acc + 1e-12
        assert np.isfinite(m.median_error_m)
    kern = next(m for m in rep.methods if m.name == KERNELS)
    assert kern.rank == 5
    assert kern.multiplications == pytest.approx(
        sum(r * 793 for r in [54, 66]) / 2, rel=0.2)
