# -*- coding: utf-8 -*-
"""!
@file conftest.py
@brief Общие настройки тестов: путь к пакету ujiapp, зёрна генератора,
синтетический набор данных формата UJIndoorLoc.

@details Параметр командной строки --seeds задаёт зёрна через запятую
(по умолчанию 0,1,2); каждый тест с аргументом seed выполняется для
каждого зерна.
@code
python3 -m pytest tests --seeds 0,1,2,3,4
@endcode
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

## @brief Путь к реальной обучающей выборке.
TRAINING_CSV = os.path.join(ROOT, "data", "trainingData.csv")


def pytest_addoption(parser):
    """!
    @brief Параметр --seeds.
    @param parser Парсер pytest.
    """
    parser.addoption("--seeds", default="0,1,2",
                     help="зёрна генератора через запятую")


def pytest_generate_tests(metafunc):
    """!
    @brief Параметризует аргумент seed зёрнами из --seeds.
    @param metafunc Описание теста.
    """
    if "seed" in metafunc.fixturenames:
        seeds = [int(s) for s in metafunc.config.getoption("seeds").split(",") if s.strip()]
        metafunc.parametrize("seed", seeds)


def synthetic_frame(seed: int, classes=((0, 0), (0, 1), (1, 0), (1, 1)), rooms: int = 6,
                    users: int = 3, per_user: int = 6, aps: int = 40,
                    noise_db: float = 2.0, device_db: float = 1.0) -> pd.DataFrame:
    """!
    @brief Таблица формата UJIndoorLoc с комнатами на сетке.
    @details В каждом классе свои aps точек доступа, комнаты на расстоянии
    6 м друг от друга; RSSI = −30 − 25·lg(расстояние) + сдвиг устройства +
    шум, ниже −95 дБм — не детектируется (100).
    @param seed Зерно.
    @param classes Пары (BUILDINGID, FLOOR).
    @param rooms Комнат в классе.
    @param users Людей (устройств) на комнату.
    @param per_user Измерений одного человека в комнате.
    @param aps Точек доступа на класс.
    @param noise_db Шум измерения, дБ.
    @param device_db Разброс сдвига устройства, дБ.
    @return DataFrame.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for ci, (b, f) in enumerate(classes):
        ap_cols = rng.choice(520, aps, replace=False)
        ap_xy = rng.uniform(0, 40, (aps, 2))
        offs = rng.normal(0, device_db, users)
        for r in range(rooms):
            centre = np.array([5 + 6 * (r % 4), 5 + 6 * (r // 4)])
            for u in range(users):
                for _ in range(per_user):
                    pos = centre + rng.normal(0, 0.5, 2)
                    d = np.linalg.norm(ap_xy - pos, axis=1) + 1.0
                    s = -30 - 25 * np.log10(d) + offs[u] + rng.normal(0, noise_db, aps)
                    w = np.full(520, 100.0)
                    w[ap_cols] = np.where(s > -95, np.round(s), 100)
                    rows.append(list(w) + [pos[0] + 100 * b, pos[1], f, b, r + 1, 1,
                                           10 * ci + u + 1, 1, 0])
    cols = [f"WAP{i:03d}" for i in range(1, 521)] + [
        "LONGITUDE", "LATITUDE", "FLOOR", "BUILDINGID", "SPACEID", "RELATIVEPOSITION",
        "USERID", "PHONEID", "TIMESTAMP"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture
def synthetic_dataset(seed):
    """!
    @brief Синтетический UjiDataset для зерна seed.
    @param seed Зерно.
    @return UjiDataset.
    """
    from ujiapp.data import UjiDataset
    return UjiDataset(synthetic_frame(seed))


@pytest.fixture(scope="session")
def real_frame():
    """!
    @brief Реальная trainingData или пропуск теста, если файла нет.
    @return DataFrame.
    """
    if not os.path.exists(TRAINING_CSV):
        pytest.skip("нет data/trainingData.csv")
    return pd.read_csv(TRAINING_CSV)
