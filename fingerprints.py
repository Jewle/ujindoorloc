"""Отпечатки UJIIndoorLoc: чтение, выбор по классу и комнате, нормирование."""

import numpy as np
import pandas as pd

NOT_DETECTED = 100
RSSI_FLOOR = -105.0


class Fingerprints:
    """Таблица измерений. Класс — (здание, этаж), комната — SPACEID."""

    def __init__(self, table):
        self.table = table.reset_index(drop=True)
        self.wap = [c for c in table.columns if c.startswith("WAP")]

    @classmethod
    def load(cls, path):
        return cls(pd.read_csv(path))

    def classes(self):
        """Все пары (здание, этаж)."""
        t = self.table[["BUILDINGID", "FLOOR"]].drop_duplicates()
        return sorted((int(b), int(f)) for b, f in t.to_numpy())

    def rooms(self, building, floor):
        """Комнаты класса."""
        t = self.table
        t = t[(t.BUILDINGID == building) & (t.FLOOR == floor)]
        return sorted(int(r) for r in t.SPACEID.unique())

    def records(self, building, floor, room):
        """Номера строк таблицы с измерениями комнаты."""
        t = self.table
        t = t[(t.BUILDINGID == building) & (t.FLOOR == floor) & (t.SPACEID == room)]
        return [int(i) for i in t.index]

    def rssi(self, record):
        """Уровни RSSI измерения, 520 чисел."""
        return self.table.loc[record, self.wap].to_numpy(dtype=float)

    def vector(self, record):
        """Вектор измерения: уровни в [0, 1], норма 1."""
        s = self.rssi(record)
        s = np.where(s == NOT_DETECTED, RSSI_FLOOR, np.clip(s, RSSI_FLOOR, 0.0))
        z = (s - RSSI_FLOOR) / -RSSI_FLOOR
        norm = np.linalg.norm(z)
        return z / norm if norm > 0 else z
