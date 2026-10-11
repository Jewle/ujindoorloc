# -*- coding: utf-8 -*-
"""!
@file detail_controller.py
@brief Контроллер окна вектора RSSI одной точки.
"""

import tkinter as tk
from typing import List, Tuple

import numpy as np

from .. import config
from ..data import UjiDataset
from ..math_core import RssiMath
from ..views.detail_view import DetailView


class DetailController:
    """!
    @brief Готовит данные точки для DetailView и обрабатывает флажок.

    @details Модели у окна нет: оно показывает одну неизменную строку
    датасета, поэтому контроллер берёт данные прямо из UjiDataset.
    """

    def __init__(self, ds: UjiDataset, df_idx: int, view: DetailView, vals: np.ndarray):
        """!
        @brief Связывает окно и данные точки.
        @param ds Датасет.
        @param df_idx Номер строки.
        @param view Окно.
        @param vals RSSI точки (520 целых).
        """
        ## @brief Датасет.
        self.ds = ds
        ## @brief Окно.
        self.view = view
        ## @brief RSSI точки.
        self.vals = vals
        view.bind_toggle(self.fill)
        self.fill()

    @staticmethod
    def meta_of(ds: UjiDataset, row) -> List[Tuple[str, object]]:
        """!
        @brief Пары «поле: значение» для шапки окна.
        @param ds Датасет.
        @param row Строка таблицы (pandas.Series).
        @return Список пар: координаты, этаж, здание и доступные OPTIONAL_META.
        """
        c = ds.cols
        meta = [
            ("LONGITUDE", f"{row[c.lon]:.2f} м"),
            ("LATITUDE",  f"{row[c.lat]:.2f} м"),
            ("FLOOR",     int(row[c.floor])),
            ("BUILDINGID", int(row[c.bld])),
        ]
        for opt in config.OPTIONAL_META:
            col = ds.meta_column(opt)
            if col is not None:
                val = row[col]
                if opt == "RELATIVEPOSITION":
                    val = {1: "1 (внутри)", 2: "2 (у двери)", 0: "0 (н/д)"}.get(int(val), val)
                meta.append((opt, val))
        return meta

    @classmethod
    def open(cls, ds: UjiDataset, df_idx: int, master: tk.Misc) -> "DetailController":
        """!
        @brief Открывает окно для строки df_idx.
        @param ds Датасет.
        @param df_idx Номер строки.
        @param master Родительское окно.
        @return Контроллер.
        """
        row = ds.row(df_idx)
        vals = row[ds.wap_cols].to_numpy(dtype=np.int64)
        n_det = int((vals != config.NOT_DETECTED).sum())
        view = DetailView(master, df_idx, len(ds.wap_cols), cls.meta_of(ds, row), n_det)
        return cls(ds, df_idx, view, vals)

    def fill(self) -> None:
        """!
        @brief Перезаполняет таблицу с учётом флажка «только обнаруженные».
        """
        order = RssiMath.detected_order(self.vals, config.NOT_DETECTED,
                                        include_missing=not self.view.only_det.get())
        items = []
        for j in order:
            v = int(self.vals[j])
            det = v != config.NOT_DETECTED
            items.append((self.ds.wap_cols[j], v if det else "—", det))
        self.view.fill(items)
