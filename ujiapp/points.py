# -*- coding: utf-8 -*-
"""!
@file points.py
@brief Библиотека отображения точек этажа на карте.

@details FloorPointsPlotter рисует на фигуре matplotlib точки этажа:
цвет — число обнаруженных WAP, выделенная комната — красная рамка с подписью.
Каждой диаграмме рассеяния приписывается атрибут _df_idx с номерами строк,
чтобы по событию pick можно было узнать, какая точка нажата.
Подсчёт числа WAP и размер рамки берутся из math_core.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from . import config
from .data import UjiDataset
from .math_core import Geometry, RssiMath


@dataclass
class PointsScene:
    """!
    @brief Что нарисовать на карте этажа.
    """
    ## @brief Номера строк показываемых точек.
    shown: np.ndarray
    ## @brief Номера строк выделенной комнаты (пусто — нет выделения).
    room: np.ndarray
    ## @brief Заголовок осей.
    title: str
    ## @brief Подпись над рамкой комнаты (например "SpaceID 112").
    room_label: str = ""


class FloorPointsPlotter:
    """!
    @brief Рисует точки этажа и выделение комнаты.
    """

    def __init__(self, dataset: UjiDataset,
                 color_by_coverage: bool = config.COLOR_BY_COVERAGE):
        """!
        @brief Создаёт рисовальщик для датасета.
        @param dataset Датасет UJIndoorLoc.
        @param color_by_coverage Красить точки по числу обнаруженных WAP.
        """
        ## @brief Датасет.
        self.ds = dataset
        ## @brief Режим раскраски.
        self.color_by_coverage = color_by_coverage

    def draw(self, fig: Figure, scene: PointsScene):
        """!
        @brief Перерисовывает фигуру целиком.
        @details Очищает фигуру, создаёт одни оси, рисует точки (с цветовой
        шкалой «Обнаружено WAP в точке»), рамку комнаты, заголовок, подписи
        осей и сетку, затем вызывает tight_layout.
        @param fig Фигура matplotlib.
        @param scene Что рисовать.
        @return Созданные оси.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        shown = scene.shown
        if shown.size:
            x, y = self.ds.coords(shown)
            if self.color_by_coverage:
                cov = RssiMath.detected_counts(
                    self.ds.df.loc[shown, self.ds.wap_cols].to_numpy(), config.NOT_DETECTED)
                sc = ax.scatter(x, y, c=cov, cmap="viridis", s=28, picker=True,
                                pickradius=6, edgecolors="k", linewidths=0.3)
                cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
                cb.set_label("Обнаружено WAP в точке")
            else:
                sc = ax.scatter(x, y, s=28, picker=True, pickradius=6,
                                edgecolors="k", linewidths=0.3)
            sc._df_idx = shown
            ax.set_aspect("equal", adjustable="datalim")
            if scene.room.size:
                self.highlight_room(ax, scene.room, scene.room_label)

        ax.set_title(scene.title)
        ax.set_xlabel("LONGITUDE (UTM, м)")
        ax.set_ylabel("LATITUDE (UTM, м)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return ax

    def highlight_room(self, ax, room_idx: np.ndarray, label: str) -> None:
        """!
        @brief Красная рамка вокруг точек комнаты и подпись над ней.
        @param ax Оси matplotlib.
        @param room_idx Номера строк точек комнаты.
        @param label Текст подписи.
        """
        rx, ry = self.ds.coords(room_idx)
        x0, x1, y0, y1, px, py = Geometry.padded_bbox(rx, ry)
        rect = Rectangle((x0 - px, y0 - py), (x1 - x0) + 2 * px, (y1 - y0) + 2 * py,
                         fill=False, edgecolor="red", linewidth=1.8, zorder=5)
        ax.add_patch(rect)
        ax.annotate(label, xy=((x0 + x1) / 2, y1 + py),
                    ha="center", va="bottom", color="red",
                    fontsize=9, fontweight="bold", zorder=6,
                    annotation_clip=False,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec="red", alpha=0.9))

    @staticmethod
    def picked_row(event) -> Optional[int]:
        """!
        @brief Номер строки датасета по событию pick.
        @param event matplotlib PickEvent.
        @return Номер строки или None, если щелчок не по нашей точке.
        """
        df_idx_arr = getattr(event.artist, "_df_idx", None)
        if df_idx_arr is None or event.ind is None or len(event.ind) == 0:
            return None
        pos = int(event.ind[0])
        if pos >= len(df_idx_arr):
            return None
        return int(df_idx_arr[pos])
