# -*- coding: utf-8 -*-
"""!
@file fnn_plots.py
@brief Графики окна «БНС» (точность вариантов, по классам) и плоскость
окна «Проверка отпечатка».
"""

from typing import Callable, Dict, Tuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .fnn_research import CheckResult, FnnReport


class FnnPlotter:
    """!
    @brief Рисует графики по FnnReport на готовых фигурах matplotlib.
    """

    ## @brief Названия вкладок по порядку.
    TITLES = ("Точность", "По классам")

    def plots(self) -> Dict[str, Callable[[Figure, FnnReport], None]]:
        """!
        @brief Функции рисования по названию вкладки.
        @return Словарь «название -> функция(fig, report)».
        """
        return dict(zip(self.TITLES, (self.accuracy, self.per_class)))

    @staticmethod
    def accuracy(fig: Figure, rep: FnnReport) -> None:
        """!
        @brief Столбцы: точность зоны при верном классе и сквозная, по вариантам.
        @param fig Фигура.
        @param rep Отчёт.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        names = [v.name for v in rep.variants]
        x = np.arange(len(names))
        given = [100 * v.acc_given_class for v in rep.variants]
        e2e = [100 * v.acc_end_to_end for v in rep.variants]
        b1 = ax.bar(x - 0.2, given, 0.4, label="A_кл: зона при истинном классе")
        b2 = ax.bar(x + 0.2, e2e, 0.4, label="A_скв: класс по SVD и зона")
        for bars in (b1, b2):
            for b in bars:
                ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2,
                                                       b.get_height()),
                            ha="center", va="bottom", fontsize=8)
        ax.axhline(100 * rep.level1_acc, color="0.4", ls="--", lw=1,
                   label=f"уровень 1, класс: {100 * rep.level1_acc:.1f} %")
        ax.set_xticks(x, [f"{v.name}\n{v.multiplications:.0f} умн." for v in rep.variants],
                      fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_ylabel("точность, %")
        ax.set_title(f"Зона из {rep.cfg.rooms_per_zone} комн.: {rep.n_zones} зон, "
                     f"радиус зоны ≈ {rep.zone_radius_m:.1f} м")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

    @staticmethod
    def per_class(fig: Figure, rep: FnnReport) -> None:
        """!
        @brief Точность по классам: уровень 1 и варианты уровня 2 при верном классе.
        @param fig Фигура.
        @param rep Отчёт.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        classes = sorted(rep.level1_per_class)
        x = np.arange(len(classes))
        ax.plot(x, [100 * rep.level1_per_class[c] for c in classes], "k--o", ms=4,
                label="уровень 1 (класс, SVD)")
        for v in rep.variants:
            ax.plot(x, [100 * v.per_class.get(c, np.nan) for c in classes], "-o", ms=4,
                    label=v.name)
        ax.set_xticks(x, [f"{c // 10}/{c % 10}" for c in classes])
        ax.set_xlabel("класс: здание/этаж")
        ax.set_ylabel("точность, %")
        ax.set_ylim(0, 105)
        ax.set_title("Точность по классам (уровень 2 — A_кл)")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(alpha=0.3)
        fig.tight_layout()


class FnnCheckPlotter:
    """!
    @brief Плоскость XY окна «Проверка отпечатка»: истинная точка, оценка и ошибка.
    """

    ## @brief Доля запаса по краям области класса.
    MARGIN = 0.05

    @classmethod
    def _axes(cls, fig: Figure, extent: Tuple[float, float, float, float],
              title: str) -> Axes:
        """!
        @brief Пустая плоскость в координатах UJIndoorLoc.
        @param fig Фигура.
        @param extent (x_min, x_max, y_min, y_max) измерений класса, м.
        @param title Заголовок.
        @return Оси.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        x0, x1, y0, y1 = extent
        dx = max(x1 - x0, 1.0) * cls.MARGIN
        dy = max(y1 - y0, 1.0) * cls.MARGIN
        ax.set_xlim(x0 - dx, x1 + dx)
        ax.set_ylim(y0 - dy, y1 + dy)
        ax.set_aspect("equal", adjustable="box")
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.set_xlabel("LONGITUDE, м")
        ax.set_ylabel("LATITUDE, м")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        return ax

    @classmethod
    def empty(cls, fig: Figure, extent: Tuple[float, float, float, float],
              label: int) -> None:
        """!
        @brief Пустая плоскость класса.
        @param fig Фигура.
        @param extent Границы координат класса, м.
        @param label Метка класса.
        """
        cls._axes(fig, extent, f"Класс {label // 10}/{label % 10}")
        fig.tight_layout()

    @classmethod
    def result(cls, fig: Figure, extent: Tuple[float, float, float, float],
               res: CheckResult) -> None:
        """!
        @brief Истинная точка (зелёная), оценка (красная) и отрезок ошибки.
        @param fig Фигура.
        @param extent Границы координат класса, м.
        @param res Итог проверки.
        """
        c = res.true_class
        pts = np.vstack([res.true_xy, res.est_xy])
        extent = (min(extent[0], pts[:, 0].min()), max(extent[1], pts[:, 0].max()),
                  min(extent[2], pts[:, 1].min()), max(extent[3], pts[:, 1].max()))
        ax = cls._axes(fig, extent, f"Класс {c // 10}/{c % 10}, запись {res.row}: "
                                    f"ошибка {res.error_m:.1f} м")
        (tx, ty), (ex, ey) = res.true_xy, res.est_xy
        ax.plot([tx, ex], [ty, ey], "-", color="0.3", lw=1.5,
                label=f"ошибка {res.error_m:.1f} м")
        ax.plot(tx, ty, "o", color="green", ms=9, label="истинная точка")
        ax.plot(ex, ey, "o", color="red", ms=9, label="оценка: центр выбранной зоны")
        ax.annotate(f"{res.error_m:.1f} м", ((tx + ex) / 2, (ty + ey) / 2),
                    textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
