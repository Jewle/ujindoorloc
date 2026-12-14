# -*- coding: utf-8 -*-
"""!
@file fnn_plots.py
@brief Графики окна «БНС» (точность методов, степень d, по классам) и
плоскость окна «Проверка отпечатка».
"""

from typing import Callable, Dict, Tuple

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .fnn_research import NN, CheckResult, FnnReport


class FnnPlotter:
    """!
    @brief Рисует графики по FnnReport на готовых фигурах matplotlib.
    """

    ## @brief Названия вкладок по порядку.
    TITLES = ("Точность", "Степень d", "По классам")

    def plots(self) -> Dict[str, Callable[[Figure, FnnReport], None]]:
        """!
        @brief Функции рисования по названию вкладки.
        @return Словарь «название -> функция(fig, report)».
        """
        return dict(zip(self.TITLES, (self.accuracy, self.degrees, self.per_class)))

    @staticmethod
    def accuracy(fig: Figure, rep: FnnReport) -> None:
        """!
        @brief Столбцы: точность комнаты при истинном классе и сквозная, по методам.
        @param fig Фигура.
        @param rep Отчёт.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        x = np.arange(len(rep.methods))
        given = [100 * v.acc_given_class for v in rep.methods]
        e2e = [100 * v.acc_end_to_end for v in rep.methods]
        b1 = ax.bar(x - 0.2, given, 0.4, label="A_кл: комната при истинном классе")
        b2 = ax.bar(x + 0.2, e2e, 0.4, label="A_скв: класс по SVD и комната")
        for bars in (b1, b2):
            for b in bars:
                ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2,
                                                       b.get_height()),
                            ha="center", va="bottom", fontsize=8)
        ax.axhline(100 * rep.level1_acc, color="0.4", ls="--", lw=1,
                   label=f"уровень 1, класс: {100 * rep.level1_acc:.1f} %")
        ticks = [v.name if v.name == NN else f"{v.name}\nr = {v.rank}, {v.multiplications:.0f} умн."
                 for v in rep.methods]
        ax.set_xticks(x, ticks, fontsize=8)
        ax.set_ylim(0, 105)
        ax.set_ylabel("точность, %")
        ax.set_title(f"Комната внутри класса: {rep.n_test_rooms} комнат в проверке, "
                     f"{rep.n_test} отпечатков")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

    @staticmethod
    def degrees(fig: Figure, rep: FnnReport) -> None:
        """!
        @brief Точность строк H и SVD комнаты по степени d и число умножений на комнату.
        @param fig Фигура.
        @param rep Отчёт.
        """
        fig.clear()
        rows = rep.degrees
        if not rows:
            return
        ax1 = fig.add_subplot(121)
        d = [row.degree for row in rows]
        labels = [f"d = {row.degree}\nr = {row.rank}" for row in rows]
        ax1.plot(d, [100 * row.acc_kernels for row in rows], "-o", label="строки H (ядра)")
        ax1.plot(d, [100 * row.acc_svd for row in rows], "-s", label="SVD комнаты")
        ax1.set_xticks(d, labels, fontsize=8)
        ax1.set_ylim(0, max(5.0, 1.3 * max(100 * max(r.acc_kernels, r.acc_svd) for r in rows)))
        ax1.set_ylabel("A_кл, %")
        ax1.set_title("Точность при истинном классе", fontsize=10)
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.3)
        ax2 = fig.add_subplot(122)
        x = np.arange(len(rows))
        ax2.bar(x - 0.2, [row.layered for row in rows], 0.4, label="послойно (БНС)")
        ax2.bar(x + 0.2, [row.direct for row in rows], 0.4, label="прямо: r·N + r")
        for i, row in enumerate(rows):
            ax2.annotate(str(row.layered), (i - 0.2, row.layered), ha="center",
                         va="bottom", fontsize=8)
            ax2.annotate(str(row.direct), (i + 0.2, row.direct), ha="center",
                         va="bottom", fontsize=8)
        ax2.set_xticks(x, labels, fontsize=8)
        ax2.set_ylabel("умножений на одну комнату")
        ax2.set_title("Стоимость проекции на строки H", fontsize=10)
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()

    @staticmethod
    def per_class(fig: Figure, rep: FnnReport) -> None:
        """!
        @brief Точность по классам: уровень 1 и методы уровня 2 при верном классе.
        @param fig Фигура.
        @param rep Отчёт.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        classes = sorted(rep.level1_per_class)
        x = np.arange(len(classes))
        ax.plot(x, [100 * rep.level1_per_class[c] for c in classes], "k--o", ms=4,
                label="уровень 1 (класс, SVD)")
        for v in rep.methods:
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
              label: int, centers: np.ndarray) -> None:
        """!
        @brief Плоскость класса с центрами его комнат.
        @param fig Фигура.
        @param extent Границы координат класса, м.
        @param label Метка класса.
        @param centers Центры комнат класса (R x 2), м.
        """
        ax = cls._axes(fig, extent, f"Класс {label // 10}/{label % 10}")
        ax.plot(centers[:, 0], centers[:, 1], ".", color="0.6", ms=5,
                label="центры комнат класса")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()

    @classmethod
    def result(cls, fig: Figure, extent: Tuple[float, float, float, float],
               res: CheckResult, centers: np.ndarray) -> None:
        """!
        @brief Центры комнат (серые), истинная точка (зелёная), оценка (красная)
        и отрезок ошибки.
        @param fig Фигура.
        @param extent Границы координат класса, м.
        @param res Итог проверки.
        @param centers Центры комнат класса уровня 1 (R x 2), м.
        """
        c = res.true_class
        pts = np.vstack([res.true_xy, res.est_xy])
        extent = (min(extent[0], pts[:, 0].min()), max(extent[1], pts[:, 0].max()),
                  min(extent[2], pts[:, 1].min()), max(extent[3], pts[:, 1].max()))
        ax = cls._axes(fig, extent, f"Класс {c // 10}/{c % 10}, запись {res.row}: "
                                    f"ошибка {res.error_m:.1f} м")
        ax.plot(centers[:, 0], centers[:, 1], ".", color="0.6", ms=5,
                label="центры комнат класса")
        (tx, ty), (ex, ey) = res.true_xy, res.est_xy
        ax.plot([tx, ex], [ty, ey], "-", color="0.3", lw=1.5,
                label=f"ошибка {res.error_m:.1f} м")
        ax.plot(tx, ty, "o", color="green", ms=9, label="истинная точка")
        ax.plot(ex, ey, "o", color="red", ms=9, label="оценка: центр выбранной комнаты")
        ax.annotate(f"{res.error_m:.1f} м", ((tx + ex) / 2, (ty + ey) / 2),
                    textcoords="offset points", xytext=(6, 6), fontsize=9)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
