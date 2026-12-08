# -*- coding: utf-8 -*-
"""!
@file fnn_plots.py
@brief Графики окна «БНС»: точность вариантов, точность по классам, зоны этажей.
"""

from typing import Callable, Dict

import numpy as np
from matplotlib.figure import Figure

from .fnn_research import FnnReport


class FnnPlotter:
    """!
    @brief Рисует графики по FnnReport на готовых фигурах matplotlib.
    """

    ## @brief Названия вкладок по порядку.
    TITLES = ("Точность", "По классам", "Зоны")

    def plots(self) -> Dict[str, Callable[[Figure, FnnReport], None]]:
        """!
        @brief Функции рисования по названию вкладки.
        @return Словарь «название -> функция(fig, report)».
        """
        return dict(zip(self.TITLES, (self.accuracy, self.per_class, self.zones)))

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

    @staticmethod
    def zones(fig: Figure, rep: FnnReport) -> None:
        """!
        @brief Центры комнат каждого класса, цвет — номер зоны.
        @param fig Фигура.
        @param rep Отчёт.
        """
        fig.clear()
        items = rep.class_zones
        cols = 5
        rows = int(np.ceil(len(items) / cols))
        for i, cz in enumerate(items):
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.scatter(cz.centers[:, 0], cz.centers[:, 1], c=cz.zones % 20,
                       cmap="tab20", vmin=0, vmax=19, s=12)
            ax.set_title(f"{cz.label // 10}/{cz.label % 10}: "
                         f"{len(cz.zones)} комн., {cz.zones.max() + 1} зон", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal", adjustable="datalim")
        fig.suptitle("Зоны: центры комнат, цвет — зона", fontsize=10)
        fig.tight_layout()
