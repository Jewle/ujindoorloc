# -*- coding: utf-8 -*-
"""!
@file fnn_plots.py
@brief Графики окна «БНС»: общая точность и точность по классам.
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
        @brief Столбцы: класс (уровень 1), комната при истинном классе, класс и комната.
        @param fig Фигура.
        @param rep Отчёт.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        names = ["класс\n(уровень 1)", "комната при\nистинном классе",
                 "класс и комната\n(сквозная)"]
        vals = [100 * rep.level1_acc, 100 * rep.room_acc, 100 * rep.end_to_end_acc]
        bars = ax.bar(np.arange(3), vals, 0.5, color="tab:blue")
        for b in bars:
            ax.annotate(f"{b.get_height():.1f} %", (b.get_x() + b.get_width() / 2,
                                                     b.get_height()),
                        ha="center", va="bottom", fontsize=9)
        ax.set_xticks(np.arange(3), names, fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("точность, %")
        ax.set_title(f"r = {rep.cfg.rank}, d = {rep.cfg.degree}: {rep.n_test} отпечатков проверки, "
                     f"{rep.n_test_rooms} комнат; медиана ошибки {rep.median_error_m:.1f} м",
                     fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

    @staticmethod
    def per_class(fig: Figure, rep: FnnReport) -> None:
        """!
        @brief Точность по классам: уровень 1 и комната при истинном классе.
        @param fig Фигура.
        @param rep Отчёт.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        classes = sorted(rep.level1_per_class)
        x = np.arange(len(classes))
        ax.plot(x, [100 * rep.level1_per_class[c] for c in classes], "k--o", ms=4,
                label="класс, уровень 1 (SVD)")
        ax.plot(x, [100 * rep.room_per_class.get(c, np.nan) for c in classes], "-o", ms=4,
                label="комната при истинном классе (ядра)")
        ax.set_xticks(x, [f"{c // 10}/{c % 10}" for c in classes])
        ax.set_xlabel("класс: здание/этаж")
        ax.set_ylabel("точность, %")
        ax.set_ylim(0, 105)
        ax.set_title("Точность по классам")
        ax.legend(fontsize=8, loc="center right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
