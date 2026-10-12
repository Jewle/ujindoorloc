# -*- coding: utf-8 -*-
"""!
@file research_plots.py
@brief Графики результатов исследования (рисуются на переданных фигурах).

@details Первые четыре графика повторяют plot_results() исходного скрипта
svd_ujiindoorloc_full_vs_compact_2.py (те же подписи, маркеры, размеры), но
рисуются не в отдельных окнах plt.figure(), а на вкладках окна исследования.
Остальные графики добавлены для исследования по Фишеру и проверки USERID.
Каждый метод получает фигуру, очищает её и рисует один график.
"""

from typing import Callable, Dict, List

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from .research import ExperimentReport, RankResult


class ResearchPlotter:
    """!
    @brief Набор графиков для ExperimentReport.
    """

    ## @brief Названия вкладок в порядке показа.
    TITLES = ["Точность", "Распознавание", "Обучение", "Mmax",
              "Фишер: WAP", "Фишер: K x ранг", "Фишер: от K", "USERID",
              "Эталоны", "Все эталоны"]

    def plots(self) -> Dict[str, Callable[[Figure, ExperimentReport], None]]:
        """!
        @brief Соответствие «название вкладки -> метод рисования».
        @return Словарь в порядке TITLES.
        """
        funcs = [self.accuracy_vs_rank, self.recognition_vs_rank, self.train_time,
                 self.mmax_by_class, self.fisher_scores, self.fisher_grid,
                 self.fisher_vs_k, self.group_check, self.prototype_accuracy,
                 self.prototype_vectors]
        return dict(zip(self.TITLES, funcs))

    @staticmethod
    def _split(rows: List[RankResult]):
        """!
        @brief Разделяет строки на full и compact.
        @param rows Строки отчёта.
        @return (full, compact).
        """
        full = [r for r in rows if r.representation == "full-520"]
        compact = [r for r in rows if r.representation == "compact"]
        return full, compact

    @staticmethod
    def _empty(fig: Figure, text: str) -> None:
        """!
        @brief Пустой график с поясняющей надписью.
        @param fig Фигура.
        @param text Надпись.
        """
        ax = fig.add_subplot(111)
        ax.set_axis_off()
        ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)

    # ------------------- графики исходного скрипта -------------------------
    def _rank_lines(self, fig: Figure, report: ExperimentReport, value, ylabel, title):
        """!
        @brief Общая часть графиков «величина от ранга» для full и compact.
        @param fig Фигура.
        @param report Отчёт.
        @param value Функция RankResult -> число.
        @param ylabel Подпись оси Y.
        @param title Заголовок.
        """
        fig.clear()
        full, compact = self._split(report.rows)
        ax = fig.add_subplot(111)
        if full:
            ax.plot([r.rank for r in full], [value(r) for r in full], marker="o",
                    linewidth=2, label="Полные данные (520 признаков)")
        if compact:
            ax.plot([r.rank for r in compact], [value(r) for r in compact], marker="s",
                    linewidth=2, label="Обрезанные данные (Mmax)")
        ax.set_xlabel("Количество ортонормированных векторов в базисе")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()

    def accuracy_vs_rank(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief График 1: точность классификации от ранга SVD.
        @param fig Фигура.
        @param report Отчёт.
        """
        self._rank_lines(fig, report, lambda r: r.accuracy * 100,
                         "Точность классификации, %",
                         "Точность распознавания в зависимости от ранга SVD")

    def recognition_vs_rank(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief График 2: время распознавания валидации от ранга, мс.
        @param fig Фигура.
        @param report Отчёт.
        """
        self._rank_lines(fig, report, lambda r: r.recognition_time * 1000,
                         "Время распознавания, мс",
                         "Время распознавания в зависимости от ранга SVD")

    def train_time(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief График 3: время построения 13 SVD-базисов (по столбцу на представление).
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        full, compact = self._split(report.rows)
        if not (full or compact):
            self._empty(fig, "Нет результатов")
            return
        ax = fig.add_subplot(111)
        names, values = [], []
        if full:
            names.append("Полные данные\n(520 признаков)")
            values.append(full[0].train_time)
        if compact:
            names.append("Обрезанные данные\n(Mmax)")
            values.append(compact[0].train_time)
        x = np.arange(len(names))
        ax.bar(x, values, width=0.55)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Время обучения 13 SVD, с")
        ax.set_title("Время построения ортонормированных базисов")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()

    def mmax_by_class(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief График 4: Mmax (максимум обнаруженных AP) для каждого класса.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        if not report.mmax_by_class:
            self._empty(fig, "Нет данных compact")
            return
        ax = fig.add_subplot(111)
        classes = report.classes
        x = np.arange(len(classes))
        mvals = [report.mmax_by_class[int(c)] for c in classes]
        bars = ax.bar(x, mvals, width=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(c)) for c in classes])
        ax.set_xlabel("Класс (BUILDINGID × 10 + FLOOR)")
        ax.set_ylabel("Mmax, количество обнаруженных точек доступа")
        ax.set_title("Максимальное число обнаруженных точек доступа по классам")
        ax.grid(True, axis="y", alpha=0.3)
        for bar, value in zip(bars, mvals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                    str(value), ha="center", va="bottom")
        fig.tight_layout()

    # ------------------- Фишер --------------------------------------------
    def fisher_scores(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Оценки Фишера всех WAP по убыванию, с отметками выбранных K.
        @details По оси X — место WAP в рейтинге, по Y — оценка F = B/W.
        Вертикальные пунктиры — исследованные размеры K: всё левее пунктира
        входит в подмножество.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        fr = report.fisher
        if fr is None:
            self._empty(fig, "Исследование по Фишеру отключено")
            return
        ax = fig.add_subplot(111)
        s = np.sort(fr.scores)[::-1]
        ax.plot(np.arange(1, s.size + 1), s, linewidth=2)
        for k in fr.sizes:
            ax.axvline(k, color="0.5", linestyle="--", linewidth=0.8)
            ax.text(k, s.max(), f" K={k}", rotation=90, va="top", ha="right",
                    fontsize=8, color="0.3")
        ax.set_xlabel("Место WAP в рейтинге Фишера")
        ax.set_ylabel("Оценка Фишера F = B / W")
        ax.set_title("Критерий Фишера для каждого WAP (по убыванию)")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

    def fisher_grid(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Тепловая карта точности: строки — K, столбцы — ранг.
        @details Пустые (серые) ячейки — ранг больше, чем позволяет K или
        размер класса. В каждой ячейке подписана точность, %.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        fr = report.fisher
        if fr is None:
            self._empty(fig, "Исследование по Фишеру отключено")
            return
        ax = fig.add_subplot(111)
        data = np.ma.masked_invalid(fr.accuracy * 100)
        cmap = matplotlib.colormaps["viridis"].copy()
        cmap.set_bad("#e6e6e6")
        im = ax.imshow(data, aspect="auto", cmap=cmap, interpolation="nearest")
        cb = fig.colorbar(im, ax=ax)
        cb.set_label("Точность, %")
        ax.set_xticks(np.arange(len(fr.ranks)))
        ax.set_xticklabels([str(r) for r in fr.ranks])
        ax.set_yticks(np.arange(len(fr.sizes)))
        ax.set_yticklabels([str(k) for k in fr.sizes])
        ax.set_xlabel("Ранг SVD (векторов в базисе)")
        ax.set_ylabel("K лучших WAP по Фишеру")
        ax.set_title("Точность распознавания: K WAP x ранг")
        lo, hi = np.nanmin(fr.accuracy * 100), np.nanmax(fr.accuracy * 100)
        mid = (lo + hi) / 2
        for i in range(len(fr.sizes)):
            for j in range(len(fr.ranks)):
                v = fr.accuracy[i, j] * 100
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                            color="black" if v > mid else "white")
        fig.tight_layout()

    def fisher_vs_k(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Лучшая точность и время распознавания в зависимости от K.
        @details Два графика друг под другом с общей осью X (без второй оси Y):
        сверху лучшая по рангам точность для каждого K и горизонталь —
        лучший результат full-520; снизу время распознавания при этом ранге.
        Подпись у точки — ранг, давший лучший результат.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        fr = report.fisher
        if fr is None:
            self._empty(fig, "Исследование по Фишеру отключено")
            return
        ax1 = fig.add_subplot(211)
        ax2 = fig.add_subplot(212, sharex=ax1)
        best_acc, best_rank, best_time = [], [], []
        for i in range(len(fr.sizes)):
            row = fr.accuracy[i]
            if np.all(np.isnan(row)):
                best_acc.append(np.nan); best_rank.append(None); best_time.append(np.nan)
                continue
            j = int(np.nanargmax(row))
            best_acc.append(row[j] * 100)
            best_rank.append(fr.ranks[j])
            best_time.append(fr.recognition[i, j] * 1000)
        ax1.plot(fr.sizes, best_acc, marker="o", linewidth=2, label="Отбор по Фишеру")
        full, _ = self._split(report.rows)
        if full:
            bf = max(full, key=lambda r: r.accuracy)
            ax1.axhline(bf.accuracy * 100, color="0.4", linestyle="--", linewidth=1,
                        label=f"Полные 520, лучший ранг {bf.rank}")
        for k, a, r in zip(fr.sizes, best_acc, best_rank):
            if r is not None:
                ax1.annotate(f"r={r}", (k, a), textcoords="offset points",
                             xytext=(0, 6), ha="center", fontsize=8)
        ax1.margins(y=0.15)
        ax1.set_ylabel("Лучшая точность, %")
        ax1.set_title("Отбор WAP по Фишеру: точность и время от числа WAP")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="lower right")
        ax1.tick_params(labelbottom=False)
        ax2.plot(fr.sizes, best_time, marker="s", linewidth=2)
        ax2.set_xlabel("K лучших WAP по Фишеру")
        ax2.set_ylabel("Время распознавания, мс")
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()

    def group_check(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Точность на каждом фолде проверки по USERID.
        @details Группы столбцов — фолды, внутри — представления; справа
        средняя точность.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        checks = report.group_checks
        if not checks:
            self._empty(fig, "Проверка по USERID не выполнялась")
            return
        ax = fig.add_subplot(111)
        n_folds = max(len(c.accuracies) for c in checks)
        labels = [f"фолд {i}" for i in range(n_folds)] + ["среднее"]
        x = np.arange(len(labels))
        width = 0.8 / len(checks)
        names = {"full-520": "Полные данные (520 признаков)",
                 "compact": "Обрезанные данные (Mmax)"}
        for i, c in enumerate(checks):
            vals = [a * 100 for a in c.accuracies] + [c.mean * 100]
            bars = ax.bar(x - 0.4 + width * (i + 0.5), vals, width=width * 0.92,
                          label=f"{names.get(c.representation, c.representation)}, "
                                f"rank={c.rank}")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Точность, %")
        ax.set_title("Обобщение на новых пользователей (USERID отложены)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.margins(y=0.1)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2,
                  frameon=False)
        fig.tight_layout()

    # ------------------- эталоны ------------------------------------------
    def prototype_accuracy(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Точность распознавания по эталонам для каждого класса.
        @details Два столбика на класс: скалярное произведение с эталоном и
        косинус (эталон единичной длины). Пунктиры — общая точность каждого
        варианта, серая линия — лучший full-520 SVD для сравнения. Классы без
        валидационных отпечатков пропущены.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        pr = report.prototypes
        if pr is None:
            self._empty(fig, "Исследование эталонов отключено")
            return
        ax = fig.add_subplot(111)
        x = np.arange(len(pr.classes))
        w = 0.4
        dot = np.nan_to_num(pr.dot_per_class * 100)
        cos = np.nan_to_num(pr.cosine_per_class * 100)
        b1 = ax.bar(x - w / 2, dot, width=w * 0.92, color="C0",
                    label=f"скалярное произведение, всего {pr.dot.accuracy * 100:.2f}%")
        b2 = ax.bar(x + w / 2, cos, width=w * 0.92, color="C1",
                    label=f"косинус, всего {pr.cosine.accuracy * 100:.2f}%")
        ax.axhline(pr.dot.accuracy * 100, color="C0", linestyle="--", linewidth=1)
        ax.axhline(pr.cosine.accuracy * 100, color="C1", linestyle="--", linewidth=1)
        full, _ = self._split(report.rows)
        if full:
            bf = max(full, key=lambda r: r.accuracy)
            ax.axhline(bf.accuracy * 100, color="0.4", linestyle=":", linewidth=1.2,
                       label=f"SVD full-520, rank={bf.rank}: {bf.accuracy * 100:.2f}%")
        for bars, vals in ((b1, pr.dot_per_class), (b2, pr.cosine_per_class)):
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5,
                            f"{v * 100:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(c)}\n({n})" for c, n in zip(pr.classes, pr.val_counts)],
                           fontsize=8)
        ax.set_xlabel("Класс (BUILDINGID × 10 + FLOOR), в скобках — отпечатков в валидации")
        ax.set_ylabel("Точность, %")
        ax.set_ylim(0, 112)
        ax.set_title("Распознавание по эталонам классов")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
                  frameon=False, fontsize=8)
        fig.tight_layout()

    def prototype_vectors(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Все 13 эталонов одной картой: строка — класс, столбец — WAP.
        @details Цвет — значение эталона (средний нормированный RSSI);
        серым показаны WAP, не видимые в классе (значение 0).
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        pr = report.prototypes
        if pr is None:
            self._empty(fig, "Исследование эталонов отключено")
            return
        ax = fig.add_subplot(111)
        cmap = matplotlib.colormaps["viridis"].copy()
        cmap.set_bad("#e6e6e6")
        data = np.ma.masked_less_equal(pr.prototypes, 0.0)
        im = ax.imshow(data, aspect="auto", interpolation="nearest", cmap=cmap,
                       extent=(0.5, pr.prototypes.shape[1] + 0.5, len(pr.classes) - 0.5, -0.5))
        cb = fig.colorbar(im, ax=ax)
        cb.set_label("нормированный RSSI (серый — WAP не виден)")
        ax.set_yticks(np.arange(len(pr.classes)))
        ax.set_yticklabels([str(int(c)) for c in pr.classes])
        ax.set_xlabel("WAP (1..520)")
        ax.set_ylabel("Класс")
        ax.set_title("Эталоны всех классов (средние нормированные векторы)")
        fig.tight_layout()
