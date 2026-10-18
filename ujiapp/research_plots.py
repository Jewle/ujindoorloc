# -*- coding: utf-8 -*-
"""!
@file research_plots.py
@brief Графики результатов исследования (рисуются на переданных фигурах).

@details Каждый метод получает фигуру, очищает её и рисует один график
по ExperimentReport. Графики отбора точек доступа строятся по сетке M x r
из research.ApSelectionStudy, графики эталонов — по research.PrototypeStudy.
"""

from typing import Callable, Dict

import matplotlib
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .research import ExperimentReport


class ResearchPlotter:
    """!
    @brief Набор графиков для ExperimentReport.
    """

    ## @brief Названия вкладок в порядке показа.
    TITLES = ["Точность от r", "Лучшая от M", "Сетка M x r", "Время", "Фишер",
              "Допуск", "Диагностика", "Эталоны", "Все эталоны"]

    def plots(self) -> Dict[str, Callable[[Figure, ExperimentReport], None]]:
        """!
        @brief Соответствие «название вкладки -> метод рисования».
        @return Словарь в порядке TITLES.
        """
        funcs = [self.accuracy_vs_rank, self.best_vs_m, self.grid, self.cost_vs_m,
                 self.fisher_scores, self.tolerance, self.degeneracy,
                 self.prototype_accuracy, self.prototype_vectors]
        return dict(zip(self.TITLES, funcs))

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

    # ------------------- отбор точек доступа ------------------------------
    def accuracy_vs_rank(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Точность от ранга r, по линии на каждую размерность M.
        @details Цвет линии — от светлого (малая M) к тёмному (большая M),
        полная матрица M = 520 — чёрная жирная линия.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        sel = report.selection
        if sel is None:
            self._empty(fig, "Нет результатов")
            return
        ax = fig.add_subplot(111)
        cmap = matplotlib.colormaps["viridis_r"]
        reduced = [m for m in sel.m_grid if m != sel.n_features]
        for i, m in enumerate(sel.m_grid):
            rows = [r for r in sel.rows if r.m == m]
            if m == sel.n_features:
                kw = dict(color="black", linewidth=2.5, marker="o")
            else:
                kw = dict(color=cmap(0.15 + 0.8 * reduced.index(m) / max(1, len(reduced) - 1)),
                          linewidth=1.5, marker=".")
            ax.plot([r.r for r in rows], [r.acc * 100 for r in rows], label=f"M = {m}", **kw)
        ax.set_xlabel("Ранг r (векторов в базисе класса)")
        ax.set_ylabel("Точность классификации, %")
        ax.set_title("Точность распознавания от ранга при разных M")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()

    def best_vs_m(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Лучшая точность (по рангам) от числа отобранных WAP.
        @details Ось X логарифмическая; у точки подписан лучший ранг;
        пунктир — полная матрица. Снизу — точность по зданию и этажу.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        sel = report.selection
        if sel is None:
            self._empty(fig, "Нет результатов")
            return
        ms = sorted(sel.best_by_m)
        best = [sel.best_by_m[m] for m in ms]
        ax1 = fig.add_subplot(211)
        ax2 = fig.add_subplot(212, sharex=ax1)
        ax1.plot(ms, [b.acc * 100 for b in best], marker="o", linewidth=2, label="класс")
        ax1.axhline(sel.full.acc * 100, color="0.4", linestyle="--", linewidth=1,
                    label=f"полная матрица: {sel.full.acc * 100:.2f}%")
        for m, b in zip(ms, best):
            ax1.annotate(f"r={b.r}", (m, b.acc * 100), textcoords="offset points",
                         xytext=(0, 6), ha="center", fontsize=8)
        ax1.margins(y=0.15)
        ax1.set_ylabel("Точность, %")
        ax1.set_title("Лучшая точность от числа отобранных WAP (M)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="lower right", fontsize=8)
        ax1.tick_params(labelbottom=False)
        ax2.plot(ms, [b.building * 100 for b in best], marker="s", linewidth=2, label="здание")
        ax2.plot(ms, [b.floor * 100 for b in best], marker="^", linewidth=2, label="этаж")
        ax2.set_xscale("log", base=2)
        ax2.set_xticks(ms)
        ax2.set_xticklabels([str(m) for m in ms])
        ax2.set_xlabel("M — число отобранных по Фишеру WAP")
        ax2.set_ylabel("Точность, %")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="lower right", fontsize=8)
        fig.tight_layout()

    def grid(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Тепловая карта точности по всей сетке: строки M, столбцы r.
        @details Серые клетки — недопустимый ранг (r >= M). Рамкой выделена
        лучшая клетка каждой строки.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        sel = report.selection
        if sel is None:
            self._empty(fig, "Нет результатов")
            return
        acc = sel.grid("acc") * 100
        ax = fig.add_subplot(111)
        cmap = matplotlib.colormaps["viridis"].copy()
        cmap.set_bad("#e6e6e6")
        im = ax.imshow(np.ma.masked_invalid(acc), aspect="auto", cmap=cmap,
                       interpolation="nearest")
        fig.colorbar(im, ax=ax).set_label("Точность, %")
        ax.set_xticks(np.arange(len(sel.ranks)))
        ax.set_xticklabels([str(r) for r in sel.ranks])
        ax.set_yticks(np.arange(len(sel.m_grid)))
        ax.set_yticklabels([str(m) for m in sel.m_grid])
        ax.set_xlabel("Ранг r")
        ax.set_ylabel("M — число отобранных WAP")
        ax.set_title("Точность распознавания: M x r")
        mid = (np.nanmin(acc) + np.nanmax(acc)) / 2
        for i, m in enumerate(sel.m_grid):
            for j in range(len(sel.ranks)):
                v = acc[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                            color="black" if v > mid else "white")
            b = sel.best_by_m.get(m)
            if b is not None:
                j = sel.ranks.index(b.r)
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1,
                                                          fill=False, edgecolor="red",
                                                          linewidth=1.5))
        fig.tight_layout()

    def cost_vs_m(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Стоимость распознавания лучшей конфигурации каждой M.
        @details Сверху — медиана времени распознавания всей валидации, мс;
        снизу — теоретическое число умножений на отпечаток (13 * r * M + 2M).
        Две оси Y не совмещаются: это два отдельных графика.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        sel = report.selection
        if sel is None:
            self._empty(fig, "Нет результатов")
            return
        ms = sorted(sel.best_by_m)
        best = [sel.best_by_m[m] for m in ms]
        ax1 = fig.add_subplot(211)
        ax2 = fig.add_subplot(212, sharex=ax1)
        ax1.plot(ms, [b.rec_time * 1000 for b in best], marker="o", linewidth=2)
        ax1.set_ylabel("Распознавание, мс")
        ax1.set_title("Стоимость распознавания при лучшем r для каждой M")
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(labelbottom=False)
        ax2.plot(ms, [b.mac for b in best], marker="s", linewidth=2, color="C1")
        for m, b in zip(ms, best):
            ax2.annotate(f"{b.mac}", (m, b.mac), textcoords="offset points",
                         xytext=(0, 6), ha="center", fontsize=7)
        ax2.set_xscale("log", base=2)
        ax2.set_yscale("log")
        ax2.set_xticks(ms)
        ax2.set_xticklabels([str(m) for m in ms])
        ax2.margins(y=0.2)
        ax2.set_xlabel("M — число отобранных WAP")
        ax2.set_ylabel("Умножений на отпечаток")
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()

    def fisher_scores(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Критерий Фишера всех WAP по убыванию, с отметками M.
        @details Всё левее пунктира «M = …» входит в отобранный набор.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        sel = report.selection
        if sel is None:
            self._empty(fig, "Нет результатов")
            return
        ax = fig.add_subplot(111)
        s = np.sort(sel.scores)[::-1]
        ax.plot(np.arange(1, s.size + 1), s, linewidth=2)
        for m in sel.m_grid:
            ax.axvline(m, color="0.5", linestyle="--", linewidth=0.8)
            ax.text(m, s.max(), f" M={m}", rotation=90, va="top", ha="right",
                    fontsize=8, color="0.3")
        ax.set_xlabel("Место WAP в рейтинге Фишера")
        ax.set_ylabel("Критерий Фишера (межклассовая / внутриклассовая)")
        ax.set_title(f"Критерий Фишера для каждого WAP; ненулевых "
                     f"{int((sel.scores > 0).sum())} из {sel.scores.size}")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

    def tolerance(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Минимальная M при допуске на потерю точности 0.5 / 1 / 2 / 5 п.п.
        @details Высота столбца — найденная M; подпись — ранг, точность и
        выигрыш по числу умножений относительно полной матрицы.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        sel = report.selection
        if sel is None:
            self._empty(fig, "Нет результатов")
            return
        ax = fig.add_subplot(111)
        x = np.arange(len(sel.tolerances))
        heights = [t.row.m if t.row else 0 for t in sel.tolerances]
        bars = ax.bar(x, heights, width=0.6)
        for b, t in zip(bars, sel.tolerances):
            text = ("не достигнут" if t.row is None else
                    f"M={t.row.m}, r={t.row.r}\n{t.row.acc * 100:.2f}%\n"
                    f"умножений в {t.speedup:.1f} раза меньше")
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, text,
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"допуск {t.tolerance * 100:.1f} п.п." for t in sel.tolerances])
        ax.set_ylabel("Минимальная M")
        ax.set_ylim(0, sel.n_features * 1.3)
        ax.set_title(f"Наименьшая размерность при допуске к полной матрице "
                     f"({sel.full.acc * 100:.2f}%)")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()

    def degeneracy(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Диагностика вырождения: сколько раз предсказан и сколько раз
        встречается каждый класс при лучшей сокращённой конфигурации.
        @details Если предсказания сгущаются в немногих классах, а остальные
        пустые, модель вырождается в тривиальный ответ. Пунктир — точность
        ответа «всегда самый частый класс» в пересчёте на число отпечатков.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        sel = report.selection
        if sel is None or sel.degeneracy is None:
            self._empty(fig, "Нет сокращённых конфигураций")
            return
        d = sel.degeneracy
        classes = sorted(set(d.true_classes.tolist()) | set(d.pred_classes.tolist()))
        pred = dict(zip(d.pred_classes.tolist(), d.pred_counts.tolist()))
        true = dict(zip(d.true_classes.tolist(), d.true_counts.tolist()))
        ax = fig.add_subplot(111)
        x = np.arange(len(classes))
        w = 0.4
        ax.bar(x - w / 2, [true.get(c, 0) for c in classes], width=w * 0.92,
               color="C0", label="истинных меток")
        ax.bar(x + w / 2, [pred.get(c, 0) for c in classes], width=w * 0.92,
               color="C1", label="предсказаний")
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(c)) for c in classes])
        ax.set_xlabel("Класс (BUILDINGID × 10 + FLOOR)")
        ax.set_ylabel("Число отпечатков валидации")
        ax.set_title(f"Диагностика: M = {d.m}, r = {d.r}; точность {d.accuracy * 100:.2f}%, "
                     f"ответ большинством {d.majority * 100:.2f}%, без AP: {d.empty}")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()

    # ------------------- эталоны ------------------------------------------
    def prototype_accuracy(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Точность распознавания по эталонам для каждого класса.
        @details Два столбика на класс: скалярное произведение с эталоном и
        косинус (эталон единичной длины). Пунктиры — общая точность каждого
        варианта, серая линия — лучший SVD на полной матрице (M = 520) для сравнения. Классы без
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
        if report.selection is not None:
            bf = report.selection.full
            ax.axhline(bf.acc * 100, color="0.4", linestyle=":", linewidth=1.2,
                       label=f"SVD, M = {bf.m}, r = {bf.r}: {bf.acc * 100:.2f}%")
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
