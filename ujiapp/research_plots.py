# -*- coding: utf-8 -*-
"""!
@file research_plots.py
@brief Графики результатов исследования (рисуются на переданных фигурах).

@details Каждый метод получает фигуру, очищает её и рисует один график
по ExperimentReport. Графики отбора точек доступа строятся по сетке M x r
из research.ApSelectionStudy, графики эталонов — по research.PrototypeStudy,
графики параллельного распознавания — по research.ParallelRecognitionStudy.
"""

from typing import Callable, Dict

import matplotlib
import matplotlib.ticker
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from .research import ExperimentReport


class ResearchPlotter:
    """!
    @brief Набор графиков для ExperimentReport.
    """

    ## @brief Названия вкладок в порядке показа.
    TITLES = ["Точность", "Сколько WAP", "Таблица M и r", "Время", "Фишер",
              "Эталоны", "Все эталоны", "GPU", "Шаги"]

    def plots(self) -> Dict[str, Callable[[Figure, ExperimentReport], None]]:
        """!
        @brief Соответствие «название вкладки -> метод рисования».
        @return Словарь в порядке TITLES.
        """
        funcs = [self.accuracy_vs_rank, self.best_vs_m, self.grid, self.cost_vs_m,
                 self.fisher_scores,
                 self.prototype_accuracy, self.prototype_vectors,
                 self.parallel_time, self.parallel_steps]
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
        @brief Точность от r, по линии на каждую размерность M.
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
        ax.set_xticks(sel.ranks)
        ax.set_xlabel("r")
        ax.set_ylabel("Точность, %")
        ax.set_title("Точность при разных r и M")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()

    def best_vs_m(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Лучшая точность для каждого M (вкладка «Сколько WAP»).
        @details Один столбец на каждое M, столбцы стоят с равным шагом.
        Над столбцом — точность, внутри — r, при котором она получена.
        Пунктир — точность со всеми WAP (M = 520), сам этот столбец серый.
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
        acc = [b.acc * 100 for b in best]
        ax = fig.add_subplot(111)
        x = np.arange(len(ms))
        colors = ["0.55" if m == sel.n_features else "C0" for m in ms]
        bars = ax.bar(x, acc, width=0.7, color=colors)
        ax.axhline(sel.full.acc * 100, color="0.3", linestyle="--", linewidth=1,
                   label=f"все {sel.n_features} WAP: {sel.full.acc * 100:.1f} %")
        for bar, b, a in zip(bars, best, acc):
            cx = bar.get_x() + bar.get_width() / 2
            ax.text(cx, a + 1, f"{a:.1f} %", ha="center", va="bottom", fontsize=9)
            if a > 8:
                ax.text(cx, a / 2, f"r = {b.r}", ha="center", va="center",
                        fontsize=9, color="white")
        ax.set_xticks(x)
        ax.set_xticklabels([str(m) for m in ms])
        ax.set_xlabel("M")
        ax.set_ylabel("Точность, %")
        ax.set_ylim(0, 115)
        ax.set_title("Лучшая точность для каждого M (r подобран для каждого M)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(loc="upper left", fontsize=9)
        fig.tight_layout()

    def grid(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Таблица точности по всей сетке: строки M, столбцы r.
        @details В каждой клетке — точность, %. Серые клетки — r не меньше M,
        такой вариант не считается. Красной рамкой выделено лучшее r в
        каждой строке; это те же числа, что на вкладке «Сколько WAP».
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
        ax.set_xlabel("r")
        ax.set_ylabel("M")
        ax.set_title("Точность, % для каждой пары M и r")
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
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor="red", linewidth=1.5))
        handles = [Rectangle((0, 0), 1, 1, fill=False, edgecolor="red", linewidth=1.5,
                             label="лучшее r для этого M")]
        if not np.all(np.isfinite(acc)):
            handles.append(Rectangle((0, 0), 1, 1, facecolor="#e6e6e6", edgecolor="0.6",
                                     label="r ≥ M — не считается"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1),
                  ncol=2, frameon=False, fontsize=9)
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
        ax2.set_xlabel("M")
        ax2.set_ylabel("Умножений на отпечаток")
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()

    def fisher_scores(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Критерий Фишера всех WAP по убыванию, с отметками M.
        @details WAP выстроены от самого полезного к бесполезному; ось X
        логарифмическая, чтобы начало списка было видно. Метки оси X — это
        исследованные M: при заданном M берутся все WAP левее отметки.
        Серая полоса справа — WAP с критерием 0 (не помогают совсем).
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
        x = np.arange(1, s.size + 1)
        nonzero = int((s > 0).sum())
        ax.plot(x, s, linewidth=2, color="C0")
        ax.fill_between(x, 0, s, color="C0", alpha=0.15)
        if nonzero < s.size:
            ax.axvspan(nonzero + 0.5, s.size, color="0.85", zorder=0,
                       label=f"{s.size - nonzero} WAP с нулевым критерием")
        for m in sel.m_grid:
            ax.axvline(m, color="0.5", linestyle="--", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlim(1, s.size * 1.05)
        ax.set_xticks([1] + list(sel.m_grid))
        ax.set_xticklabels(["1"] + [str(m) for m in sel.m_grid])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_ylim(bottom=0)
        ax.set_xlabel("WAP по порядку полезности (метки — значения M)")
        ax.set_ylabel("Критерий Фишера")
        ax.set_title("Насколько каждый WAP помогает различать классы\n"
                     "при заданном M берутся M первых WAP — всё левее отметки M",
                     fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
        if nonzero < s.size:
            ax.legend(loc="upper right", fontsize=9)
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

    # ------------------- параллельное распознавание -----------------------
    ## @brief Цвет и маркер каждого способа: CPU — сплошные линии, GPU — пунктир.
    PAR_STYLE = {
        "cpu_classes": ("C0", "o", "-"), "cpu_gemm": ("C1", "s", "-"),
        "cpu_gemm32": ("C2", "^", "-"), "cpu_single": ("C7", "v", "-"),
        "gpu_classes": ("C3", "o", "--"), "gpu_gemm": ("C4", "s", "--"),
        "gpu_gemm_raw": ("C9", "P", "--"),
        "gpu_naive": ("C5", "D", "--"), "gpu_single": ("C8", "v", "--"),
    }

    @staticmethod
    def _par_label(par, row) -> str:
        """!
        @brief Подпись способа с устройством.
        @param par ParallelResult.
        @param row ParallelTiming.
        @return Строка вида "MPS: один GEMM".
        """
        dev = "CPU" if row.key.startswith("cpu") else par.device_short
        return f"{dev}: {row.label}"

    @staticmethod
    def _m_axis(ax, par) -> None:
        """!
        @brief Ось X «M (r)» с равным шагом между исследованными M.
        @param ax Оси.
        @param par ParallelResult.
        """
        ms = sorted(par.costs)
        ax.set_xticks(np.arange(len(ms)))
        ax.set_xticklabels([f"{m}\nr={par.costs[m].r}" for m in ms], fontsize=6.5)
        ax.set_xlabel("M и лучшее r")

    def parallel_time(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Время распознавания разными способами.
        @details Слева — время на один отпечаток от M (лучший r каждой M),
        логарифмическая шкала; для пакетных способов это время всей валидации,
        делённое на число отпечатков, для «по 1 отпечатку» — задержка одного
        ответа. Справа — время всей валидации при полной матрице M = 520 и,
        серым, пересылка данных на устройство, которая в замер не входит.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        par = report.parallel
        if par is None or not par.rows:
            self._empty(fig, "Исследование параллельного распознавания отключено")
            return
        ax1 = fig.add_subplot(121)
        ms = sorted(par.costs)
        for key in par.keys():
            rows = par.by_key(key)
            color, marker, ls = self.PAR_STYLE[key]
            ax1.plot([ms.index(r.m) for r in rows], [r.per_fp * 1e6 for r in rows],
                     color=color, marker=marker, linestyle=ls, linewidth=1.8,
                     label=self._par_label(par, rows[0]))
        self._m_axis(ax1, par)
        ax1.set_yscale("log")
        ax1.set_ylabel("Время на 1 отпечаток, мкс")
        ax1.set_title("Время распознавания (без пересылки)")
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
                   frameon=False)

        ax2 = fig.add_subplot(122)
        m_full = max(par.costs)
        rows = [r for r in par.rows if r.m == m_full]
        names = [self._par_label(par, r) for r in rows]
        vals = [r.time * 1000 for r in rows]
        colors = [self.PAR_STYLE[r.key][0] for r in rows]
        if m_full in par.transfers:
            up, bases, down = par.transfers[m_full]
            names += [f"пересылка: отпечатки на {par.device_short}",
                      f"пересылка: базисы на {par.device_short}", "пересылка: ответы обратно"]
            vals += [up * 1000, bases * 1000, down * 1000]
            colors += ["0.75"] * 3
        y = np.arange(len(names))
        ax2.barh(y, vals, color=colors)
        base = rows[0].time
        for k, v in enumerate(vals):
            text = f"{v:.3g} мс"
            if k < len(rows):
                text += f"  ({base / rows[k].time:.2g}x)"
            ax2.annotate(text, (v, k), textcoords="offset points", xytext=(3, 0),
                         va="center", fontsize=7)
        ax2.set_yticks(y)
        ax2.set_yticklabels(names, fontsize=7)
        ax2.invert_yaxis()
        ax2.set_xscale("log")
        ax2.margins(x=0.35)
        ax2.set_xlabel("Вся валидация, мс")
        ax2.set_title(f"M = {m_full}, r = {par.costs[m_full].r}: "
                      f"{par.n_val} отпечатков")
        ax2.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()

    def parallel_steps(self, fig: Figure, report: ExperimentReport) -> None:
        """!
        @brief Число операций и шагов распознавания одного отпечатка.
        @details Слева — от M: всего операций (столько шагов у одного
        последовательного вычислителя), критический путь, если классы идут по
        очереди, и критический путь при полном параллелизме. Справа — сколько
        операций (запусков ядер) ставит на устройство каждый GPU-способ при
        полной матрице.
        @param fig Фигура.
        @param report Отчёт.
        """
        fig.clear()
        par = report.parallel
        if par is None or not par.costs:
            self._empty(fig, "Исследование параллельного распознавания отключено")
            return
        ms = sorted(par.costs)
        costs = [par.costs[m] for m in ms]
        ax1 = fig.add_subplot(121)
        series = [("всего операций (1 вычислитель)", [c.work for c in costs], "C0", "o"),
                  ("из них умножений", [c.mults for c in costs], "C1", "s"),
                  ("шагов: классы по очереди", [c.depth_by_class for c in costs], "C3", "^"),
                  ("шагов: всё параллельно", [c.depth for c in costs], "C2", "D")]
        xs = np.arange(len(ms))
        for label, vals, color, marker in series:
            ax1.plot(xs, vals, color=color, marker=marker, linewidth=1.8, label=label)
        for x, c in zip(xs, costs):
            ax1.annotate(str(c.depth), (x, c.depth), textcoords="offset points",
                         xytext=(0, -11), ha="center", fontsize=7)
        self._m_axis(ax1, par)
        ax1.set_yscale("log")
        ax1.set_ylabel("На 1 отпечаток")
        ax1.set_title("Операции и шаги распознавания")
        ax1.grid(True, which="both", alpha=0.3)
        ax1.legend(fontsize=7, loc="upper left")

        ax2 = fig.add_subplot(122)
        m_full = ms[-1]
        rows = [r for r in par.rows if r.m == m_full and r.kernels]
        if not rows:
            ax2.set_axis_off()
            ax2.text(0.5, 0.5, "PyTorch не установлен:\nзапусков ядер нет",
                     ha="center", va="center", transform=ax2.transAxes)
        else:
            y = np.arange(len(rows))
            ax2.barh(y, [r.kernels for r in rows],
                     color=[self.PAR_STYLE[r.key][0] for r in rows])
            for k, r in enumerate(rows):
                ax2.annotate(str(r.kernels), (r.kernels, k), textcoords="offset points",
                             xytext=(3, 0), va="center", fontsize=8)
            ax2.set_yticks(y)
            ax2.set_yticklabels([self._par_label(par, r) for r in rows], fontsize=7)
            ax2.invert_yaxis()
            ax2.margins(x=0.15)
            ax2.set_xlabel("Операций на устройстве за один вызов")
            ax2.set_title(f"Запуски ядер, M = {m_full}")
            ax2.grid(True, axis="x", alpha=0.3)
        fig.tight_layout()
