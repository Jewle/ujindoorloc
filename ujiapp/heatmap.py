# -*- coding: utf-8 -*-
"""!
@file heatmap.py
@brief Библиотека формирования тепловых карт RSSI классов.

@details Класс — пара (BUILDINGID, FLOOR). Тепловая карта класса:
строки — точки класса, сгруппированные по SPACEID (внутри — по
RELATIVEPOSITION), столбцы — WAP, цвет — RSSI в дБм, «не обнаружен»
замаскирован (серый). Сверху — полоска с долей точек класса, в которых виден
каждый WAP.

- ClassHeatmapData — результат расчёта (строки, столбцы, матрица, доли);
- ClassHeatmapBuilder — строит ClassHeatmapData по датасету (статистики
  берутся из math_core.RssiStatistics);
- ClassHeatmapRenderer — рисует ClassHeatmapData на фигуре matplotlib.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import matplotlib
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from . import config
from .data import UjiDataset
from .math_core import RssiMath, RssiStatistics


@dataclass
class ClassHeatmapData:
    """!
    @brief Данные тепловой карты одного класса.
    """
    ## @brief Номера строк датасета в порядке строк карты.
    rows: np.ndarray
    ## @brief Номера WAP (позиции в wap_cols) в порядке столбцов карты.
    cols: np.ndarray
    ## @brief Маскированная матрица RSSI (rows x cols), маска — «не обнаружен».
    mat: np.ma.MaskedArray
    ## @brief Доля точек, где виден каждый WAP (по cols).
    freq: np.ndarray


class ClassHeatmapBuilder:
    """!
    @brief Расчёт матрицы тепловой карты класса.
    """

    def __init__(self, dataset: UjiDataset):
        """!
        @brief Создаёт построитель для датасета.
        @param dataset Датасет UJIndoorLoc.
        """
        ## @brief Датасет.
        self.ds = dataset

    def row_order(self, idx: np.ndarray) -> np.ndarray:
        """!
        @brief Порядок строк: по SPACEID, затем RELATIVEPOSITION, затем номеру.
        @param idx Номера строк класса.
        @return Те же номера в порядке вывода.
        """
        idx = np.asarray(idx, dtype=int)
        keys = [idx]
        if self.ds.cols.relpos is not None:
            keys.insert(0, self.ds.column_values(idx, self.ds.cols.relpos))
        if self.ds.cols.space is not None:
            keys.insert(0, self.ds.column_values(idx, self.ds.cols.space))
        return idx[np.lexsort(keys[::-1])]

    def build(self, idx: np.ndarray, only_seen: bool = config.HEAT_ONLY_SEEN,
              sort_mode: str = config.HEAT_WAP_SORT) -> ClassHeatmapData:
        """!
        @brief Матрица RSSI (точки x WAP) для класса.
        @details
          1. строки упорядочиваются row_order();
          2. если only_seen, остаются только WAP, видимые хотя бы в одной точке;
          3. для каждого WAP считается доля обнаружения и средний RSSI;
          4. столбцы сортируются по sort_mode ("mean" | "freq" | "index");
          5. значение NOT_DETECTED маскируется.
        @param idx Номера строк класса.
        @param only_seen Только WAP, видимые в классе.
        @param sort_mode Режим сортировки WAP.
        @return ClassHeatmapData.
        """
        rows = self.row_order(idx)
        vals = self.ds.rssi(rows)
        det = RssiMath.detected_mask(vals, config.NOT_DETECTED)
        cols = np.arange(len(self.ds.wap_cols))
        if only_seen:
            cols = RssiStatistics.seen_columns(det)
        freq = RssiStatistics.detection_frequency(det[:, cols])
        if sort_mode in ("mean", "freq") and cols.size:
            mean = RssiStatistics.mean_detected(vals[:, cols], det[:, cols])
            order = RssiStatistics.column_order(mean, freq, sort_mode)
            cols, freq = cols[order], freq[order]
        mat = np.ma.masked_equal(vals[:, cols], config.NOT_DETECTED)
        return ClassHeatmapData(rows, cols, mat, freq)


class ClassHeatmapRenderer:
    """!
    @brief Отрисовка тепловой карты класса на фигуре matplotlib.
    """

    def __init__(self, dataset: UjiDataset, cmap: str = config.HEAT_CMAP,
                 rssi_range: Tuple[int, int] = config.HEAT_RSSI_RANGE):
        """!
        @brief Создаёт рисовальщик.
        @param dataset Датасет UJIndoorLoc.
        @param cmap Имя палитры matplotlib.
        @param rssi_range Шкала цвета (min, max), дБм.
        """
        ## @brief Датасет.
        self.ds = dataset
        ## @brief Построитель данных.
        self.builder = ClassHeatmapBuilder(dataset)
        ## @brief Палитра.
        self.cmap = cmap
        ## @brief Шкала RSSI.
        self.rssi_range = rssi_range

    def draw(self, fig: Figure, idx: np.ndarray, title: str,
             only_seen: bool = config.HEAT_ONLY_SEEN,
             sort_mode: str = config.HEAT_WAP_SORT):
        """!
        @brief Рисует тепловую карту класса.
        @details Сетка 2x2: сверху полоска долей обнаружения, снизу карта,
        справа цветовая шкала. Подписи столбцов прореживаются до ~40, подписи
        групп строк (SpaceID) — до ~60; между группами — белые линии.
        @param fig Фигура (очищается).
        @param idx Номера строк класса.
        @param title Заголовок, например «Класс 3/13: здание 0, этаж 2».
        @param only_seen Только WAP, видимые в классе.
        @param sort_mode Режим сортировки WAP.
        @return (ax, data): оси карты и ClassHeatmapData (для наведения/клика).
        """
        data = self.builder.build(idx, only_seen, sort_mode)
        rows, cols, mat, freq = data.rows, data.cols, data.mat, data.freq
        fig.clear()
        gs = fig.add_gridspec(2, 2, height_ratios=(1, 5), width_ratios=(40, 1),
                              hspace=0.05, wspace=0.03)
        ax_f = fig.add_subplot(gs[0, 0])
        ax = fig.add_subplot(gs[1, 0], sharex=ax_f)
        cax = fig.add_subplot(gs[1, 1])

        if rows.size == 0 or cols.size == 0:
            ax_f.set_axis_off()
            cax.set_axis_off()
            ax.text(0.5, 0.5, "В классе нет обнаруженных WAP", ha="center",
                    va="center", transform=ax.transAxes)
            ax.set_title(title)
            return ax, data

        cmap = matplotlib.colormaps[self.cmap].copy()
        cmap.set_bad("#e6e6e6")                       # «не обнаружен»
        im = ax.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap,
                       vmin=self.rssi_range[0], vmax=self.rssi_range[1])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("RSSI, дБм (серый — не обнаружен)")

        self._draw_frequency(ax_f, freq, f"{title}: {rows.size} точек x {cols.size} WAP")
        self._draw_x_labels(ax, cols)
        self._draw_row_groups(ax, rows)
        ax.set_xlabel(f"WAP ({config.WAP_SORT_LABELS.get(sort_mode, sort_mode)})")
        return ax, data

    @staticmethod
    def _draw_frequency(ax_f, freq: np.ndarray, title: str) -> None:
        """!
        @brief Полоска долей обнаружения WAP над картой.
        @param ax_f Оси полоски.
        @param freq Доли обнаружения по столбцам.
        @param title Заголовок над полоской.
        """
        ax_f.bar(np.arange(freq.size), freq, width=1.0, color="#4c72b0")
        ax_f.set_ylim(0, 1)
        ax_f.set_ylabel("доля\nточек", fontsize=8)
        ax_f.tick_params(labelbottom=False, labelsize=7)
        ax_f.grid(True, axis="y", alpha=0.3)
        ax_f.set_title(title)

    def _draw_x_labels(self, ax, cols: np.ndarray) -> None:
        """!
        @brief Подписи WAP по оси X (все, если их не больше 60, иначе ~40).
        @param ax Оси карты.
        @param cols Номера WAP столбцов.
        """
        names = [self.ds.wap_cols[j] for j in cols]
        if cols.size <= 60:
            ax.set_xticks(np.arange(cols.size))
            ax.set_xticklabels(names, rotation=90, fontsize=6)
        else:
            step = int(np.ceil(cols.size / 40))
            ticks = np.arange(0, cols.size, step)
            ax.set_xticks(ticks)
            ax.set_xticklabels([names[t] for t in ticks], rotation=90, fontsize=6)

    def _draw_row_groups(self, ax, rows: np.ndarray) -> None:
        """!
        @brief Границы и подписи групп строк по оси Y.
        @details Если на этаже больше одного SPACEID — группы по помещениям;
        иначе, если есть разные RELATIVEPOSITION — по положению в комнате;
        иначе подписываются сами точки (до 40) или ставится целочисленная шкала.
        @param ax Оси карты.
        @param rows Номера строк в порядке карты.
        """
        ds = self.ds
        col_space, col_relpos = ds.cols.space, ds.cols.relpos
        grp_col = None
        if col_space is not None and ds.df.loc[rows, col_space].nunique() > 1:
            grp_col, fmt = col_space, (lambda v: f"Space {int(v)}")
        elif col_relpos is not None and ds.df.loc[rows, col_relpos].nunique() > 1:
            grp_col, fmt = col_relpos, (lambda v: config.RELPOS_SHORT.get(int(v), str(v)))
        if grp_col is not None:
            g = ds.column_values(rows, grp_col)
            starts, ends = RssiStatistics.group_runs(g)
            for b in starts[1:]:
                ax.axhline(b - 0.5, color="white", linewidth=0.8)
            step = int(np.ceil(starts.size / 60))     # не больше ~60 подписей
            ax.set_yticks(((starts + ends - 1) / 2)[::step])
            ax.set_yticklabels([fmt(g[a]) for a in starts[::step]], fontsize=6)
            ax.set_ylabel("точки класса (по SpaceID)" if grp_col == col_space
                          else "точки класса (по RELATIVEPOSITION)")
        else:
            if rows.size <= 40:
                ax.set_yticks(np.arange(rows.size))
                ax.set_yticklabels([f"#{r}" for r in rows], fontsize=6)
            else:
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_ylabel("точки класса")

    @staticmethod
    def cell_at(ax, data: Optional[ClassHeatmapData], event) -> Optional[Tuple[int, int]]:
        """!
        @brief Ячейка карты под курсором.
        @param ax Оси карты.
        @param data Данные текущей карты.
        @param event Событие мыши matplotlib.
        @return (строка, столбец) карты или None, если курсор вне ячеек.
        """
        if (event.inaxes is not ax or data is None or not data.rows.size
                or not data.cols.size or event.xdata is None):
            return None
        c, r = int(round(event.xdata)), int(round(event.ydata))
        if 0 <= r < data.rows.size and 0 <= c < data.cols.size:
            return r, c
        return None
