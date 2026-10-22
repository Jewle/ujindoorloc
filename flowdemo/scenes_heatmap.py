# -*- coding: utf-8 -*-
"""!
@file scenes_heatmap.py
@brief Часть 2 презентации: окно «Heatmap класса».

@details Сцены по порядку:
- кнопка «Heatmap класса»: MainController.open_heatmap() → HeatmapController
  и HeatmapView, подписка на событие модели и первая отрисовка;
- ClassHeatmapBuilder.row_order(): строки по помещениям, затем ds.rssi();
- маска «слышен», видимые WAP, доля обнаружения, средний RSSI, сортировка
  столбцов и маска 100;
- ClassHeatmapRenderer.draw(): сетка осей, imshow, шкала, полоска долей,
  подписи WAP и границы помещений;
- наведение (cell_at → строка состояния) и клик (окно вектора RSSI);
- флажок «только WAP, видимые в классе» и «Сортировка WAP»;
- кнопки ◀ ▶: step_class() → redraw() → событие «redrawn» → окна обновляются.

Все числа берутся из samples.Examples (self.ex) или считаются здесь теми же
функциями ujiapp по ex.train (результат кэшируется в ex._hm_cache).
"""

import math
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath, TextToPath

from ujiapp import config
from ujiapp.controllers.detail_controller import DetailController
from ujiapp.heatmap import ClassHeatmapBuilder
from ujiapp.math_core import RssiMath, RssiStatistics
from ujiapp.models import ViewerModel

from .engine import (Actor, Arrow, BAD_GRAY, Bars, Box, Ctx, Cursor, Dot, Dots, Group, HeatGrid,
                     HILITE, Img, INK, MUTED, PALETTE, PT_PER_UNIT, Poly, Rect, Scene, Table, Text,
                     Token, Window, fit_xy, fmt_vec, measure, rgba, with_alpha, _ease_out)

## @brief Название части (одинаково у всех сцен модуля).
CHAPTER = "Часть 2. Heatmap класса"
## @brief Цвет столбиков долей обнаружения (как в программе).
BAR_BLUE = "#4c72b0"
## @brief Цвет стрелок потока данных.
FLOW = "#e07b00"
## @brief Цвет стрелок событий модели.
EVENT = PALETTE["event"][1]
## @brief Цвет вспомогательных стрелок.
SOFT = "#9aa3ad"
## @brief Подсветка строки «рецепта».
STEP_FC = "#fff4c2"
## @brief Светлые заливки строк разных помещений.
SPACE_TINTS = ["#dcebfa", "#dff3dc", "#fde6cc", "#efe3f8", "#fbe0e0", "#e6eef0"]


# ----------------------------------------------------------------------------
# Данные для сцен (считаются один раз)
# ----------------------------------------------------------------------------

def _prep(ex) -> SimpleNamespace:
    """!
    @brief Дополнительные числа для сцен части 2 (с кэшем в ex._hm_cache).
    @details Всё считается настоящими функциями ujiapp по ex.train:
    UjiDataset.rssi, RssiMath, RssiStatistics, ClassHeatmapBuilder,
    ViewerModel и DetailController.meta_of.
    @param ex Examples.
    @return Пространство имён с полями (см. код).
    """
    c = getattr(ex, "_hm_cache", None)
    if c is not None:
        return c
    ds = ex.train
    nd = config.NOT_DETECTED
    c = SimpleNamespace()
    c.N, c.M = int(ex.hm_n_rows), int(ex.hm_n_cols)
    orig = list(ex.hm_demo_rows_orig)
    c.rows = list(ex.hm_demo_rows_sorted)
    c.perm = [orig.index(r) for r in c.rows]
    c.raw = np.asarray(ex.hm_demo_raw)[c.perm].astype(int)
    c.space = [int(ex.hm_demo_space[k]) for k in c.perm]
    c.relpos = [int(ex.hm_demo_relpos[k]) for k in c.perm]
    c.space_orig = [int(v) for v in ex.hm_demo_space]
    c.relpos_orig = [int(v) for v in ex.hm_demo_relpos]
    c.cols = [int(j) for j in ex.hm_demo_cols]
    c.names = [ds.wap_cols[j] for j in c.cols]
    vals = ds.rssi(ex.floor_idx)
    det = RssiMath.detected_mask(vals, nd)
    cidx = np.array(c.cols)
    c.cnt = [int(v) for v in det[:, cidx].sum(axis=0)]
    c.sums = [int(v) for v in np.where(det[:, cidx], vals[:, cidx], 0.0).sum(axis=0)]
    c.block_cnt = [int(v) for v in (c.raw != nd).sum(axis=0)]
    c.seen = det.any(axis=0)
    c.freq = [float(v) for v in ex.hm_demo_freq]
    c.mean = [float(v) for v in ex.hm_demo_mean]
    c.order = [int(k) for k in ex.hm_demo_order]
    c.pos_cols = [int(np.where(ex.hm.cols == j)[0][0]) for j in c.cols]
    c.pos_rows = [int(np.where(ex.hm.rows == r)[0][0]) for r in c.rows]
    c.floor_head = [int(v) for v in ex.floor_idx[:8]]
    c.avg_det = float(RssiMath.detected_counts(vals, nd).mean())
    c.names_all = [ds.wap_cols[j] for j in ex.hm.cols]
    # варианты карты класса (b0, f0): data, rgba, группы помещений одинаковые
    c.groups = list(ex.hm_groups)
    # следующий класс (кнопка ▶)
    b = ClassHeatmapBuilder(ds)
    nidx = ds.floor_indices(*ex.next_bf)
    c.next_data = b.build(nidx)
    c.next_groups = []
    if ds.cols.space is not None:
        g = ds.column_values(c.next_data.rows, ds.cols.space)
        st, en = RssiStatistics.group_runs(g)
        c.next_groups = [(int(g[a]), int(a), int(e)) for a, e in zip(st, en)]
    # выборки точек главного окна: первый вызов (запуск) и второй (после ▶)
    vm = ViewerModel(ds)
    vm.select(ex.b0, ex.f0, None)
    first = vm.sample_points(vm.floor_subset(), config.POINTS_PER_VIEW, vm.room_subset())
    vm.select(ex.next_bf[0], ex.next_bf[1], None)
    second = vm.sample_points(vm.floor_subset(), config.POINTS_PER_VIEW, vm.room_subset())
    c.pts0 = (ds.coords(first), RssiMath.detected_counts(ds.rssi(first), nd))
    c.pts1 = (ds.coords(second), RssiMath.detected_counts(ds.rssi(second), nd))
    c.floor1_n = int(vm.floor_subset().size)
    c.floors_next = ds.floors_of(ex.next_bf[0])
    # окрестность ячейки наведения и окно вектора RSSI этой точки
    hv = ex.hover
    r0 = int(min(max(hv["row"] - 2, 0), max(c.N - 5, 0)))
    c0 = int(min(max(hv["col"] - 2, 0), max(c.M - 5, 0)))
    sub = ex.hm.mat[r0:r0 + 5, c0:c0 + 5]
    c.hood = np.ma.filled(sub.astype(float), np.nan)
    c.hood_rc = (hv["row"] - r0, hv["col"] - c0)
    c.hood_rows = [int(v) for v in ex.hm.rows[r0:r0 + 5]]
    row = ds.row(hv["df_idx"])
    raw = row[ds.wap_cols].to_numpy(dtype=np.int64)
    c.det_meta = DetailController.meta_of(ds, row)
    c.det_n = int((raw != nd).sum())
    order = RssiMath.detected_order(raw, nd, include_missing=False)
    c.det_items = [(ds.wap_cols[j], int(raw[j])) for j in order]
    # флажок и сортировка: варианты порядка столбцов и цвета клеток по номерам WAP
    d_all, img_all = ex.hm_variants[(False, "mean")]
    c.ord = {key: np.asarray(d.cols, dtype=int) for key, (d, _img) in ex.hm_variants.items()}
    c.n_cols = {key: int(d.cols.size) for key, (d, _img) in ex.hm_variants.items()}
    by_id = np.zeros((img_all.shape[0], ex.n_wap, 4))
    by_id[:, d_all.cols] = img_all
    c.colors_by_id = _u8(by_id, max_rows=420)
    c.freq_by_id = np.zeros(ex.n_wap)
    c.freq_by_id[d_all.cols] = d_all.freq
    c.mean_by_id = RssiStatistics.mean_detected(vals, det)
    c.unseen = int(ex.n_wap - c.M)
    # кнопка ▶: круг классов, списки и строка информации главного окна
    c.k0 = ex.classes.index((ex.b0, ex.f0))
    c.k1 = ex.classes.index(tuple(ex.next_bf))
    c.spaces_next = ds.spaces_of(*ex.next_bf) if ds.cols.space is not None else []
    c.title1 = f"Здание {ex.next_bf[0]}, этаж {ex.next_bf[1]}"
    c.info1 = " | ".join([f"Этаж: {c.floor1_n} точек", f"показано: {second.size}",
                          "клик -> вектор RSSI, «Heatmap класса» -> RSSI по WAP"])
    ex._hm_cache = c
    return c


def _wrap_title(n: int, title: str) -> str:
    """!
    @brief Посылка «номера строк + подпись класса» в три короткие строки.
    @param n Число строк класса.
    @param title Подпись class_title().
    @return Текст посылки.
    """
    head, _, tail = title.partition(": ")
    return f"idx: {n} строк\n«{head}:\n{tail}»" if tail else f"idx: {n} строк\n«{title}»"


def _status_default() -> str:
    """!
    @brief Текст строки состояния после refresh() (как в HeatmapController).
    @return Строка.
    """
    return "наведите на ячейку — точка/WAP/RSSI; клик — вектор RSSI точки"


def _sort_label(mode: str) -> str:
    """!
    @brief Подпись режима сортировки (config.WAP_SORT_LABELS).
    @param mode "mean" | "freq" | "index".
    @return Подпись.
    """
    return config.WAP_SORT_LABELS.get(mode, mode)


def _fmt_rssi(v: float) -> str:
    """!
    @brief Короткая запись RSSI или среднего: −85, −79.1.
    @param v Значение.
    @return Строка с настоящим минусом.
    """
    s = f"{v:.1f}" if abs(v - round(v)) > 1e-9 else f"{int(round(v))}"
    return s.replace("-", "−")


# ----------------------------------------------------------------------------
# Свои акторы: много прямоугольников или отрезков одним путём
# ----------------------------------------------------------------------------

class _PathActor(Actor):
    """!
    @brief Актор из одного составного пути matplotlib (PathPatch).
    @details Подклассы возвращают геометрию в geometry(t) в локальных
    координатах (относительно x, y). Один PathPatch рисуется быстро даже для
    сотен столбиков и правильно сообщает свои габариты плееру.
    """
    DEFAULTS = {"fc": rgba(BAR_BLUE), "ec": rgba("none"), "lw": 1.0}

    def __init__(self, x: float, y: float, fc=BAR_BLUE, ec="none", lw: float = 1.0,
                 fill: bool = True, z: float = 2.5, **props):
        """!
        @brief Создаёт актора.
        @param x Точка привязки.
        @param y Точка привязки.
        @param fc Заливка.
        @param ec Обводка.
        @param lw Толщина обводки, пт.
        @param fill Заливать ли фигуры.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, fc=fc, ec=ec, lw=lw, **props)
        self.fill = fill
        self._p = None

    def geometry(self, t: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """!
        @brief Вершины и коды пути в момент t (переопределяется).
        @param t Время.
        @return (вершины n x 2, коды n) или None — нечего рисовать.
        """
        return None

    def mount(self, ax) -> None:
        """!
        @brief Создаёт PathPatch.
        @param ax Оси кадра.
        """
        self._p = PathPatch(Path(np.zeros((2, 2))), zorder=self.z, fill=self.fill,
                            capstyle="butt")
        ax.add_patch(self._p)
        self.artists = [self._p]

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет путь, цвета и прозрачность.
        @param t Время.
        @param ctx Контекст родителя.
        """
        a = self.eff_alpha(t, ctx)
        geo = self.geometry(t) if a >= 0.003 else None
        if geo is None or len(geo[0]) == 0:
            self._p.set_visible(False)
            return
        verts, codes = geo
        s = self.sizef(t, ctx)
        X, Y = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        v = np.c_[X + verts[:, 0] * s, Y + verts[:, 1] * s]
        self._p.set_visible(True)
        self._p.set_path(Path(v, codes))
        self._p.set_facecolor(with_alpha(self.val("fc", t), a) if self.fill else "none")
        self._p.set_edgecolor(with_alpha(self.val("ec", t), a))
        self._p.set_linewidth(float(self.val("lw", t)) * ctx.k)


def _rects(x0: np.ndarray, y0: np.ndarray, x1: np.ndarray,
           y1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """!
    @brief Составной путь из прямоугольников.
    @param x0 Левые края.
    @param y0 Нижние края.
    @param x1 Правые края.
    @param y1 Верхние края.
    @return (вершины, коды) для Path.
    """
    n = len(x0)
    v = np.empty((n * 5, 2))
    v[0::5, 0], v[0::5, 1] = x0, y0
    v[1::5, 0], v[1::5, 1] = x1, y0
    v[2::5, 0], v[2::5, 1] = x1, y1
    v[3::5, 0], v[3::5, 1] = x0, y1
    v[4::5, 0], v[4::5, 1] = x0, y0
    codes = np.full(n * 5, Path.LINETO, dtype=np.uint8)
    codes[0::5] = Path.MOVETO
    codes[4::5] = Path.CLOSEPOLY
    return v, codes


class _BarStrip(_PathActor):
    """!
    @brief Полоска долей обнаружения: столбики всех WAP одним путём.
    @details (x, y) — левый нижний угол области w x h; значение 1.0 — полная
    высота (как ax_f.set_ylim(0, 1)). frames — наборы значений: свойство k
    (дробное) плавно переводит столбики от набора к набору (число столбиков
    может меняться — тогда они сжимаются или раздвигаются), grow (0..1) —
    рост от нуля волной слева направо.
    """
    DEFAULTS = {"grow": 1.0, "k": 0.0, "w": 1.0, "h": 1.0}

    def __init__(self, x: float, y: float, w: float, h: float, frames: Sequence[Sequence[float]],
                 color=BAR_BLUE, z: float = 2.5, **props):
        """!
        @brief Создаёт полоску.
        @param x Левый край.
        @param y Нижний край.
        @param w Ширина.
        @param h Высота (доля 1.0).
        @param frames Наборы долей (каждый — по столбцам карты).
        @param color Цвет столбиков.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(x, y, fc=color, z=z, w=w, h=h, **props)
        self.frames = [np.asarray(f, dtype=float) for f in frames]

    def grow_in(self, t: float, dur: float = 1.6) -> "_BarStrip":
        """!
        @brief Столбики вырастают волной слева направо.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        if "grow" not in self.tweens:
            self.p0["grow"] = 0.0
        return self.to(t, dur, "linear", grow=1.0)

    def _layout(self, f: int, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """!
        @brief Центры, ширины и высоты n столбиков по набору f (в долях области).
        @param f Номер набора.
        @param n Сколько столбиков нужно (лишние — нулевой высоты).
        @return (центры, ширины, высоты).
        """
        v = self.frames[f]
        m = v.size
        i = np.arange(n)
        xc = np.where(i < m, (i + 0.5) / max(m, 1), np.nan)
        hv = np.where(i < m, np.pad(v, (0, max(0, n - m)))[:n], 0.0)
        return xc, np.full(n, 1.0 / max(m, 1)), hv

    def geometry(self, t: float):
        """!
        @brief Прямоугольники столбиков в момент t.
        @param t Время.
        @return (вершины, коды) или None.
        """
        k = float(self.val("k", t))
        f0 = int(min(max(math.floor(k), 0), len(self.frames) - 1))
        f1 = min(f0 + 1, len(self.frames) - 1)
        u = min(max(k - f0, 0.0), 1.0)
        n = max(self.frames[f0].size, self.frames[f1].size)
        xa, wa, ha = self._layout(f0, n)
        xb, wb, hb = self._layout(f1, n)
        xa = np.where(np.isnan(xa), xb, xa)
        xb = np.where(np.isnan(xb), xa, xb)
        xc = xa + (xb - xa) * u
        bw = wa + (wb - wa) * u
        hv = ha + (hb - ha) * u
        g = float(self.val("grow", t))
        if g < 1.0:
            loc = np.clip((g - 0.55 * np.arange(n) / max(n, 1)) / 0.45, 0.0, 1.0)
            hv = hv * (1.0 - (1.0 - loc) ** 3)
        keep = hv > 1e-4
        if not keep.any():
            return None
        w, h = float(self.val("w", t)), float(self.val("h", t))
        x0 = (xc - bw / 2)[keep] * w
        x1 = (xc + bw / 2)[keep] * w
        return _rects(x0, np.zeros(keep.sum()), x1, hv[keep] * h)


class _HLines(_PathActor):
    """!
    @brief Набор горизонтальных отрезков (белые границы помещений на карте).
    @details Свойство grow (0..1) прорисовывает отрезки слева направо.
    """
    DEFAULTS = {"grow": 1.0}

    def __init__(self, x: float, y: float, w: float, ys: Sequence[float], color="#ffffff",
                 lw: float = 1.2, z: float = 2.6, **props):
        """!
        @brief Создаёт отрезки.
        @param x Левый край.
        @param y Точка отсчёта по y.
        @param w Длина отрезков.
        @param ys Высоты отрезков относительно y.
        @param color Цвет.
        @param lw Толщина, пт.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(x, y, fc="none", ec=color, lw=lw, fill=False, z=z, **props)
        self.ys = np.asarray(ys, dtype=float)
        self.w = w

    def draw_in(self, t: float, dur: float = 1.0) -> "_HLines":
        """!
        @brief Прорисовка отрезков слева направо.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        if "grow" not in self.tweens:
            self.p0["grow"] = 0.0
        return self.to(t, dur, "inout", grow=1.0)

    def geometry(self, t: float):
        """!
        @brief Отрезки в момент t.
        @param t Время.
        @return (вершины, коды) или None.
        """
        g = float(self.val("grow", t))
        if g <= 0.002 or self.ys.size == 0:
            return None
        n = self.ys.size
        v = np.empty((n * 2, 2))
        v[0::2, 0], v[0::2, 1] = 0.0, self.ys
        v[1::2, 0], v[1::2, 1] = self.w * g, self.ys
        codes = np.tile(np.array([Path.MOVETO, Path.LINETO], dtype=np.uint8), n)
        return v, codes


class _Columns(Actor):
    """!
    @brief Полоска из всех 520 WAP: «слышны» — синие, «не слышны» — серые.
    @details Свойство u (0..1) «сжимает» полоску: серые столбики тают, а синие
    съезжаются влево к своим местам среди видимых (как seen_columns).
    Отмеченные столбики (наши 7 WAP) — оранжевые.
    """
    DEFAULTS = {"u": 0.0, "w": 1.0, "h": 0.3}

    def __init__(self, x: float, y: float, w: float, h: float, seen: np.ndarray,
                 marked: Sequence[int] = (), z: float = 2.5, **props):
        """!
        @brief Создаёт полоску.
        @param x Левый край.
        @param y Нижний край.
        @param w Ширина всей полоски (все столбики).
        @param h Высота.
        @param seen Булев вектор «WAP слышен в классе».
        @param marked Номера WAP, которые выделить.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, w=w, h=h, **props)
        self.seen = np.asarray(seen, dtype=bool)
        n = self.seen.size
        self.rank = np.cumsum(self.seen) - 1
        self.mark = np.zeros(n, dtype=bool)
        self.mark[list(marked)] = True
        self._pa = self._pb = self._pc = None

    def mount(self, ax) -> None:
        """!
        @brief Создаёт три PathPatch (видимые, невидимые, отмеченные).
        @param ax Оси.
        """
        self._pa = PathPatch(Path(np.zeros((2, 2))), zorder=self.z, lw=0)
        self._pb = PathPatch(Path(np.zeros((2, 2))), zorder=self.z, lw=0)
        self._pc = PathPatch(Path(np.zeros((2, 2))), zorder=self.z + 0.01, lw=0)
        for p in (self._pa, self._pb, self._pc):
            ax.add_patch(p)
        self.artists = [self._pa, self._pb, self._pc]

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет полоску.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        if a < 0.003:
            self._hide_all()
            return
        u = _ease_out(min(max(float(self.val("u", t)), 0.0), 1.0))
        n = self.seen.size
        s = self.sizef(t, ctx)
        X, Y = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        w, h = float(self.val("w", t)) * s, float(self.val("h", t)) * s
        cw = w / n
        idx = np.arange(n)
        pos = np.where(self.seen, idx + (self.rank - idx) * u, idx)
        x0 = X + pos * cw
        y0 = np.full(n, Y)
        for patch, sel, col, al in ((self._pa, self.seen & ~self.mark, BAR_BLUE, a),
                                    (self._pb, ~self.seen, "#c9ced6", a * (1.0 - u)),
                                    (self._pc, self.seen & self.mark, FLOW, a)):
            if not sel.any() or al < 0.003:
                patch.set_visible(False)
                continue
            v, codes = _rects(x0[sel], y0[sel], x0[sel] + cw * 0.92, y0[sel] + h)
            patch.set_visible(True)
            patch.set_path(Path(v, codes))
            patch.set_facecolor(with_alpha(rgba(col), al))
            patch.set_edgecolor("none")

    def collapse(self, t: float, dur: float = 1.6) -> "_Columns":
        """!
        @brief Анимация «остаются только видимые».
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        return self.to(t, dur, "inout", u=1.0)


def _u8(img: np.ndarray, max_rows: int = 700) -> np.ndarray:
    """!
    @brief Картинка для показа: uint8 и не больше max_rows строк.
    @details Строки прореживаются равномерно (как и при показе imshow с
    interpolation="nearest" на экране меньшей высоты). Массив uint8
    рисуется заметно быстрее float — это важно для плавности кадров.
    @param img RGBA (строки x столбцы x 4), float 0..1 или uint8.
    @param max_rows Наибольшее число строк.
    @return Массив uint8.
    """
    a = np.asarray(img)
    if a.shape[0] > max_rows:
        a = a[np.linspace(0, a.shape[0] - 1, max_rows).round().astype(int)]
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return a


class _GlyphText(_PathActor):
    """!
    @brief Много неподвижных подписей одним путём из контуров букв (TextPath).
    @details Десятки отдельных надписей (подписи WAP под картой, «Space N»)
    рисуются медленно; один составной путь — в разы быстрее, а на вид это
    тот же шрифт DejaVu того же кегля. Свойство reveal (0..1) — доля
    показанных подписей по порядку (подписи «набегают» одна за другой).
    """
    DEFAULTS = {"reveal": 1.0}

    def __init__(self, items: Sequence[Tuple[float, float, str]], size: float = 9.0,
                 mono: bool = True, rot: int = 0, ha: str = "center", va: str = "center",
                 color=INK, weight: str = "normal", style: str = "normal", z: float = 4.0,
                 **props):
        """!
        @brief Переводит подписи в контуры.
        @details По высоте подписи выравниваются, как у matplotlib Text: по
        высоте строки «lp» (одинаковой для любых слов), а не по самим буквам.
        @param items Подписи: (x, y, текст) в координатах кадра.
        @param size Кегль, пт (при номинальном размере окна).
        @param mono Моноширинный шрифт.
        @param rot Поворот: 0 или 90 градусов.
        @param ha Выравнивание по x: 'left' | 'center' | 'right' (после поворота).
        @param va Выравнивание по y: 'top' | 'center' | 'bottom' (после поворота).
        @param color Цвет.
        @param weight Насыщенность: 'normal' | 'bold'.
        @param style Начертание: 'normal' | 'italic'.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(0.0, 0.0, fc=color, ec="none", lw=0.0, z=z, **props)
        fp = FontProperties(family="DejaVu Sans Mono" if mono else "DejaVu Sans", size=size,
                            weight=weight, style=style)
        k = 1.0 / PT_PER_UNIT
        t2p = TextToPath()
        _, h, d = (v * k for v in t2p.get_text_width_height_descent("lp", fp, ismath=False))
        verts, codes, self._ends = [], [], []
        total = 0
        for x, y, s in items:
            w = t2p.get_text_width_height_descent(s, fp, ismath=False)[0] * k
            tp = TextPath((0.0, 0.0), s, prop=fp)
            v = tp.vertices * k
            box = (0.0, w, -d, h - d)
            if rot == 90:
                v = np.c_[-v[:, 1], v[:, 0]]
                box = (-(h - d), d, 0.0, w)
            dx = {"left": -box[0], "right": -box[1]}.get(ha, -(box[0] + box[1]) / 2)
            dy = {"bottom": -box[2], "top": -box[3]}.get(va, -(box[2] + box[3]) / 2)
            verts.append(v + np.array([x + dx, y + dy]))
            codes.append(tp.codes)
            total += len(v)
            self._ends.append(total)
        self._verts = np.vstack(verts) if verts else np.zeros((0, 2))
        self._codes = np.concatenate(codes) if codes else np.zeros(0, dtype=np.uint8)

    def geometry(self, t: float):
        """!
        @brief Контуры показанных подписей.
        @param t Время.
        @return (вершины, коды) или None.
        """
        n = int(math.ceil(len(self._ends) * float(self.val("reveal", t)) - 1e-9))
        if n <= 0:
            return None
        e = self._ends[min(n, len(self._ends)) - 1]
        return self._verts[:e], self._codes[:e]

    def reveal_in(self, t: float, dur: float = 1.2) -> "_GlyphText":
        """!
        @brief Подписи появляются одна за другой.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        if "reveal" not in self.tweens:
            self.p0["reveal"] = 0.0
        if "alpha" not in self.tweens:
            self.p0["alpha"] = 0.0
            self.set(t, alpha=1.0)
        return self.to(t, dur, "linear", reveal=1.0)


class _GLabel(_GlyphText):
    """!
    @brief Одна неподвижная надпись контурами букв (быстрая замена Text).
    @details Точка привязки — сама надпись, поэтому pulse и scale
    увеличивают её на месте, а внутри группы она едет вместе с группой.
    Цвет — свойство fc (у Text — color).
    """

    def __init__(self, x: float, y: float, text: str, size: float = 9.5, mono: bool = False,
                 ha: str = "center", va: str = "center", color=INK, weight: str = "normal",
                 style: str = "normal", z: float = 4.0, **props):
        """!
        @brief Создаёт надпись.
        @param x Позиция.
        @param y Позиция.
        @param text Текст (одна строка, без формул).
        @param size Кегль, пт.
        @param mono Моноширинный шрифт.
        @param ha Выравнивание по горизонтали.
        @param va Выравнивание по вертикали.
        @param color Цвет.
        @param weight Насыщенность.
        @param style Начертание.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__([(0.0, 0.0, text)], size=size, mono=mono, ha=ha, va=va, color=color,
                         weight=weight, style=style, z=z, **props)
        self.p0["x"], self.p0["y"] = float(x), float(y)
        ## @brief Текст надписи.
        self.text = text


## @brief Свойства Text, которые умеет _GLabel (color → fc).
_GLYPH_PROPS = {"alpha", "x", "y", "scale", "pulse", "color"}


def _glyphify(scene: Scene) -> int:
    """!
    @brief Заменяет неподвижные надписи сцены на контурные (_GLabel).
    @details Полная перерисовка кадра matplotlib тратит больше всего времени
    на растеризацию букв Text (около 0.05 мс на букву). Контур тех же букв
    одним путём рисуется в 10–20 раз быстрее, а на вид это тот же шрифт.
    Заменяются только простые надписи: одна строка без формул, текст и
    кегль не меняются (анимации alpha, x, y, scale, pulse и цвета
    переносятся). Не трогаются подписи для зрителя и шапка кадра
    (z ≥ 25), надписи плашек Box (их проверяет check()) и надписи,
    которым разрешено перекрытие. Вызывается в конце build().
    @param scene Сцена.
    @return Сколько надписей заменено.
    """
    count = 0

    def visit(group: Group) -> None:
        nonlocal count
        if isinstance(group, Box):
            return
        for i, ch in enumerate(group.children):
            if isinstance(ch, Group):
                visit(ch)
                continue
            if type(ch) is not Text or ch.z >= 25 or ch.allow_overlap:
                continue
            s = ch.p0.get("text")
            if not isinstance(s, str) or not s.strip() or "\n" in s or "$" in s:
                continue
            if set(ch.tweens) - _GLYPH_PROPS or float(ch.p0.get("rot", 0.0)) != 0.0 \
                    or float(ch.p0.get("reveal", 1.0)) < 1.0:
                continue
            g = _GLabel(float(ch.p0["x"]), float(ch.p0["y"]), s, size=float(ch.p0["size"]),
                        mono=ch.mono, ha=ch.ha, va=ch.va, color=ch.p0["color"],
                        weight=ch.weight, style=ch.style, z=ch.z)
            for key in ("alpha", "scale", "pulse"):
                g.p0[key] = ch.p0.get(key, g.p0.get(key))
            g.tweens = {("fc" if k == "color" else k): list(v) for k, v in ch.tweens.items()}
            g._end = ch.end()
            group.children[i] = g
            count += 1

    visit(scene.root)
    return count


class _Segs(_PathActor):
    """!
    @brief Набор отрезков одним путём (деления шкал, короткие засечки).
    """

    def __init__(self, segs: Sequence[Tuple[float, float, float, float]], color="#5f6b7a",
                 lw: float = 0.8, z: float = 2.6, **props):
        """!
        @brief Создаёт отрезки.
        @param segs Отрезки (x0, y0, x1, y1) в координатах кадра.
        @param color Цвет.
        @param lw Толщина, пт.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(0.0, 0.0, fc="none", ec=color, lw=lw, fill=False, z=z, **props)
        s = np.asarray(segs, dtype=float).reshape(-1, 4)
        self._v = s.reshape(-1, 2)
        self._c = np.tile(np.array([Path.MOVETO, Path.LINETO], dtype=np.uint8), len(s))

    def geometry(self, t: float):
        """!
        @brief Отрезки.
        @param t Время.
        @return (вершины, коды) или None.
        """
        return (self._v, self._c) if len(self._v) else None


def _col_layout(orders: Sequence[np.ndarray], n_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """!
    @brief Где стоит каждый WAP в каждом варианте порядка столбцов.
    @details Позиция — центр столбца в долях ширины карты, ширина — 1/число
    столбцов. WAP, которого в варианте нет, «прячется» у правого края с
    нулевой шириной (так при снятии флажка новые столбцы выезжают справа).
    @param orders Варианты: номера WAP слева направо.
    @param n_id Всего WAP.
    @return (позиции F x n_id, ширины F x n_id).
    """
    pos = np.ones((len(orders), n_id))
    wid = np.zeros((len(orders), n_id))
    for f, o in enumerate(orders):
        o = np.asarray(o, dtype=int)
        m = max(1, o.size)
        pos[f, o] = (np.arange(o.size) + 0.5) / m
        wid[f, o] = 1.0 / m
    return pos, wid


def _col_state(pos: np.ndarray, wid: np.ndarray, k: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """!
    @brief Положения столбцов между вариантами порядка (k дробное).
    @param pos Позиции (F x n_id).
    @param wid Ширины (F x n_id).
    @param k Номер варианта, дробная часть — доля пути к следующему.
    @return (позиции, ширины, номер ближайшего следующего варианта).
    """
    f0 = int(min(max(math.floor(k), 0), len(pos) - 1))
    f1 = min(f0 + 1, len(pos) - 1)
    u = min(max(k - f0, 0.0), 1.0)
    return pos[f0] + (pos[f1] - pos[f0]) * u, wid[f0] + (wid[f1] - wid[f0]) * u, f1


class _ColumnMorph(Actor):
    """!
    @brief Тепловая карта, у которой столбцы-WAP переезжают при смене порядка.
    @details Цвета каждой клетки — настоящие (картинка ex.hm_variants,
    разложенная по номерам WAP). Варианты порядка — те, что вернул
    ClassHeatmapBuilder.build() при разных флажке и сортировке. Свойство k
    (дробное) плавно переводит карту от варианта к варианту: каждый столбец
    едет на своё новое место. При целом k картинка совпадает с вариантом.
    Свойства: x, y (центр), w, h, k, alpha.
    """
    DEFAULTS = {"k": 0.0, "w": 4.0, "h": 3.0}

    def __init__(self, x: float, y: float, w: float, h: float, colors: np.ndarray,
                 orders: Sequence[np.ndarray], px: int = 520, gap="#ffffff", z: float = 1.8,
                 **props):
        """!
        @brief Создаёт карту.
        @param x Центр.
        @param y Центр.
        @param w Ширина.
        @param h Высота.
        @param colors RGBA uint8 (строки x все WAP), столбец j — WAP номер j.
        @param orders Варианты порядка столбцов (номера WAP слева направо).
        @param px Ширина картинки в пикселях.
        @param gap Цвет промежутков между едущими столбцами.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, w=w, h=h, **props)
        n_id = colors.shape[1]
        g = np.array([int(round(v * 255)) for v in rgba(gap)], dtype=np.uint8)
        self._cols = np.concatenate([colors, np.tile(g, (colors.shape[0], 1, 1))], axis=1)
        self._n_id, self._px = n_id, px
        self._pos, self._wid = _col_layout(orders, n_id)
        self._orders = [np.asarray(o, dtype=int) for o in orders]
        self._key = None
        self._im = None

    def frame(self, k: float) -> np.ndarray:
        """!
        @brief Картинка карты при данном k.
        @param k Номер варианта (дробный).
        @return RGBA uint8.
        """
        pos, wid, f1 = _col_state(self._pos, self._wid, k)
        x0 = np.round((pos - wid / 2) * self._px).astype(int)
        x1 = np.round((pos + wid / 2) * self._px).astype(int)
        x1 = np.where((wid * self._px > 0.35) & (x1 <= x0), x0 + 1, x1)
        x0, x1 = np.clip(x0, 0, self._px), np.clip(x1, 0, self._px)
        idx = np.full(self._px, self._n_id, dtype=int)
        f0 = int(min(max(math.floor(k), 0), len(self._orders) - 1))
        drawn = set()
        for o in (self._orders[f0], self._orders[f1]):
            for j in o:
                if j in drawn:
                    continue
                drawn.add(j)
                if x1[j] > x0[j]:
                    idx[x0[j]:x1[j]] = j
        return self._cols[:, idx]

    def mount(self, ax) -> None:
        """!
        @brief Создаёт AxesImage.
        @param ax Оси.
        """
        self._im = ax.imshow(self.frame(float(self.p0["k"])), extent=(0, 1, 0, 1),
                             interpolation="nearest", aspect="auto", zorder=self.z,
                             origin="upper")
        self._key = None
        self.artists = [self._im]

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет картинку, положение и прозрачность.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        if a < 0.003:
            self._im.set_visible(False)
            return
        k = round(float(self.val("k", t)), 3)
        if k != self._key:
            self._im.set_data(self.frame(k))
            self._key = k
        s = self.sizef(t, ctx)
        w, h = float(self.val("w", t)) * s, float(self.val("h", t)) * s
        X, Y = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        self._im.set_visible(True)
        self._im.set_extent((X - w / 2, X + w / 2, Y - h / 2, Y + h / 2))
        self._im.set_alpha(a)


class _BarMorph(_PathActor):
    """!
    @brief Столбики долей обнаружения, которые едут вместе со столбцами карты.
    @details Высота столбика — доля этого WAP (одна и та же при любом порядке),
    место — как у столбца карты в варианте k (см. _ColumnMorph).
    """
    DEFAULTS = {"k": 0.0, "grow": 1.0}

    def __init__(self, x: float, y: float, w: float, h: float, freq: np.ndarray,
                 orders: Sequence[np.ndarray], color=BAR_BLUE, z: float = 2.5, **props):
        """!
        @brief Создаёт полоску.
        @param x Левый край.
        @param y Нижний край.
        @param w Ширина.
        @param h Высота (доля 1.0).
        @param freq Доли обнаружения по номерам WAP.
        @param orders Варианты порядка столбцов.
        @param color Цвет.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(x, y, fc=color, z=z, **props)
        self.w, self.h = w, h
        self.freq = np.asarray(freq, dtype=float)
        self._pos, self._wid = _col_layout(orders, self.freq.size)

    def geometry(self, t: float):
        """!
        @brief Прямоугольники столбиков в момент t.
        @param t Время.
        @return (вершины, коды) или None.
        """
        pos, wid, _ = _col_state(self._pos, self._wid, float(self.val("k", t)))
        hv = self.freq * float(self.val("grow", t))
        keep = (hv > 1e-4) & (wid > 1e-6)
        if not keep.any():
            return None
        x0 = (pos - wid / 2)[keep] * self.w
        x1 = (pos + wid / 2)[keep] * self.w
        return _rects(x0, np.zeros(int(keep.sum())), x1, hv[keep] * self.h)


# ----------------------------------------------------------------------------
# Небольшие помощники анимации
# ----------------------------------------------------------------------------

def _trim(pts: Sequence[Tuple[float, float]], a: float, b: float) -> List[Tuple[float, float]]:
    """!
    @brief Обрезает ломаную: a единиц с начала и b с конца.
    @param pts Точки.
    @param a Обрезка в начале.
    @param b Обрезка в конце.
    @return Новые точки.
    """
    p = np.asarray(pts, dtype=float)
    seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    cum = np.r_[0.0, np.cumsum(seg)]
    L = cum[-1]
    a, b = min(a, L * 0.45), min(b, L * 0.45)

    def at(s: float) -> Tuple[float, float]:
        return (float(np.interp(s, cum, p[:, 0])), float(np.interp(s, cum, p[:, 1])))

    inner = [tuple(q) for q, c in zip(p, cum) if a < c < L - b]
    return [at(a)] + inner + [at(L - b)]


def _send(scene: Scene, pts: Sequence[Tuple[float, float]], t: float, text: Optional[str] = None,
          color=FLOW, lw: float = 2.2, curve: float = 0.0, dur: float = 1.0, size: float = 10.0,
          kind: str = "token", keep: float = 1.4, trim: Tuple[float, float] = (0.35, 0.35),
          label: Optional[str] = None, label_off: float = 0.22, label_size: float = 10.0,
          label_at: float = 0.5, dashed: bool = False, head: float = 0.18,
          along: Optional[Sequence[Tuple[float, float]]] = None) -> Tuple[Arrow, Optional[Token]]:
    """!
    @brief Стрелка-«труба» и посылка с данными, которая едет по ней.
    @details Стрелка прорисовывается с момента t, посылка выезжает чуть позже
    и исчезает в конце пути; стрелка гаснет через keep секунд после прибытия.
    @param scene Сцена.
    @param pts Точки пути.
    @param t Начало.
    @param text Текст посылки (None — без посылки).
    @param color Цвет стрелки.
    @param lw Толщина.
    @param curve Изгиб (для двух точек).
    @param dur Время пути посылки.
    @param size Кегль посылки.
    @param kind Роль посылки (token, event…).
    @param keep Сколько секунд держать стрелку после прибытия (<0 — не гасить).
    @param trim Сколько единиц пути не проезжать в начале и в конце.
    @param label Подпись у стрелки.
    @param label_off Смещение подписи.
    @param label_size Кегль подписи.
    @param label_at Положение подписи вдоль пути.
    @param dashed Пунктир.
    @param head Длина наконечника.
    @param along Свой путь посылки (None — по стрелке); trim применяется к нему.
    @return (стрелка, посылка или None).
    """
    arr = scene.add(Arrow(pts, color=color, lw=lw, curve=curve, head=head, label=label,
                          label_off=label_off, label_size=label_size, label_at=label_at,
                          dashed=dashed, z=6.5))
    arr.draw(t, 0.55)
    tok = None
    if text:
        path = _trim(list(along) if along is not None else arr.points(), *trim)
        tok = scene.add(Token(path[0][0], path[0][1], text, size=size, kind=kind, z=7.5))
        tok.show(t + 0.15, 0.25)
        tok.along(t + 0.2, dur, path)
        tok.hide(t + 0.2 + dur, 0.3)
    if keep >= 0:
        arr.hide(t + 0.2 + dur + keep, 0.5)
    return arr, tok


class _Recipe:
    """!
    @brief Список шагов («рецепт») с подсветкой текущего шага.
    @details Строки — моноширинные; ещё не выполненные — серые, текущая —
    на жёлтой плашке, выполненные — тёмные.
    """

    def __init__(self, scene: Scene, x: float, y_top: float, w: float, lines: Sequence[str],
                 step: float = 0.42, size: float = 9.5, mono: bool = True):
        """!
        @brief Создаёт список.
        @param scene Сцена.
        @param x Левый край.
        @param y_top Центр первой строки.
        @param w Ширина плашки подсветки.
        @param lines Строки.
        @param step Шаг строк.
        @param size Кегль.
        @param mono Моноширинный шрифт.
        """
        self.scene, self.x, self.y_top, self.step, self.w = scene, x, y_top, step, w
        self.bar = scene.add(Rect(x - 0.08, y_top, w, step * 0.86, fc=STEP_FC, ec="#e2c25a",
                                  lw=1.0, r=0.06, anchor="ll", z=1.6))
        self.bar.p0["y"] = y_top - step * 0.43
        self.lines = [scene.add(Text(x, y_top - i * step, s, size=size, ha="left", mono=mono,
                                     color="#9aa1aa", z=2.2)) for i, s in enumerate(lines)]
        self._cur = None

    def show(self, t: float, stagger: float = 0.12) -> "_Recipe":
        """!
        @brief Строки появляются по очереди.
        @param t Начало.
        @param stagger Пауза между строками.
        @return self.
        """
        for i, ln in enumerate(self.lines):
            ln.show(t + i * stagger, 0.35)
        return self

    def go(self, t: float, i: int) -> "_Recipe":
        """!
        @brief Делает текущим шаг i (предыдущие — выполненные).
        @param t Момент.
        @param i Номер шага.
        @return self.
        """
        y = self.y_top - i * self.step - self.step * 0.43
        if self._cur is None:
            self.bar.set(t, y=y)
            self.bar.show(t, 0.35)
        else:
            self.bar.move(t, 0.45, y=y)
            self.lines[self._cur].to(t, 0.3, color=INK)
        self.lines[i].to(t, 0.3, color=INK)
        self._cur = i
        return self

    def hide(self, t: float) -> "_Recipe":
        """!
        @brief Прячет список.
        @param t Момент.
        @return self.
        """
        self.bar.hide(t, 0.4)
        for ln in self.lines:
            ln.hide(t, 0.4)
        return self


def _checkbox(win: Window, rx: float, ry: float, text: str, checked: bool = True,
              size: float = 9.5) -> SimpleNamespace:
    """!
    @brief Флажок ttk на макете окна: квадратик, галочка и надпись.
    @param win Окно.
    @param rx Левый край квадратика (относительно центра окна).
    @param ry Центр по высоте.
    @param text Надпись.
    @param checked Включён ли флажок.
    @param size Кегль.
    @return Пространство имён (box, tick, label, right — правый край надписи).
    """
    z = win.z + 0.3
    box = win.add(Rect(rx + 0.1, ry, 0.2, 0.2, fc="#ffffff", ec="#6b7480", lw=1.0, r=0.03, z=z))
    tick = win.add(Text(rx + 0.1, ry + 0.005, "✓", size=10, weight="bold", color="#2f6db3",
                        z=z + 0.1))
    if not checked:
        tick.p0["alpha"] = 0.0
    lab = win.add(Text(rx + 0.28, ry, text, size=size, ha="left", z=z))
    return SimpleNamespace(box=box, tick=tick, label=lab, right=rx + 0.28 + measure(text, size)[0])


class _HeatWin:
    """!
    @brief Макет окна HeatmapView («UJIndoorLoc — heatmap RSSI класса»).
    @details Те же надписи, что в views/heatmap_view.py: ◀ ▶, флажок
    «только WAP, видимые в классе», «Сортировка WAP:» со списком,
    «PNG всех классов…», внизу строка состояния. При узком окне панель
    в две строки (упрощение). canvas — область полотна в координатах кадра.
    """

    def __init__(self, scene: Scene, x: float, y: float, w: float, h: float,
                 two_rows: bool = True, size: float = 9.5, combo_w: float = 2.7,
                 sort_mode: str = "mean", z: float = 1.0):
        """!
        @brief Строит макет.
        @param scene Сцена.
        @param x Центр окна.
        @param y Центр окна.
        @param w Ширина.
        @param h Высота.
        @param two_rows Панель в две строки.
        @param size Кегль виджетов.
        @param combo_w Ширина списка сортировки.
        @param sort_mode Режим в списке.
        @param z Порядок наложения окна.
        """
        self.x, self.y, self.w, self.h = x, y, w, h
        win = scene.add(Window(x, y, w, h, "UJIndoorLoc — heatmap RSSI класса", size=10, z=z))
        self.win = win
        top = win.top()
        left = -w / 2 + 0.15
        ry1 = top - 0.27
        self.prev = win.button("◀", left + 0.21, ry1, w=0.42, size=size)
        self.next = win.button("▶", left + 0.68, ry1, w=0.42, size=size)
        self.chk = _checkbox(win, left + 1.06, ry1, "только WAP, видимые в классе", True, size)
        png_w = measure("PNG всех классов…", size)[0] + 0.32
        self.png = win.button("PNG всех классов…", w / 2 - 0.15 - png_w / 2, ry1, w=png_w, size=size)
        if two_rows:
            ry2 = ry1 - 0.44
            sx = left
        else:
            ry2 = ry1
            sx = self.chk.right + 0.3
        self.sort_lab = win.add(Text(sx, ry2, "Сортировка WAP:", size=size, ha="left",
                                     z=win.z + 0.3))
        cx = sx + measure("Сортировка WAP:", size)[0] + 0.1 + combo_w / 2
        self.combo = win.combo(_sort_label(sort_mode), cx, ry2, w=combo_w, size=size)
        self.combo_x, self.combo_y, self.combo_w = cx, ry2, combo_w
        bar_bottom = ry2 - 0.25
        self.status = win.add(Text(-w / 2 + 0.2, -h / 2 + 0.2, "", size=9, ha="left",
                                   color="#3b4250", z=win.z + 0.3))
        win.add(Arrow([(-w / 2 + 0.05, -h / 2 + 0.4), (w / 2 - 0.05, -h / 2 + 0.4)],
                      color="#d4d8de", lw=0.8, head=0, z=win.z + 0.2))
        self._status_set = False
        ## @brief Полотно (x0, y0, x1, y1) в координатах кадра.
        self.canvas = (x - w / 2 + 0.1, y - h / 2 + 0.45, x + w / 2 - 0.1, y + bar_bottom - 0.04)

    def at(self, rx: float, ry: float) -> Tuple[float, float]:
        """!
        @brief Перевод координат окна в координаты кадра.
        @param rx Относительно центра окна.
        @param ry Относительно центра окна.
        @return (x, y).
        """
        return self.x + rx, self.y + ry

    def widget_xy(self, name: str) -> Tuple[float, float]:
        """!
        @brief Центр виджета в координатах кадра.
        @param name prev | next | chk | combo | png.
        @return (x, y).
        """
        if name == "chk":
            b = self.chk.box
            return self.at(float(b.p0["x"]), float(b.p0["y"]))
        if name == "combo":
            return self.at(self.combo_x, self.combo_y)
        b = getattr(self, name)
        return self.at(float(b.p0["x"]), float(b.p0["y"]))

    def show(self, t: float, stagger: float = 0.15) -> "_HeatWin":
        """!
        @brief Окно появляется, затем по очереди — виджеты панели.
        @param t Начало.
        @param stagger Пауза между виджетами.
        @return self.
        """
        self.win.show(t, 0.45)
        items = [self.prev, self.next, self.chk.box, self.chk.tick, self.chk.label,
                 self.sort_lab, self.combo, self.png]
        for k, it in enumerate(items):
            it.show(t + 0.35 + stagger * k, 0.35)
        return self

    def set_status(self, t: float, text: str, dur: float = 0.6) -> "_HeatWin":
        """!
        @brief Новый текст строки состояния (печатной машинкой).
        @param t Момент.
        @param text Текст.
        @param dur Длительность смены.
        @return self.
        """
        st = self.status
        if not self._status_set:
            st.set(t, text=text)
            st.p0["reveal"] = 0.0
            st.to(t, dur, "linear", reveal=1.0)
            self._status_set = True
        else:
            st.change(t, text, 0.4)
        return self


class _HeatFigure:
    """!
    @brief Рисунок ClassHeatmapRenderer.draw() из акторов: заголовок, полоска
    долей, карта, цветовая шкала с делениями, границы и подписи помещений,
    подписи осей.
    @details Карта — настоящая картинка ex.hm_rgba (те же цвета, что imshow
    в программе), полоска долей — _BarStrip по data.freq, белые линии — по
    RssiStatistics.group_runs. full=True — подробный вид, как в большом окне:
    подписи WAP под картой (по правилу _draw_x_labels), «Space N» слева,
    подписи осей и шкалы. Подписи WAP и помещений — _GlyphText (быстро).
    """

    def __init__(self, scene: Scene, box: Tuple[float, float, float, float], rgba_img: np.ndarray,
                 freqs: Sequence[Sequence[float]], title: str, xlabel: str,
                 groups: Sequence[Tuple[int, int, int]], n_rows: int, full: bool = False,
                 names: Optional[Sequence[str]] = None, ticks: Optional[Sequence[int]] = None,
                 z: float = 1.8):
        """!
        @brief Создаёт акторов рисунка (невидимыми).
        @param scene Сцена.
        @param box Область (x0, y0, x1, y1) в координатах кадра.
        @param rgba_img Картинка карты (строки x столбцы x 4).
        @param freqs Наборы долей для полоски (первый — текущий).
        @param title Заголовок над полоской.
        @param xlabel Подпись оси X.
        @param groups Полосы помещений [(SPACEID, начало, конец)].
        @param n_rows Число строк карты.
        @param full Подробный вид.
        @param names Имена WAP столбцов (для подписей при full).
        @param ticks Деления шкалы, дБм (None — по размеру).
        @param z Порядок наложения.
        """
        self.scene = scene
        x0, y0, x1, y1 = box
        self.full = full
        title_h = 0.34
        bottom = 0.95 if full else 0.3
        left = 1.55 if full else 0.15
        right = 1.15 if full else 0.62
        hgap = 0.06
        avail = (y1 - y0) - title_h - bottom - hgap
        strip_h = avail / 6.0
        map_h = avail - strip_h
        self.mx0, self.mx1 = x0 + left, x1 - right
        self.my0 = y0 + bottom
        self.my1 = self.my0 + map_h
        self.sy0 = self.my1 + hgap
        self.sy1 = self.sy0 + strip_h
        mw = self.mx1 - self.mx0
        self.n_rows = n_rows
        self.n_cols = rgba_img.shape[1]
        cx, cy = (self.mx0 + self.mx1) / 2, (self.my0 + self.my1) / 2
        add = scene.add
        self.title = add(Text((self.mx0 + self.mx1) / 2, y1 - title_h / 2, title,
                              size=10 if full else 9.5, z=z + 0.3))
        self.title.p0["alpha"] = 0.0
        self.strip_frame = add(Rect(self.mx0, self.sy0, mw, strip_h, fc="#ffffff", ec="#b9c0ca",
                                    lw=0.8, r=0.0, anchor="ll", z=z - 0.05))
        self.strip = self._make_strip(freqs, mw, strip_h, z + 0.1)
        self.strip_frame.p0["alpha"] = 0.0
        self.strip.p0["alpha"] = 0.0
        self.map_frame = add(Rect(self.mx0, self.my0, mw, map_h, fc="#ffffff", ec="#9aa1aa",
                                  lw=0.8, r=0.0, anchor="ll", z=z - 0.05))
        self.map_frame.p0["alpha"] = 0.0
        self.map = self._make_map(rgba_img, cx, cy, mw, map_h, z)
        self.map.p0["alpha"] = 0.0
        cbw = 0.16
        self.cb_x = self.mx1 + 0.12
        grad = matplotlib.colormaps[config.HEAT_CMAP](np.linspace(1, 0, 256))[:, None, :]
        self.cbar = add(Img(_u8(grad), self.cb_x + cbw / 2, cy, cbw, map_h, z=z))
        self.cbar.p0["alpha"] = 0.0
        lo, hi = config.HEAT_RSSI_RANGE
        if ticks is None:
            ticks = [-100, -80, -60, -40, -20, 0] if (full or map_h > 2.4) else [-100, -50, 0]
        self.cb_ticks = []
        marks = []
        for v in ticks:
            yy = self.my0 + (v - lo) / (hi - lo) * map_h
            tx = add(Text(self.cb_x + cbw + 0.09, yy, _fmt_rssi(v), size=9, ha="left", z=z + 0.3))
            tx.p0["alpha"] = 0.0
            self.cb_ticks.append(tx)
            marks.append((self.cb_x + cbw, yy, self.cb_x + cbw + 0.06, yy))
        self.cb_marks = add(_Segs(marks, color="#3b4250", lw=0.8, z=z + 0.2))
        self.cb_marks.p0["alpha"] = 0.0
        self.cb_label = None
        if full:
            self.cb_label = add(Text(self.cb_x + cbw + 0.75, cy, "RSSI, дБм (серый — не обнаружен)",
                                     size=9, rot=90, z=z + 0.3))
            self.cb_label.p0["alpha"] = 0.0
        self.xlabel = add(Text(cx, y0 + 0.13, xlabel, size=9, z=z + 0.3))
        self.xlabel.p0["alpha"] = 0.0
        self.lines, self.space_labels, self.y_marks = self._groups(groups, z)
        self.ylabel = None
        self.strip_label = None
        self.xticks: Optional[_GlyphText] = None
        self.x_marks: Optional[_Segs] = None
        self.tick_step, self.tick_shown = 1, []
        if full:
            self.ylabel = add(Text(x0 + 0.12, cy, "точки класса (по SpaceID)", size=9, rot=90,
                                   z=z + 0.3))
            self.ylabel.p0["alpha"] = 0.0
            self.strip_label = add(Text(self.mx0 - 0.08, (self.sy0 + self.sy1) / 2, "доля\nточек",
                                        size=9, ha="right", z=z + 0.3, ls=1.0))
            self.strip_label.p0["alpha"] = 0.0
            if names is not None:
                self.xticks, self.x_marks = self._wap_ticks(names, z)
        self.extra: List[Actor] = []

    def _make_map(self, rgba_img: np.ndarray, cx: float, cy: float, w: float, h: float,
                  z: float) -> Actor:
        """!
        @brief Актор карты (переопределяется в _MorphFigure).
        @param rgba_img Картинка.
        @param cx Центр.
        @param cy Центр.
        @param w Ширина.
        @param h Высота.
        @param z Порядок наложения.
        @return Актор.
        """
        return self.scene.add(Img(_u8(rgba_img), cx, cy, w, h, z=z))

    def _make_strip(self, freqs: Sequence[Sequence[float]], w: float, h: float,
                    z: float) -> Actor:
        """!
        @brief Актор полоски долей (переопределяется в _MorphFigure).
        @param freqs Наборы долей.
        @param w Ширина.
        @param h Высота.
        @param z Порядок наложения.
        @return Актор.
        """
        return self.scene.add(_BarStrip(self.mx0, self.sy0, w, h, freqs, z=z))

    def ypos(self, r: float) -> float:
        """!
        @brief Координата y кадра для строки карты r (верх — строка 0).
        @param r Номер строки (дробный — граница).
        @return y.
        """
        return self.my1 - r / self.n_rows * (self.my1 - self.my0)

    def xpos(self, c: float) -> float:
        """!
        @brief Координата x кадра для столбца карты c (центр — c + 0.5).
        @param c Номер столбца (дробный).
        @return x.
        """
        return self.mx0 + c / self.n_cols * (self.mx1 - self.mx0)

    def _groups(self, groups, z: float):
        """!
        @brief Белые линии между помещениями, подписи «Space N» и засечки (прорежённые).
        @details Как _draw_row_groups: линия на каждой границе group_runs,
        подпись — посередине полосы. Подписи, которые на экране налезли бы
        друг на друга, пропускаются.
        @param groups [(SPACEID, начало, конец)].
        @param z Порядок наложения.
        @return (линии или None, подписи или None, засечки или None).
        """
        if len(groups) < 2:
            return None, None, None
        ys = [self.ypos(a) - self.my0 for _sp, a, _e in groups[1:]]
        lines = self.scene.add(_HLines(self.mx0, self.my0, self.mx1 - self.mx0, ys,
                                       lw=1.0 if self.full else 0.8, z=z + 0.05))
        lines.p0["alpha"] = 0.0
        if not self.full:
            return lines, None, None
        items, segs = [], []
        last = 1e9
        for sp, a, e in groups:
            yy = self.ypos((a + e) / 2.0)
            if last - yy < 0.215:
                continue
            items.append((self.mx0 - 0.1, yy, f"Space {sp}"))
            segs.append((self.mx0 - 0.06, yy, self.mx0, yy))
            last = yy
        labels = self.scene.add(_GlyphText(items, size=9, mono=False, ha="right", z=z + 0.3))
        labels.p0["alpha"] = 0.0
        marks = self.scene.add(_Segs(segs, color="#3b4250", lw=0.8, z=z + 0.2))
        marks.p0["alpha"] = 0.0
        return lines, labels, marks

    def _wap_ticks(self, names: Sequence[str], z: float) -> Tuple[_GlyphText, _Segs]:
        """!
        @brief Подписи WAP под картой по правилу _draw_x_labels и засечки.
        @details Не больше 60 столбцов — все; иначе каждый
        ceil(n / 40)-й. Если на экране презентации подписи всё равно
        налезают, берётся каждая вторая из них.
        @param names Имена WAP в порядке столбцов.
        @param z Порядок наложения.
        @return (подписи, засечки).
        """
        n = len(names)
        self.tick_step = 1 if n <= 60 else int(np.ceil(n / 40))
        ticks = list(range(0, n, self.tick_step))
        mw = self.mx1 - self.mx0
        while len(ticks) > 1 and mw / n * (ticks[1] - ticks[0]) < 0.2:
            ticks = ticks[::2]
        self.tick_shown = ticks
        items = [(self.xpos(k + 0.5), self.my0 - 0.1, names[k]) for k in ticks]
        segs = [(self.xpos(k + 0.5), self.my0, self.xpos(k + 0.5), self.my0 - 0.06) for k in ticks]
        labels = self.scene.add(_GlyphText(items, size=9, mono=True, rot=90, va="top", z=z + 0.3))
        labels.p0["alpha"] = 0.0
        marks = self.scene.add(_Segs(segs, color="#3b4250", lw=0.8, z=z + 0.2))
        marks.p0["alpha"] = 0.0
        return labels, marks

    def axes(self) -> List[Actor]:
        """!
        @brief Рамки осей (полоска, карта).
        @return Акторы.
        """
        return [self.strip_frame, self.map_frame]

    def content(self) -> List[Actor]:
        """!
        @brief То, что меняется при смене класса: заголовок, полоска, карта, линии.
        @return Акторы.
        """
        out = [self.title, self.strip, self.map]
        for a in (self.lines, self.space_labels):
            if a is not None:
                out.append(a)
        return out

    def show_all(self, t: float, dur: float = 1.6) -> "_HeatFigure":
        """!
        @brief Весь рисунок появляется за dur секунд (компактный показ).
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        for a in self.axes():
            a.show(t, 0.4)
        self.title.show(t, 0.4)
        self.map.show(t + 0.2, dur * 0.6)
        self.strip.show(t + 0.2, 0.3)
        if isinstance(self.strip, _BarStrip):
            self.strip.grow_in(t + 0.3, dur * 0.8)
        self.cbar.show(t + 0.3, 0.5)
        self.cb_marks.show(t + 0.3, 0.5)
        for tx in self.cb_ticks:
            tx.show(t + 0.4, 0.4)
        self.xlabel.show(t + 0.5, 0.4)
        if self.lines is not None:
            self.lines.show(t + dur * 0.6, 0.1)
            self.lines.draw_in(t + dur * 0.6, 0.6)
        for a in (self.space_labels, self.y_marks):
            if a is not None:
                a.show(t + dur * 0.7, 0.4)
        for a in (self.ylabel, self.strip_label, self.cb_label, self.xticks, self.x_marks):
            if a is not None:
                a.show(t + 0.5, 0.4)
        return self

    def show_content(self, t: float, dur: float = 1.4) -> "_HeatFigure":
        """!
        @brief Появляется только содержимое (рамки и шкала уже есть).
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        self.title.show(t, 0.4)
        self.map.show(t, dur * 0.6)
        self.strip.show(t, 0.2)
        if isinstance(self.strip, _BarStrip):
            self.strip.grow_in(t + 0.1, dur * 0.8)
        if self.lines is not None:
            self.lines.show(t + dur * 0.5, 0.1)
            self.lines.draw_in(t + dur * 0.5, 0.6)
        return self

    def all_actors(self) -> List[Actor]:
        """!
        @brief Все акторы рисунка.
        @return Список.
        """
        out = [self.title, self.strip_frame, self.strip, self.map_frame, self.map, self.cbar,
               self.cb_marks, self.xlabel] + self.cb_ticks + self.extra
        for a in (self.cb_label, self.ylabel, self.strip_label, self.lines, self.space_labels,
                  self.y_marks, self.xticks, self.x_marks):
            if a is not None:
                out.append(a)
        return out

    def hide_all(self, t: float, dur: float = 0.5) -> "_HeatFigure":
        """!
        @brief Прячет весь рисунок.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        for a in self.all_actors():
            a.hide(t, dur)
        return self


class _MorphFigure(_HeatFigure):
    """!
    @brief Тот же рисунок, но карта и столбики умеют менять порядок столбцов.
    @details Карта — _ColumnMorph, полоска — _BarMorph; варианты — настоящие
    результаты build() при разных флажке и сортировке (ex.hm_variants).
    morph(t, f) плавно переводит рисунок к варианту f.
    """

    def __init__(self, scene: Scene, box: Tuple[float, float, float, float], colors: np.ndarray,
                 freq: np.ndarray, orders: Sequence[np.ndarray], title: str, xlabel: str,
                 groups: Sequence[Tuple[int, int, int]], n_rows: int,
                 ticks: Optional[Sequence[int]] = None, z: float = 1.8):
        """!
        @brief Создаёт рисунок.
        @param scene Сцена.
        @param box Область (x0, y0, x1, y1).
        @param colors RGBA uint8 (строки x все WAP), столбец j — WAP номер j.
        @param freq Доли обнаружения по номерам WAP.
        @param orders Варианты порядка столбцов.
        @param title Заголовок.
        @param xlabel Подпись оси X.
        @param groups Полосы помещений.
        @param n_rows Число строк карты.
        @param ticks Деления шкалы, дБм.
        @param z Порядок наложения.
        """
        self._colors, self._freq, self._orders = colors, freq, orders
        super().__init__(scene, box, colors, [freq], title, xlabel, groups, n_rows, ticks=ticks,
                         z=z)

    def _make_map(self, rgba_img, cx, cy, w, h, z) -> Actor:
        """!
        @brief Карта с переезжающими столбцами.
        @param rgba_img Не используется (цвета — из colors).
        @param cx Центр.
        @param cy Центр.
        @param w Ширина.
        @param h Высота.
        @param z Порядок наложения.
        @return _ColumnMorph.
        """
        return self.scene.add(_ColumnMorph(cx, cy, w, h, self._colors, self._orders, z=z))

    def _make_strip(self, freqs, w, h, z) -> Actor:
        """!
        @brief Столбики, которые едут вместе со столбцами.
        @param freqs Не используется (доли — из freq).
        @param w Ширина.
        @param h Высота.
        @param z Порядок наложения.
        @return _BarMorph.
        """
        return self.scene.add(_BarMorph(self.mx0, self.sy0, w, h, self._freq, self._orders, z=z))

    def morph(self, t: float, f: int, dur: float = 2.0) -> "_MorphFigure":
        """!
        @brief Плавный переход к варианту f.
        @param t Начало.
        @param f Номер варианта.
        @param dur Длительность.
        @return self.
        """
        self.map.to(t, dur, "inout", k=float(f))
        self.strip.to(t, dur, "inout", k=float(f))
        return self


# ----------------------------------------------------------------------------
# Сцена 1. Кнопка «Heatmap класса»
# ----------------------------------------------------------------------------

class HeatmapOpen(Scene):
    """!
    @brief Нажатие «Heatmap класса»: open_heatmap() → HeatmapController.open()
    → HeatmapView, __init__ (художник, команды, мышь, подписка) → refresh().
    """
    chapter = CHAPTER
    title = "Кнопка «Heatmap класса»"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        c = _prep(ex)
        b0, f0 = ex.b0, ex.f0
        add = self.add

        # --- главное окно (только панель) и действующие лица
        mw = add(Window(3.6, 7.05, 6.6, 1.5, "UJIndoorLoc — просмотр точек по помещениям", size=9))
        r1, r2 = 0.17, -0.3
        x = -3.15
        for lab, val, cw in (("Здание:", str(b0), 0.62), ("Этаж:", str(f0), 0.62),
                             ("Помещение:", config.ALL, 1.0)):
            lw_ = measure(lab, 9.5)[0]
            mw.label(lab, x, r1, size=9.5)
            mw.combo(val, x + lw_ + 0.08 + cw / 2, r1, w=cw, size=9.5)
            x += lw_ + 0.08 + cw + 0.22
        btns = {}
        x = -3.15
        for lab in ("Обновить", "Heatmap класса", "Эталон класса", "Исследование…"):
            bw = measure(lab, 9.5)[0] + 0.3
            btns[lab] = mw.button(lab, x + bw / 2, r2, w=bw, size=9.5)
            x += bw + 0.1
        hb = btns["Heatmap класса"]
        hb_x, hb_y = 3.6 + float(hb.p0["x"]), 7.05 + r2
        mc = add(Box(9.0, 7.3, 3.1, 0.72, "MainController", sub="open_heatmap()",
                     kind="controller", size=12))
        vm = add(Box(13.85, 7.3, 3.3, 0.72, "ViewerModel", sub=f"здание {b0}, этаж {f0}",
                     kind="model", size=12))
        for a in (mw, mc, vm):
            a.show(0.2, 0.5)

        t = 0.4
        self.say(t, 4.4, "Пользователь нажимает кнопку «Heatmap класса». Посмотрим, кто проснётся "
                         "и куда побегут данные.")
        cur = add(Cursor(6.2, 4.6))
        cur.show(0.6, 0.3)
        cur.go(1.0, 1.1, hb_x - 0.1, hb_y - 0.05)
        cur.click(2.25)
        hb.press(2.25)
        cur.hide(3.2, 0.4)

        # --- клик -> MainController.open_heatmap()
        t = 2.6
        self.code(t, 12.6, "main_controller.py · MainController.open_heatmap()")
        _send(self, [(hb_x, hb_y - 0.2), (hb_x, 6.12), (7.1, 6.12), (7.1, 7.15), (7.45, 7.15)],
              t, "клик", dur=1.0, keep=0.6, trim=(0.25, 0.1))
        mc.lit(t + 1.0, t + 2.6)
        t = 4.6
        self.say(t, 8.6, "Режиссёр главного окна MainController выполняет open_heatmap(). Сначала "
                         "sync_selection(): выбор из списков переписывается в модель.")
        mc.sub.change(t + 0.2, "sync_selection()")
        _send(self, [(10.2, 6.94), (12.65, 6.94)], t + 0.9, f"select({b0}, {f0}, None)",
              curve=-0.32, dur=1.1, size=9.5, keep=0.8, trim=(0.15, 0.15))
        vm.lit(t + 2.0, t + 3.6)
        vm.pulse(t + 2.0)

        # --- окна ещё нет -> HeatmapController.open(main)
        t = 8.8
        self.say(t, 12.6, "Окна тепловой карты ещё нет (self.heatmap — None), поэтому "
                          "вызывается HeatmapController.open(main).")
        mc.sub.change(t + 0.2, "heatmap is None → open()")
        mc.lit(t + 0.2, t + 1.8)
        hc = add(Box(11.4, 5.45, 3.5, 0.72, "HeatmapController", sub="open(main)",
                     kind="controller", size=12))
        hc.show(t + 1.6, 0.5)
        _send(self, [(9.95, 6.93), (9.95, 5.83)], t + 1.3, "open(main)", dur=0.9,
              keep=1.0, trim=(0.25, 0.5))
        hc.lit(t + 2.5, t + 4.0)

        hw = _HeatWin(self, 4.6, 3.65, 8.6, 4.9, two_rows=True, z=1.0)
        t = 12.8
        self.code(t, 17.2, "heatmap_controller.py · HeatmapController.open()")
        self.say(t, 17.2, "Сначала open() строит само окно HeatmapView: кнопки ◀ ▶, флажок, "
                          "список «Сортировка WAP», «PNG всех классов…» и строку состояния.")
        hc.sub.change(t, "HeatmapView(main.view.window)")
        _send(self, [(9.63, 5.3), (8.95, 5.0)], t + 0.2, None, keep=2.2, head=0.16)
        hw.show(t + 0.7, 0.16)

        # --- __init__: художник и помощник
        t = 17.4
        self.code(t, 31.4, "heatmap_controller.py · HeatmapController.__init__()")
        self.say(t, 22.0, "Дальше работает __init__. Режиссёр заводит художника "
                          "ClassHeatmapRenderer, а у художника есть помощник‑счетовод "
                          "ClassHeatmapBuilder.")
        hc.sub.change(t + 0.1, "ClassHeatmapRenderer(ds)")
        rg = add(Group(0, 0))
        rr = rg.add(Rect(12.65, 3.6, 5.9, 1.45, fc=PALETTE["lib"][0], ec=PALETTE["lib"][1],
                         lw=1.6, r=0.14, z=2.0))
        rg.add(Text(12.65, 4.04, "renderer = ClassHeatmapRenderer(ds)", size=10.5, mono=True,
                    weight="bold", z=2.5))
        bld = rg.add(Box(12.65, 3.27, 5.3, 0.5, "self.builder = ClassHeatmapBuilder(ds)",
                         kind="lib", size=9.5, mono=True, weight="normal", fc="#f6f0fc", lw=1.2,
                         z=2.2))
        rg.p0["alpha"] = 0.0
        rg.show(t + 0.9, 0.5)
        bld.show(t + 2.2, 0.5)
        _send(self, [(11.4, 5.07), (11.4, 4.36)], t + 0.5, None, keep=3.0, head=0.16)
        rr.glow(t + 1.0)
        rr.unglow(t + 3.6)

        # --- bind_commands: поручения кнопкам
        t = 22.2
        self.say(t, 27.6, "bind_commands вешает на кнопки поручения: ◀ и ▶ — перейти к соседнему "
                          "классу, флажок и список — перерисовать, PNG — сохранить все классы.")
        hc.sub.change(t + 0.1, "bind_commands(…)")
        hc.lit(t + 0.1, t + 5.2)
        notes = [("◀  → main.step_class(-1)", ["prev"]), ("▶  → main.step_class(+1)", ["next"]),
                 ("флажок, список → refresh", ["chk", "combo"]),
                 ("PNG всех классов… → export_all", ["png"])]
        ny = 2.42
        note_txt = []
        for k, (s, wids) in enumerate(notes):
            tt = t + 0.6 + k * 1.1
            tx = add(Text(9.75, ny - k * 0.3, s, size=9.5, ha="left", mono=True, z=2.5))
            tx.type_on(tt, 0.7)
            tx.hide(t + 5.4, 0.4)
            note_txt.append(tx)
            for wname in wids:
                wx, wy = hw.widget_xy(wname)
                rw = 0.52 if wname in ("prev", "next") else (hw.combo_w + 0.08 if wname == "combo"
                                                             else 2.0)
                if wname == "chk":            # квадратик и вся надпись флажка
                    x0, x1 = wx - 0.17, hw.x + hw.chk.right + 0.1
                    wx, rw = (x0 + x1) / 2, x1 - x0
                ring = add(Rect(wx, wy, rw, 0.42, fc="none", ec=HILITE, lw=2.0, r=0.08, z=3.5))
                ring.show(tt, 0.3)
                ring.hide(tt + 1.4, 0.4)

        # --- connect: мышь
        t = 27.8
        self.say(t, 31.4, "connect просит полотно сообщать о движении мыши и о нажатиях — так окно "
                          "сможет подсказывать и открывать точки.")
        hc.sub.change(t + 0.1, "panel.connect(…)")
        cx0, cy0, cx1, cy1 = hw.canvas
        cring = add(Rect((cx0 + cx1) / 2, (cy0 + cy1) / 2, cx1 - cx0 - 0.1, cy1 - cy0 - 0.1,
                         fc="none", ec=HILITE, lw=2.0, r=0.08, z=3.5))
        cring.show(t + 0.4, 0.4)
        cring.hide(t + 3.3, 0.4)
        for k, s in enumerate(("motion_notify_event → _on_motion",
                               "button_press_event  → _on_click")):
            tx = add(Text(9.75, ny - k * 0.3, s, size=9.5, ha="left", mono=True, z=2.5))
            tx.type_on(t + 0.5 + k * 0.9, 0.7)
            tx.hide(t + 3.4, 0.4)

        # --- listen: подписка на звонок модели
        t = 31.6
        self.code(t, 37.0, "mvc.py · Controller.listen() → Observable.subscribe()")
        self.say(t, 37.0, "listen подписывает окно на событие модели «redrawn». Это как школьный "
                          "звонок: когда модель позвонит, окно само обновится.")
        hc.sub.change(t + 0.1, "listen(\"redrawn\", …)")
        ev, _ = _send(self, [(12.75, 5.83), (12.75, 6.92)], t + 0.5, None, color=EVENT, keep=-1,
                      label="подписка «redrawn» → _on_redrawn", label_off=1.62, label_size=9.5,
                      dashed=True)
        vm.sub.change(t + 1.6, "подписчиков redrawn: 1")
        vm.lit(t + 1.4, t + 3.0)
        bell = add(Dot(13.85, 7.3, 0.3, fc="none", ec=EVENT, lw=2.2, z=3.2))
        bell.p0["alpha"] = 0.0
        for k in range(2):
            tb = t + 2.6 + k * 0.7
            bell.set(tb, alpha=1.0, r=0.4)
            bell.to(tb, 0.6, "out", r=1.9, alpha=0.0)
        ev.hide(t + 5.0, 0.5)

        # --- refresh(): данные класса -> художник -> картинка
        t = 37.2
        self.code(t, 50.8, "heatmap_controller.py · HeatmapController.refresh()")
        self.say(t, 41.6, "Последний шаг __init__ — refresh(). Модель отдаёт номера строк "
                          "текущего класса и его подпись: class_subset().")
        hc.sub.change(t + 0.1, "refresh()")
        _send(self, [(11.0, 5.83), (12.3, 6.93)], t + 0.4, None, curve=0.25, keep=2.6,
              label="class_subset()", label_off=-0.5, label_size=9.5)
        vm.lit(t + 0.9, t + 2.0)
        _send(self, [(14.85, 6.93), (14.85, 5.45), (13.17, 5.45)], t + 1.5,
              _wrap_title(c.N, ex.hm_title), dur=1.5, size=9, keep=0.8, trim=(0.5, 0.85))
        hc.lit(t + 3.0, t + 4.2)
        t = 41.8
        self.say(t, 46.2, "Режиссёр отдаёт всё художнику: draw(fig, idx, title, True, \"mean\") — "
                          "только видимые WAP, сортировка по среднему RSSI.")
        _send(self, [(11.4, 5.07), (11.4, 4.36)], t + 0.3, None, keep=2.6, head=0.16)
        add(Text(11.62, 4.72, "draw(fig, idx, title, True, \"mean\")", size=9.5, mono=True,
                 ha="left", z=3.0)).show(t + 0.6, 0.4).hide(t + 3.8, 0.4)
        rr.glow(t + 1.2)
        bld.lit(t + 1.6, t + 3.6)
        rr.unglow(t + 4.0)
        t = 46.4
        self.say(t, 51.0, "Художник с помощником считают и рисуют (подробно — в следующих "
                          "сценах), и картинка появляется в окне.")
        _send(self, [(9.68, 3.25), (8.95, 3.25)], t + 0.1, None, keep=1.6, head=0.16)
        fig = _HeatFigure(self, hw.canvas, ex.hm_rgba, [ex.hm.freq],
                          f"{ex.hm_title}: {c.N} точек x {c.M} WAP",
                          f"WAP ({_sort_label('mean')})", c.groups, c.N)
        fig.show_all(t + 0.6, 2.2)
        t = 51.2
        self.say(t, 56.0, "Внизу — подсказка в строке состояния, а draw_idle() просит Tk "
                          "перерисовать полотно. Окно готово!")
        hw.set_status(t + 0.3, _status_default(), 1.4)
        hw.win.title.pulse(t + 1.8)
        self.duration = 56.8


# ----------------------------------------------------------------------------
# Общие части сцен 2 и 3: рецепт build() и малый блок
# ----------------------------------------------------------------------------

## @brief Строки «рецепта» ClassHeatmapBuilder.build() (сокращённый код).
BUILD_STEPS = ["rows = row_order(idx)",
               "vals = ds.rssi(rows)",
               "det = detected_mask(vals, 100)",
               "cols = seen_columns(det)",
               "freq = detection_frequency(…)",
               "mean = mean_detected(…)",
               "order = column_order(mean, freq, …)",
               "mat = masked_equal(vals[:, cols], 100)"]


def _space_tint(spaces: Sequence[int]) -> Dict[int, str]:
    """!
    @brief Своя светлая заливка для каждого помещения (по порядку первого появления).
    @param spaces SPACEID строк.
    @return Словарь SPACEID -> цвет.
    """
    out: Dict[int, str] = {}
    for sp in sorted(set(spaces)):
        out[sp] = SPACE_TINTS[len(out) % len(SPACE_TINTS)]
    return out


def _space_runs(spaces: Sequence[int]) -> List[Tuple[int, int, int]]:
    """!
    @brief Подряд идущие одинаковые SPACEID (как RssiStatistics.group_runs).
    @param spaces SPACEID по строкам.
    @return [(SPACEID, начало, конец)].
    """
    g = np.asarray(spaces)
    if g.size == 0:
        return []
    st, en = RssiStatistics.group_runs(g)
    return [(int(g[a]), int(a), int(e)) for a, e in zip(st, en)]


def _brackets(scene: Scene, runs, x: float, y_of, t: float, size: float = 9.5) -> List[Actor]:
    """!
    @brief Скобки «Space N» слева от строк одного помещения.
    @param scene Сцена.
    @param runs [(SPACEID, начало, конец)].
    @param x Правый край подписи (скобка — правее на 0.08).
    @param y_of Функция: номер строки -> центр строки по y.
    @param t Момент появления.
    @param size Кегль.
    @return Акторы.
    """
    out: List[Actor] = []
    for sp, a, e in runs:
        ya, yb = y_of(a) + 0.2, y_of(e - 1) - 0.2
        br = scene.add(Arrow([(x + 0.16, ya), (x + 0.08, ya), (x + 0.08, yb), (x + 0.16, yb)],
                             color="#7a828c", lw=1.2, head=0, z=2.0))
        br.draw(t, 0.5)
        tx = scene.add(Text(x, (ya + yb) / 2, f"Space {sp}", size=size, ha="right", z=2.5))
        tx.show(t + 0.2, 0.4)
        out += [br, tx]
    return out


# ----------------------------------------------------------------------------
# Сцена 2. Строки по помещениям: row_order
# ----------------------------------------------------------------------------

class HeatmapRows(Scene):
    """!
    @brief ClassHeatmapBuilder.build(), шаги 1–2: row_order (np.lexsort по
    SPACEID, RELATIVEPOSITION, номеру строки) и ds.rssi(rows).
    """
    chapter = CHAPTER
    title = "Строки по помещениям: row_order"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        c = _prep(ex)
        add = self.add
        orig = list(ex.hm_demo_rows_orig)
        n = len(orig)

        bx = add(Box(2.35, 7.38, 3.9, 0.6, "ClassHeatmapBuilder.build()", kind="lib", size=11.5))
        bx.show(0.2, 0.5)
        rec = _Recipe(self, 0.5, 6.62, 4.0, BUILD_STEPS)
        rec.show(0.5)
        idx_txt = add(Text(5.05, 7.45, f"idx = floor_indices({ex.b0}, {ex.f0}) = "
                                       f"{fmt_vec(c.floor_head)}", size=10, ha="left", mono=True))
        idx_txt.type_on(0.9, 1.4)
        idx_sub = add(Text(5.05, 7.08, f"всего {c.N} номеров строк, по возрастанию — как в файле",
                           size=10, ha="left", color=MUTED))
        idx_sub.show(4.0, 0.4)

        t = 0.4
        self.code(t, 9.6, "heatmap.py · ClassHeatmapBuilder.build()")
        self.say(t, 5.2, f"Заглянем внутрь ClassHeatmapBuilder.build(). На входе — idx: номера "
                         f"строк класса, их {c.N}, в том же порядке, что в файле.")
        _send(self, [(5.6, 6.98), (4.32, 7.25)], 2.6, f"idx: {c.N}", dur=0.9, keep=0.4,
              trim=(0.1, 0.55), curve=-0.1)
        bx.lit(3.6, 5.0)

        # --- таблица из 6 строк (исходный порядок)
        cols_w = [1.0, 1.05, 1.95]
        heads = ["строка", "SPACEID", "RELATIVEPOSITION"]
        tx0 = 6.65
        top = 6.125
        tint = _space_tint(c.space_orig)

        def row_y(pos: int) -> float:
            return top - 0.25 - 0.5 * pos

        head = add(Group(tx0, top + 0.225))
        hx = 0.0
        head_cells = []
        for w_, h_ in zip(cols_w, heads):
            r_ = head.add(Rect(hx + w_ / 2, 0, w_, 0.45, fc="#eef1f5", ec="#c3c9d1", lw=0.8, r=0.0))
            head.add(Text(hx + w_ / 2, 0, h_, size=9.5, weight="bold"))
            head_cells.append(r_)
            hx += w_
        head.p0["alpha"] = 0.0
        t = 5.4
        rec.go(t, 0)
        self.say(t, 9.6, f"Шаг 1 — row_order(idx): в каком порядке пойдут строки карты. Возьмём "
                         f"для примера {n} строк из {c.N}.")
        head.show(t + 0.5, 0.4)
        rows = []
        for k, r in enumerate(orig):
            g = add(Group(tx0, row_y(k)))
            vals = [f"#{r}", str(c.space_orig[k]), str(c.relpos_orig[k])]
            hx = 0.0
            for w_, v in zip(cols_w, vals):
                g.add(Rect(hx + w_ / 2, 0, w_, 0.5, fc=tint[c.space_orig[k]], ec="#c3c9d1",
                           lw=0.8, r=0.0))
                g.add(Text(hx + w_ / 2, 0, v, size=10, mono=True))
                hx += w_
            g.p0["alpha"] = 0.0
            g.show(t + 0.8 + 0.18 * k, 0.4)
            rows.append(g)

        # --- ключи lexsort
        t = 9.8
        self.code(t, 26.0, "heatmap.py · ClassHeatmapBuilder.row_order()")
        self.say(t, 15.0, "Строки сортируются как слова в словаре: сначала по помещению SPACEID, "
                          "при равенстве — по RELATIVEPOSITION, потом по номеру строки.")
        k1 = add(Text(5.05, 2.55, "keys = [SPACEID, RELATIVEPOSITION, idx]", size=10, ha="left",
                      mono=True))
        k1.type_on(t + 0.3, 1.0)
        lefts = np.r_[0.0, np.cumsum(cols_w)]
        for j, col in enumerate((1, 2, 0)):
            ring = add(Rect(tx0 + lefts[col] + cols_w[col] / 2, top + 0.45 - (0.45 + 0.5 * n) / 2,
                            cols_w[col] + 0.06, 0.45 + 0.5 * n + 0.06, fc="none", ec=HILITE,
                            lw=2.6, r=0.04, z=5))
            ring.show(t + 1.3 + 1.2 * j, 0.25)
            ring.hide(t + 2.3 + 1.2 * j, 0.25)
        t = 15.2
        self.say(t, 20.6, "np.lexsort главным считает последний ключ, поэтому список ключей "
                          "переворачивают: keys[::-1]. Смотрите, как строки встают по помещениям.")
        k2 = add(Text(5.05, 2.15, "rows = idx[np.lexsort(keys[::-1])]", size=10, ha="left",
                      mono=True))
        k2.type_on(t + 0.3, 0.9)

        # --- перестановка «вставками»: строка выходит, соседи сдвигаются, строка встаёт
        cur = list(range(n))
        ts = 16.8
        for p in range(n):
            k = c.perm[p]
            q = cur.index(k)
            if q == p:
                continue
            g = rows[k]
            g.move(ts, 0.5, x=tx0 + 4.1)
            g.move(ts + 0.55, 0.7, y=row_y(p))
            for pos in range(p, q):
                rows[cur[pos]].move(ts + 0.55, 0.7, y=row_y(pos + 1))
            g.move(ts + 1.3, 0.5, x=tx0)
            g.pulse(ts + 1.8, 0.5)
            cur = cur[:p] + [k] + cur[p:q] + cur[q + 1:]
            ts += 2.0
        runs = _space_runs(c.space)
        t_b = max(ts, 18.0) + 0.2
        _brackets(self, runs, 6.45, row_y, t_b)

        t = max(21.0, t_b + 0.6)
        self.say(t, t + 4.6, "Теперь строки одного помещения стоят рядом — на карте они станут "
                             "одной полосой. Во всём классе так же, по всем помещениям:")
        k1.hide(t + 0.2, 0.4)
        k2.hide(t + 0.2, 0.4)
        parts = []
        for sp, a, e in c.groups:
            parts.append(f"Space {sp}: {e - a}")
            if measure(" → ".join(parts + ["…"]), 10, mono=True)[0] > 10.3:
                parts.pop()
                break
        whole = " → ".join(parts) + (" → …" if len(parts) < len(c.groups) else "")
        wt = add(Text(5.05, 2.4, whole, size=10, ha="left", mono=True))
        wt.type_on(t + 0.8, 1.6)
        wt2 = add(Text(5.05, 2.0, f"(строк в каждом помещении; всего помещений "
                                  f"{len(c.groups)})", size=9.5, ha="left", color=MUTED))
        wt2.show(t + 2.4, 0.4)

        # --- шаг 2: ds.rssi(rows)
        t = t + 4.8
        rec.go(t, 1)
        self.code(t, t + 14.2, "data.py · UjiDataset.rssi()")
        self.say(t, t + 4.6, "Шаг 2 — ds.rssi(rows): для каждой строки достаём из таблицы все 520 "
                             "чисел RSSI. Покажем 7 столбцов из них.")
        dbox = add(Box(13.9, 7.3, 3.3, 0.66, ex.train_file, sub=f"{ex.n_train} строк x "
                       f"{ex.n_wap} WAP", kind="data", size=11))
        dbox.show(t + 0.2, 0.4)
        gx = 10.75
        cw = 0.7
        labels = [[_fmt_rssi(v) for v in row] for row in c.raw]
        grid = add(HeatGrid(gx, top, np.full(c.raw.shape, np.nan), cw=cw, ch=0.5, labels=labels,
                            size=10, bad="#ffffff", ec="#c3c9d1", lw=0.8))
        grid.show_cells(t + 1.6, 1.4, by="col")
        heads_w = []
        for j, nm in enumerate(c.names):
            h_ = add(Text(gx + (j + 0.5) * cw, top + 0.225, nm, size=9, mono=True, color=INK))
            h_.show(t + 1.6 + 0.15 * j, 0.3)
            heads_w.append(h_)
        _send(self, [(13.9, 6.96), (13.9, 6.62)], t + 0.7, None, keep=3.5, head=0.15)
        more = add(Text(gx + 3.5 * cw, 2.85, f"…и ещё {ex.n_wap - len(c.cols)} чисел в каждой строке",
                        size=9.5, color=MUTED))
        more.show(t + 3.0, 0.4)
        wt.hide(t + 0.2, 0.4)
        wt2.hide(t + 0.2, 0.4)
        code_v = add(Text(5.05, 2.3, f"vals = self.ds.rssi(rows)   # {c.N} x {ex.n_wap}, числа float",
                          size=10, ha="left", mono=True))
        code_v.type_on(t + 0.8, 1.2)

        t = t + 4.8
        self.say(t, t + 5.0, "Строки матрицы идут в том же новом порядке. Число 100 — особое: "
                             "«WAP не слышен». Что с ним делать — в следующей сцене.")
        for i in range(c.raw.shape[0]):
            for j in range(c.raw.shape[1]):
                if c.raw[i, j] == config.NOT_DETECTED:
                    lab = grid.label(i, j)
                    lab.to(t + 0.8, 0.5, color="#c86812")
                    lab.pulse(t + 1.0, 0.6)
        t = t + 5.2
        self.say(t, t + 4.4, f"А вся матрица класса — {c.N} строк x {ex.n_wap} чисел: тетрадь "
                             f"замеров целого этажа. Из неё и сделают карту.")
        self.duration = t + 5.0


# ----------------------------------------------------------------------------
# Сцена 3. Маска, доля и среднее
# ----------------------------------------------------------------------------

class HeatmapStats(Scene):
    """!
    @brief ClassHeatmapBuilder.build(), шаги 3–8: detected_mask,
    seen_columns, detection_frequency, mean_detected, column_order и
    np.ma.masked_equal на малом блоке 6 x 7.
    """
    chapter = CHAPTER
    title = "Маска, доля и среднее"

    def _card(self, t0: float, t1: float, code: str, words: str, formula: Optional[str] = None,
              lines: Sequence[str] = (), y_words: float = 6.7) -> List[Actor]:
        """!
        @brief Карточка шага справа: строка кода, слова, формула, примеры.
        @param t0 Появление.
        @param t1 Исчезновение.
        @param code Строка кода.
        @param words Объяснение словами (можно с переносами).
        @param formula Формула mathtext или None.
        @param lines Строки примеров (моноширинные).
        @param y_words Высота текста объяснения.
        @return Акторы карточки.
        """
        out = []
        x = 8.75
        cd = self.add(Text(x, 7.42, code, size=10, ha="left", mono=True, weight="bold"))
        cd.type_on(t0, 0.8)
        out.append(cd)
        wd = self.add(Text(x, y_words, words, size=11, ha="left", va="top", ls=1.3))
        wd.show(t0 + 0.6, 0.5)
        out.append(wd)
        y = y_words - measure(words, 11)[1] - 0.25
        if formula:
            fh = measure(formula, 16)[1]
            fm = self.add(Text(x + 0.2, y - fh / 2, formula, size=16, ha="left"))
            fm.show(t0 + 1.6, 0.6)
            out.append(fm)
            y -= fh + 0.3
        for k, s in enumerate(lines):
            ln = self.add(Text(x, y - 0.36 * k, s, size=10, ha="left", mono=True))
            ln.show(t0 + 2.4 + 0.8 * k, 0.5)
            out.append(ln)
        for a in out:
            a.hide(t1, 0.4)
        return out

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        c = _prep(ex)
        add = self.add
        nd = config.NOT_DETECTED
        n, m = c.raw.shape
        gx, top, cw, ch = 2.2, 5.0, 0.85, 0.42

        def row_y(i: int) -> float:
            return top - ch / 2 - ch * i

        # --- исходное состояние: блок из сцены 2
        labels = [[_fmt_rssi(v) for v in row] for row in c.raw]
        grid = add(HeatGrid(gx, top, np.full((n, m), np.nan), cw=cw, ch=ch, labels=labels,
                            size=10, bad="#ffffff", ec="#c3c9d1", lw=0.8))
        grid.show_cells(0.2, 0.6, by="row")
        heads = []
        for j, nm in enumerate(c.names):
            h_ = add(Text(gx + (j + 0.5) * cw, top + 0.2, nm, size=9, mono=True))
            h_.show(0.3, 0.4)
            heads.append(h_)
        for i, r in enumerate(c.rows):
            add(Text(gx - 0.08, row_y(i), f"#{r}", size=9.5, mono=True, ha="right")).show(0.3, 0.4)
        _brackets(self, _space_runs(c.space), 1.3, row_y, 0.4)

        t = 0.4
        self.say(t, 4.6, "У нас есть блок сырых чисел: 6 строк класса и 7 WAP. Теперь "
                         "превратим числа в «слышен / не слышен», доли и средние.")

        # --- шаг 3: маска
        t = 4.8
        self.code(t, 13.6, "math_core.py · RssiMath.detected_mask()")
        self.say(t, 9.2, "Шаг 3. Для каждой клетки один вопрос: «WAP слышен?». Любое число, кроме "
                         "100, — да; 100 — нет.")
        self._card(t, 13.6, "det = RssiMath.detected_mask(vals, 100)",
                   "Маска «слышен»: да там, где RSSI ≠ 100.\nЭто таблица из да/нет того же размера.",
                   r"$\mathrm{det}_{ij} = (x_{ij} \neq 100)$",
                   [f"{c.names[0]}, строка #{c.rows[0]}: {_fmt_rssi(c.raw[0, 0])} → "
                    f"{'да' if c.raw[0, 0] != nd else 'нет'}"])
        yes_fc, no_fc = "#cfeccf", "#eceef1"
        for i in range(n):
            for j in range(m):
                det = c.raw[i, j] != nd
                tt = t + 1.4 + 0.12 * j
                grid.cell(i, j).to(tt, 0.4, fc=yes_fc if det else no_fc)
                grid.label(i, j).change(tt, "да" if det else "нет", 0.4)
                if not det:
                    grid.label(i, j).to(tt + 0.2, 0.2, color=MUTED)
        t = 9.4
        self.say(t, 13.6, "Так считается для всех строк класса сразу: numpy сравнивает всю "
                          "матрицу с числом 100 одним действием.")

        # --- шаг 4: видимые WAP
        t = 13.8
        self.code(t, 23.0, "math_core.py · RssiStatistics.seen_columns()")
        self.say(t, 18.4, f"Шаг 4. Из {ex.n_wap} WAP оставляем только те, что слышны хотя бы в "
                          f"одной из {c.N} точек класса.")
        card = self._card(t, 23.0, "cols = RssiStatistics.seen_columns(det)",
                          "Столбец остаётся, если в нём есть хоть одно «да»:\ndet.any(axis=0).")
        sx, sw = 8.95, 6.5
        strip = add(_Columns(sx, 4.6, sw, 0.5, c.seen, marked=c.cols))
        strip.show(t + 1.2, 0.5)
        lab_all = add(Text(sx, 4.3, f"все {ex.n_wap} WAP: синие — слышны в классе, серые — нет",
                           size=9.5, ha="left", color=MUTED))
        lab_all.show(t + 1.4, 0.4)
        strip.collapse(t + 3.4, 1.8)
        lab_all.change(t + 3.4, f"остались {c.M} WAP; оранжевые — наши 7")
        cnt = add(Text(sx + sw, 5.25, f"{ex.n_wap} → {c.M}", size=14, ha="right", mono=True,
                       weight="bold", color=PALETTE["lib"][1]))
        cnt.show(t + 5.2, 0.5)
        for a in (strip, lab_all, cnt):
            a.hide(23.0, 0.4)
        t = 18.6
        self.say(t, 23.0, f"Остаётся {c.M} столбцов. Наши 7 WAP слышны в классе, поэтому они "
                          f"среди оставшихся.")

        # --- шаг 5: доля обнаружения
        t = 23.2
        self.code(t, 37.0, "math_core.py · RssiStatistics.detection_frequency()")
        self.say(t, 28.2, "Шаг 5. Доля: в скольких точках класса WAP слышен, делённое на число "
                          "точек. Как оценка в журнале: 3 урока из 10 — это 0.3.")
        jf = int(np.argmax(c.freq))
        diff = [abs(c.block_cnt[j] / n - c.freq[j]) if j != jf else -1 for j in range(m)]
        jt = int(np.argmax(diff))
        self._card(t, 37.0, "freq = detection_frequency(det[:, cols])",
                   "доля = (точек, где WAP слышен) / (точек в классе)",
                   r"$\mathrm{freq}_j = \dfrac{1}{N}\sum_{i=1}^{N}\,\mathrm{det}_{ij},"
                   rf"\quad N = {c.N}$",
                   [f"{c.names[jf]}: {c.cnt[jf]} из {c.N} → {c.freq[jf]:.3f}",
                    f"{c.names[jt]}: в {n} строках блока {c.block_cnt[jt]} из {n},",
                    f"   а во всём классе {c.cnt[jt]} из {c.N} → {c.freq[jt]:.3f}"])
        bars = add(Bars(gx, 5.42, m * cw, 1.25, c.freq, vmax=1.0, color=BAR_BLUE, gap=0.3))
        bars.show(t + 1.0, 0.2)
        bars.grow(t + 1.1, 0.9, stagger=0.12)
        blab = []
        for j in range(m):
            bl = add(Text(gx + (j + 0.5) * cw, 5.42 + c.freq[j] * 1.25 + 0.15, f"{c.freq[j]:.3f}",
                          size=9, mono=True))
            bl.show(t + 1.8 + 0.12 * j, 0.4)
            blab.append(bl)
        dl = add(Text(gx - 0.1, 6.0, "доля", size=10, ha="right", color=MUTED))
        dl.show(t + 1.2, 0.4)
        t = 28.4
        self.say(t, 33.0, f"Важно: доля считается по всем {c.N} точкам класса, а не по {n} "
                          f"показанным. Поэтому у {c.names[jt]} в блоке {c.block_cnt[jt]} из {n}, "
                          f"а доля {c.freq[jt]:.3f}.")
        ring = add(Rect(gx + (jt + 0.5) * cw, top - n * ch / 2, cw + 0.06, n * ch + 0.06, fc="none",
                        ec=HILITE, lw=2.4, r=0.04, z=5))
        ring.show(t + 0.6, 0.3)
        ring.hide(t + 4.4, 0.4)
        blab[jt].pulse(t + 1.0, 0.8)
        t = 33.2
        self.say(t, 37.0, f"Всего «да» в {c.names[jf]} — {c.cnt[jf]} раз из {c.N}: "
                          f"доля {c.freq[jf]:.3f}, самый частый из наших семи.")

        # --- шаг 6: среднее по слышимым
        t = 37.2
        self.code(t, 49.4, "math_core.py · RssiStatistics.mean_detected()")
        self.say(t, 42.2, "Шаг 6. Среднее считаем только по слышимым значениям: числа 100 не "
                          "участвуют, иначе «тишина» испортила бы среднее.")
        jm = c.order[0]
        self._card(t, 49.4, "mean = mean_detected(vals[:, cols], det[:, cols])",
                   "среднее = сумма слышимых RSSI / их число",
                   r"$\mathrm{mean}_j = \dfrac{\sum_{i:\ \mathrm{det}_{ij}} x_{ij}}"
                   r"{\sum_{i} \mathrm{det}_{ij}}$",
                   [f"{c.names[jm]}: {_fmt_rssi(c.sums[jm])} / {c.cnt[jm]} = "
                    f"{_fmt_rssi(round(c.mean[jm], 1))} дБм",
                    "(тоже по всем точкам класса)"])
        for i in range(n):
            for j in range(m):
                v = c.raw[i, j]
                tt = t + 0.8 + 0.1 * i
                grid.cell(i, j).to(tt, 0.4, fc="#ffffff")
                grid.label(i, j).change(tt, _fmt_rssi(v), 0.4)
                grid.label(i, j).to(tt + 0.2, 0.2, color="#b7bdc6" if v == nd else INK)
        mlab = []
        for j in range(m):
            ml = add(Text(gx + (j + 0.5) * cw, 2.2, _fmt_rssi(round(c.mean[j], 1)), size=9.5,
                          mono=True))
            ml.show(t + 2.6 + 0.12 * j, 0.4)
            mlab.append(ml)
        sl = add(Text(gx - 0.1, 2.2, "среднее", size=10, ha="right", color=MUTED))
        sl.show(t + 2.4, 0.4)
        t = 42.4
        self.say(t, 49.4, "Среднее RSSI — это «громкость» WAP: чем ближе к нулю, тем громче. "
                          f"Самый громкий из наших — {c.names[jm]}: "
                          f"{_fmt_rssi(round(c.mean[jm], 1))} дБм.")
        ring2 = add(Rect(gx + (jm + 0.5) * cw, (top + 2.0) / 2 + 0.05, cw + 0.06, top - 1.9,
                         fc="none", ec=HILITE, lw=2.4, r=0.04, z=5))
        ring2.show(t + 0.4, 0.3)
        ring2.hide(t + 4.0, 0.4)

        # --- шаг 7: сортировка столбцов
        t = 49.6
        self.code(t, 59.6, "math_core.py · RssiStatistics.column_order()")
        self.say(t, 54.4, "Шаг 7. Сортируем столбцы: самый громкий в среднем — слева. Если "
                          "средние равны, раньше идёт тот, кого слышно чаще.")
        self._card(t, 59.6, "order = column_order(mean, freq, \"mean\")",
                   "np.lexsort((−freq, −mean)): главный ключ — последний,\n"
                   "то есть среднее по убыванию; при равенстве — доля.",
                   None, [f"order = {fmt_vec(c.order, limit=7)}",
                          "cols, freq = cols[order], freq[order]"])
        tm = t + 2.6
        dur = 1.4
        movers = [grid.label(i, j) for i in range(n) for j in range(m)] + heads + blab + mlab
        for a in movers:
            a.to(tm - 0.3, 0.3, alpha=0.42)
            a.to(tm + dur, 0.3, alpha=1.0)
        grid.reorder_cols(tm, c.order, dur)
        for pos, j in enumerate(c.order):
            xx = gx + (pos + 0.5) * cw
            heads[j].move(tm, dur, x=xx)
            blab[j].move(tm, dur, x=xx)
            mlab[j].move(tm, dur, x=xx)
            bars.bar(j).move(tm, dur, x=(pos + 0.5) * cw)
        t = 54.6
        self.say(t, 59.6, "Слева теперь громкие WAP, справа — тихие. Вместе со столбцами "
                          "переехали их доли и средние.")

        # --- шаг 8: маска 100
        t = 59.8
        self.code(t, 70.0, "heatmap.py · ClassHeatmapBuilder.build()")
        self.say(t, 64.8, "Шаг 8. np.ma.masked_equal прячет все 100 под маску. Настоящие числа "
                          "получают цвет, а «не слышен» станет серым.")
        self._card(t, 70.4, "mat = np.ma.masked_equal(vals[:, cols], 100)",
                   "Маска: 100 → «нет значения». Цвет — по шкале\nviridis от −104 до 0 дБм, как на "
                   "карте.", None,
                   ["return ClassHeatmapData(rows, cols, mat, freq)"])
        lo, hi = config.HEAT_RSSI_RANGE
        grad = matplotlib.colormaps[config.HEAT_CMAP](np.linspace(0, 1, 256))[None, :, :]
        cb = add(Img(grad, 11.75, 4.7, 4.4, 0.3))
        cb.show(t + 2.0, 0.5)
        cbt = []
        for v in (-100, -80, -60, -40, -20, 0):
            xx = 11.75 - 2.2 + (v - lo) / (hi - lo) * 4.4
            cbt.append(add(Text(xx, 4.37, _fmt_rssi(v), size=9)))
        sw = add(Rect(9.05, 4.7, 0.3, 0.3, fc=BAD_GRAY, ec="#b9c0ca", lw=0.8, r=0.02))
        cbt.append(sw)
        cbt.append(add(Text(9.05, 4.37, "100", size=9, color=MUTED)))
        cbt.append(add(Text(9.05, 5.07, "маска", size=9.5, color=MUTED)))
        cbt.append(add(Text(11.75, 5.07, "цвет = RSSI, дБм", size=9.5, color=MUTED)))
        for a in cbt:
            a.show(t + 2.2, 0.5)
        vals = np.where(c.raw == nd, np.nan, c.raw.astype(float))
        grid.bad = BAD_GRAY
        lab2 = [["" if c.raw[i, j] == nd else _fmt_rssi(c.raw[i, j]) for j in range(m)]
                for i in range(n)]
        grid.set_values(t + 2.6, vals, 1.0, labels=lab2)
        for a in [cb] + cbt:
            a.hide(70.0, 0.4)
        t = 65.0
        self.say(t, 70.0, "Готово: ClassHeatmapData — строки, столбцы, маскированная матрица и "
                          "доли. Из таких клеток художник нарисует карту.")
        self.duration = 71.0


# ----------------------------------------------------------------------------
# Сцена 4. Рисуем тепловую карту
# ----------------------------------------------------------------------------

## @brief Шаги ClassHeatmapRenderer.draw() (сокращённый код).
DRAW_STEPS = ["data = builder.build(idx, …)",
              "fig.clear()",
              "gs = fig.add_gridspec(2, 2, …)",
              "im = ax.imshow(mat, cmap, …)",
              "fig.colorbar(im, cax=cax)",
              "_draw_frequency(ax_f, freq, …)",
              "_draw_x_labels(ax, cols)",
              "_draw_row_groups(ax, rows)",
              "ax.set_xlabel(…)"]


class HeatmapDraw(Scene):
    """!
    @brief ClassHeatmapRenderer.draw(): fig.clear, сетка 2 x 2, imshow,
    colorbar, _draw_frequency, _draw_x_labels, _draw_row_groups (group_runs),
    затем set_status и draw_idle в HeatmapController.refresh().
    """
    chapter = CHAPTER
    title = "Рисуем тепловую карту"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        c = _prep(ex)
        add = self.add
        nd = config.NOT_DETECTED
        n, m = c.raw.shape

        bx = add(Box(2.35, 7.38, 3.9, 0.6, "ClassHeatmapRenderer.draw()", kind="lib", size=11.5))
        bx.show(0.2, 0.5)
        rec = _Recipe(self, 0.5, 6.62, 4.0, DRAW_STEPS, step=0.4)
        rec.show(0.5)
        fig = _HeatFigure(self, (4.85, 1.2, 15.65, 7.85), ex.hm_rgba, [ex.hm.freq],
                          f"{ex.hm_title}: {c.N} точек x {c.M} WAP",
                          f"WAP ({_sort_label('mean')})", c.groups, c.N, full=True,
                          names=c.names_all)
        mx0, mx1, my0, my1 = fig.mx0, fig.mx1, fig.my0, fig.my1
        mcx, mcy = (mx0 + mx1) / 2, (my0 + my1) / 2

        def note(lines: Sequence[str], t0: float, t1: float, y0: float = 2.75) -> None:
            for k, s_ in enumerate(lines):
                tx = add(Text(0.5, y0 - 0.36 * k, s_, size=9.5, ha="left", mono=True))
                tx.show(t0 + 0.35 * k, 0.4)
                tx.hide(t1, 0.4)

        # --- данные: малый блок из прошлой сцены
        t = 0.4
        self.code(t, 21.6, "heatmap.py · ClassHeatmapRenderer.draw()")
        self.say(t, 5.0, "Художник ClassHeatmapRenderer сначала получает данные от помощника "
                         "(build), а потом рисует картинку по шагам — как по рецепту.")
        rec.go(1.0, 0)
        cwb, chb = 0.6, 0.4
        vals = np.where(c.raw == nd, np.nan, c.raw.astype(float))[:, c.order]
        labs = [["" if np.isnan(v) else _fmt_rssi(v) for v in row] for row in vals]
        block = add(HeatGrid(mcx - m * cwb / 2, mcy + n * chb / 2, vals, cw=cwb, ch=chb,
                             labels=labs, size=9, bad=BAD_GRAY, ec="#ffffff"))
        block.show_cells(1.4, 0.8, by="col")
        blab = add(Text(mcx, mcy + n * chb / 2 + 0.3, f"data.mat — наш кусочек {n} x {m}",
                        size=10, color=MUTED))
        blab.show(1.8, 0.4)
        bx.lit(1.0, 2.6)

        # --- fig.clear и сетка осей
        t = 5.2
        self.say(t, 9.0, "fig.clear() стирает старую картинку, а add_gridspec(2, 2) делит лист: "
                         "полоска долей сверху, карта, шкала справа.")
        rec.go(t, 1)
        paper = add(Rect(10.25, 4.525, 10.8, 6.65, fc="#ffffff", ec="#d4d8de", lw=1.0, r=0.06,
                         z=0.8))
        paper.show(t + 0.2, 0.5)
        rec.go(t + 1.6, 2)
        areas = [(mx0, fig.sy0, mx1 - mx0, fig.sy1 - fig.sy0, "ax_f"),
                 (mx0, my0, mx1 - mx0, my1 - my0, "ax"),
                 (fig.cb_x, my0, 0.16, my1 - my0, "cax")]
        boxes = []
        for k, (x_, y_, w_, h_, nm) in enumerate(areas):
            rr = add(Rect(x_, y_, w_, h_, fc="none", ec=PALETTE["lib"][1], lw=1.4, r=0.03,
                          anchor="ll", z=3.0))
            rr.show(t + 1.9 + 0.4 * k, 0.4)
            ty = y_ + h_ - 0.2 if nm != "cax" else y_ + h_ + 0.22
            tx = add(Text(x_ + (0.12 if nm != "cax" else 0.08), ty, nm, size=9.5, mono=True,
                          ha="left" if nm != "cax" else "center", color=PALETTE["lib"][1], z=3.1))
            tx.show(t + 2.0 + 0.4 * k, 0.4)
            boxes.append((rr, tx))
        for rr, tx in boxes:
            rr.hide(12.0, 0.6)
            tx.hide(12.0, 0.6)

        # --- imshow: блок вырастает в карту
        t = 9.2
        rec.go(t, 3)
        self.say(t, 13.6, "ax.imshow раскрашивает всю матрицу: viridis от −104 до 0 дБм, маска — "
                          f"серым. Наш кусочек {n} x {m} вырастает в настоящую карту.")
        mp = fig.map
        mp.set(t, x=mcx, y=mcy, w=m * cwb, h=n * chb)
        mp.show(t + 0.5, 0.6)
        mp.to(t + 0.8, 1.8, "inout", x=mcx, y=mcy, w=mx1 - mx0, h=my1 - my0)
        block.hide(t + 0.5, 0.8)
        blab.hide(t + 0.3, 0.4)
        fig.map_frame.show(t + 2.4, 0.4)
        marks = []
        for p_ in c.pos_rows:
            yy = fig.ypos(p_ + 0.5)
            marks.append(add(Poly(mx0 - 0.02, yy, [(-0.2, 0.08), (0.0, 0.0), (-0.2, -0.08)],
                                  fc=FLOW, ec="none", z=3.2)))
        for p_ in c.pos_cols:
            xx = fig.xpos(p_ + 0.5)
            marks.append(add(Poly(xx, my1 + 0.02, [(-0.08, 0.2), (0.0, 0.0), (0.08, 0.2)],
                                  fc=FLOW, ec="none", z=3.2)))
        for k, mk in enumerate(marks):
            mk.show(t + 2.8 + 0.05 * k, 0.3)
            mk.hide(t + 8.0, 0.5)
        note([f"оранжевые метки: где на карте", f"наши {n} строк и {m} столбцов"],
             t + 2.9, t + 8.0)
        t = 13.8
        self.say(t, 17.4, f"Карта большая: {c.N} строк-точек x {c.M} столбцов-WAP. Серого много: "
                          f"в среднем точку слышат лишь {c.avg_det:.0f} WAP из {c.M}.")

        # --- colorbar
        t = 17.6
        rec.go(t, 4)
        self.say(t, 21.6, "fig.colorbar рисует шкалу справа: какой цвет какому RSSI соответствует. "
                          "Жёлтый — громко, тёмно-фиолетовый — тихо.")
        fig.cbar.show(t + 0.3, 0.5)
        fig.cb_marks.show(t + 0.6, 0.3)
        for k, tx in enumerate(fig.cb_ticks):
            tx.show(t + 0.6 + 0.08 * k, 0.3)
        fig.cb_label.type_on(t + 1.0, 1.2)
        fig.cbar.pulse(t + 2.2, 0.8)

        # --- _draw_frequency
        t = 21.8
        rec.go(t, 5)
        self.code(t, 26.6, "heatmap.py · ClassHeatmapRenderer._draw_frequency()")
        self.say(t, 26.6, "_draw_frequency рисует сверху столбики долей — те самые freq — "
                          "и заголовок: сколько точек и сколько WAP.")
        fig.strip_frame.show(t + 0.3, 0.4)
        fig.strip.show(t + 0.4, 0.2)
        fig.strip.grow_in(t + 0.5, 2.0)
        fig.strip_label.show(t + 0.6, 0.4)
        fig.title.type_on(t + 2.2, 1.4)
        note([f"ax_f.bar(…, freq) · ylim 0..1", f"title: «… {c.N} точек x {c.M} WAP»"],
             t + 0.6, t + 4.6)

        # --- _draw_x_labels
        t = 26.8
        rec.go(t, 6)
        self.code(t, 32.0, "heatmap.py · ClassHeatmapRenderer._draw_x_labels()")
        if c.M > 60:
            msg = (f"_draw_x_labels подписывает WAP под картой. Столбцов {c.M} — больше 60, "
                   f"поэтому подписан каждый {fig.tick_step}-й.")
            lines = [f"{c.M} > 60 → step = ceil({c.M}/40) = {fig.tick_step}"]
        else:
            msg = (f"_draw_x_labels подписывает WAP под картой. Столбцов {c.M} — не больше 60, "
                   f"поэтому подписаны все.")
            lines = [f"{c.M} <= 60 → подписаны все"]
        if len(fig.tick_shown) > 1 and fig.tick_shown[1] - fig.tick_shown[0] != fig.tick_step:
            lines.append("(на этом экране — реже)")
        self.say(t, 32.0, msg)
        note(lines, t + 0.5, t + 5.0)
        if fig.xticks is not None:
            fig.x_marks.show(t + 0.7, 0.3)
            fig.xticks.reveal_in(t + 0.8, 1.6)

        # --- _draw_row_groups
        t = 32.2
        rec.go(t, 7)
        self.code(t, 42.6, "math_core.py · RssiStatistics.group_runs()")
        self.say(t, 37.4, "_draw_row_groups ищет, где меняется SPACEID: group_runs возвращает "
                          "начала и концы полос — как закладки в тетради.")
        g = c.groups
        sp_line = []
        for sp, a, e in g[:2]:
            sp_line += [str(sp), "…"]
        lines = [f"g = [{', '.join(sp_line)}]",
                 f"starts = {fmt_vec([a for _s, a, _e in g], limit=4)}",
                 f"ends   = {fmt_vec([e for _s, _a, e in g], limit=4)}"]
        note(lines, t + 0.5, t + 10.0)
        t = 37.6
        self.say(t, 42.6, f"По границам — белые линии, слева — подписи помещений: Space {g[0][0]}, "
                          f"Space {g[1][0] if len(g) > 1 else g[0][0]} и так далее. "
                          f"Всего полос: {len(g)}.")
        if fig.lines is not None:
            fig.lines.show(t + 0.2, 0.1)
            fig.lines.draw_in(t + 0.2, 1.4)
        if fig.space_labels is not None:
            fig.y_marks.show(t + 0.5, 0.3)
            fig.space_labels.reveal_in(t + 0.6, 1.2)
        fig.ylabel.show(t + 1.6, 0.4)

        # --- подпись оси X
        t = 42.8
        rec.go(t, 8)
        self.code(t, 47.0, "heatmap.py · ClassHeatmapRenderer.draw()")
        self.say(t, 47.0, "Подпись оси X напоминает, как отсортированы WAP: «по среднему RSSI». "
                          "Картинка готова!")
        fig.xlabel.type_on(t + 0.4, 1.0)

        # --- refresh: ax, data, строка состояния, draw_idle
        t = 47.2
        self.code(t, 53.4, "heatmap_controller.py · HeatmapController.refresh()")
        self.say(t, 53.4, "draw() возвращает (ax, data) — контроллер запомнит их для наведения "
                          "мыши. Потом строка состояния и draw_idle(): «Tk, покажи!»")
        rec.hide(t + 0.2)
        note(["self.ax, self.data = draw(…)", "view.set_status(…)", "view.panel.draw_idle()"],
             t + 0.6, 53.6, y0=6.4)
        bx.label.change(t + 0.2, "HeatmapController.refresh()")
        bx.rect.to(t + 0.2, 0.4, fc=PALETTE["controller"][0], ec=PALETTE["controller"][1])
        self.duration = 54.2


# ----------------------------------------------------------------------------
# Сцена 5. Наведение и клик
# ----------------------------------------------------------------------------

class HeatmapHover(Scene):
    """!
    @brief Наведение: motion_notify_event → _on_motion → cell_at (round) →
    data.rows, data.cols, data.mat, SPACEID, RELATIVEPOSITION → строка
    состояния. Клик: _on_click (проверки) → MainController.show_detail →
    DetailController.open → окно вектора RSSI.
    """
    chapter = CHAPTER
    title = "Наведение и клик в heatmap"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        c = _prep(ex)
        add = self.add
        hv = ex.hover
        r, col = int(hv["row"]), int(hv["col"])

        hw = _HeatWin(self, 4.6, 4.5, 8.6, 6.6, two_rows=True)
        hw.win.show(0.1, 0.4)
        fig = _HeatFigure(self, hw.canvas, ex.hm_rgba, [ex.hm.freq],
                          f"{ex.hm_title}: {c.N} точек x {c.M} WAP",
                          f"WAP ({_sort_label('mean')})", c.groups, c.N, ticks=[-100, 0])
        fig.show_all(0.2, 0.8)
        hw.status.set(0.0, text=_status_default())
        xc, yc = fig.xpos(col + 0.5), fig.ypos(r + 0.5)
        rx = 12.75

        t = 0.4
        self.say(t, 4.8, "Окно открыто. Пользователь водит мышью по карте — и внизу появляется "
                         "подсказка. Как она получается?")
        cur = add(Cursor(7.6, 2.6))
        cur.show(1.0, 0.3)
        cur.go(1.4, 1.2, 4.6, 5.0)
        cur.go(2.8, 1.1, 2.4, 3.0)
        cur.go(4.1, 0.9, xc, yc)
        rem = add(Text(10.0, 7.45, "panel.connect(\"motion_notify_event\", self._on_motion)",
                       size=9.5, ha="left", mono=True, color=MUTED))
        rem.show(1.0, 0.5)
        hline = add(Arrow([(fig.mx0, yc), (fig.mx1, yc)], color=HILITE, lw=1.0, head=0, z=2.9))
        vline = add(Arrow([(xc, fig.my0), (xc, fig.my1)], color=HILITE, lw=1.0, head=0, z=2.9))
        ring = add(Rect(xc, yc, 0.2, 0.2, fc="none", ec=HILITE, lw=2.2, r=0.03, z=3.0))
        for a in (hline, vline, ring):
            a.show(5.0, 0.3)
            a.hide(37.0, 0.4)

        # --- событие -> _on_motion
        t = 5.0
        self.code(t, 13.4, "heatmap_controller.py · HeatmapController._on_motion()")
        self.say(t, 9.4, "При каждом движении мыши полотно шлёт событие motion_notify_event. "
                         "Его получает _on_motion — об этом договорился connect.")
        ba = add(Box(rx, 6.5, 5.6, 0.55, "HeatmapController._on_motion(event)", kind="controller",
                     size=11))
        ba.show(t + 0.2, 0.4)
        path = [(xc + 0.12, yc), (9.75, yc), (9.75, 6.5), (9.95, 6.5)]
        _send(self, path, t + 0.5, "motion_notify_event", kind="event", color=EVENT, size=9,
              dur=1.5, keep=1.5, trim=(0.3, 1.2))
        ba.lit(t + 2.0, t + 3.2)
        xd, yd = col + 0.3, r - 0.2
        tok = add(Token(rx, 5.95, f"event.xdata = {xd:.1f},  event.ydata = {yd:.1f}", size=9.5,
                        kind="event"))
        tok.show(t + 2.4, 0.4)
        tok.hide(t + 8.0, 0.4)

        # --- cell_at: округление
        t = 9.6
        self.say(t, 13.4, "cell_at округляет координаты мыши до ближайшей клетки: столбец — по x, "
                          "строка — по y. Как найти клетку в тетради по линейке.")
        bb = add(Box(rx, 5.35, 5.6, 0.55, "ClassHeatmapRenderer.cell_at(ax, data, event)",
                     kind="lib", size=10.5))
        bb.show(t + 0.2, 0.4)
        a_cell, _ = _send(self, [(rx, 6.22), (rx, 5.64)], t + 0.2, None, keep=-1, head=0.14)
        calc = [f"c = round({xd:.1f}) = {col}",
                f"r = round({yd:.1f}) = {r}",
                f"0 ≤ r < {c.N},  0 ≤ c < {c.M}  ✓"]
        calc_t = []
        for k, s_ in enumerate(calc):
            tx = add(Text(10.0, 4.82 - 0.32 * k, s_, size=10, ha="left", mono=True))
            tx.show(t + 0.8 + 0.7 * k, 0.4)
            calc_t.append(tx)
        tok.move(t + 0.3, 0.5, y=7.0)

        # --- что лежит в клетке
        t = 13.6
        self.code(t, 26.2, "heatmap_controller.py · HeatmapController._on_motion()")
        self.say(t, 18.8, f"Клетка ({r}, {col}) найдена. Теперь _on_motion достаёт всё про неё: "
                          f"номер точки, помещение, положение в комнате, WAP и RSSI.")
        for tx in calc_t:
            tx.hide(t + 0.2, 0.4)
        rp_txt = config.RELPOS_SHORT.get(hv["relpos"], f"relpos {hv['relpos']}") \
            if hv["relpos"] is not None else None
        val = ex.hm.mat[r, col]
        if np.ma.is_masked(val):
            mat_line = f"data.mat[{r}, {col}] = маска → «{hv['wap']}: не обнаружен»"
        else:
            mat_line = (f"data.mat[{r}, {col}] = {_fmt_rssi(float(val))}.0 → "
                        f"«{hv['wap']}: {_fmt_rssi(hv['value'])} дБм»")
        look = [f"data.rows[{r}] = {hv['df_idx']}  → «точка #{hv['df_idx']}»"]
        if hv["space"] is not None:
            look.append(f"SPACEID = {hv['space']}  → «SpaceID {hv['space']}»")
        if rp_txt is not None:
            look.append(f"RELATIVEPOSITION = {hv['relpos']}  → «{rp_txt}»")
        look.append(f"data.cols[{col}] = {int(ex.hm.cols[col])}  → {hv['wap']}")
        look.append(mat_line)
        look_t = []
        for k, s_ in enumerate(look):
            tx = add(Text(10.0, 4.8 - 0.36 * k, s_, size=9.5, ha="left", mono=True))
            tx.show(t + 0.6 + 0.9 * k, 0.4)
            look_t.append(tx)
        # лупа: соседние клетки
        mg_x, mg_y = xc + 0.75, yc + 0.85
        cwm, chm = 0.56, 0.34
        frame = add(Rect(mg_x - 0.08, mg_y + 0.08, 5 * cwm + 0.16, 5 * chm + 0.46, fc="#ffffff",
                         ec=INK, lw=1.2, r=0.04, anchor="tl", z=3.4))
        hood_lab = [["" if np.isnan(v) else _fmt_rssi(v) for v in row] for row in c.hood]
        mg = add(HeatGrid(mg_x, mg_y, c.hood, cw=cwm, ch=chm, labels=hood_lab, size=9,
                          bad=BAD_GRAY, ec="#ffffff", z=3.5))
        hr, hcl = c.hood_rc
        mring = add(Rect(mg_x + (hcl + 0.5) * cwm, mg_y - (hr + 0.5) * chm, cwm + 0.04, chm + 0.04,
                         fc="none", ec=HILITE, lw=2.4, r=0.02, z=3.8))
        conn = add(Arrow([(xc + 0.1, yc + 0.1), (mg_x - 0.08, mg_y + 0.08)], color=HILITE, lw=1.0,
                         head=0, dashed=True, z=3.3))
        mcap = add(Text(mg_x + 2.5 * cwm, mg_y - 5 * chm - 0.19, "лупа: клетка и соседи",
                        size=9, color=INK, z=3.6))
        tm = t + 0.6 + 0.9 * (len(look) - 1)
        for a in (frame, mg, mring, conn, mcap):
            a.show(tm, 0.4)
            a.hide(26.4, 0.4)

        # --- строка состояния
        t = 19.0
        self.say(t, 26.2, "Кусочки склеиваются через « | », и view.set_status() пишет их в строку "
                          "состояния внизу окна.")
        join = add(Text(10.0, 4.8 - 0.36 * len(look) - 0.15, "view.set_status(\" | \".join(parts))",
                        size=9.5, ha="left", mono=True, weight="bold"))
        join.show(t + 0.5, 0.4)
        sy = hw.status.p0["y"] + hw.y
        tw = measure(hv["status"], 9, mono=True)[0] + 0.34
        st_path = [(rx, 2.2), (rx, sy), (0.45 + tw / 2, sy)]
        hw.status.to(t + 1.0, 0.3, alpha=0.0)
        _send(self, st_path, t + 1.1, hv["status"], size=9, dur=2.2, keep=0.3, trim=(0.0, 0.0),
              head=0.0, lw=0.01)
        hw.status.set(t + 3.4, text=hv["status"], color=INK)
        hw.status.to(t + 3.4, 0.4, alpha=1.0)
        hw.status.pulse(t + 3.9, 0.7)
        for tx in look_t + [join, ba, bb, rem, a_cell]:
            tx.hide(26.4, 0.4)

        # --- клик
        t = 26.6
        self.code(t, 35.4, "heatmap_controller.py · HeatmapController._on_click()")
        self.say(t, 31.2, "Теперь клик по клетке. Полотно шлёт button_press_event, и его получает "
                          "_on_click. Сначала он кое-что проверяет.")
        cur.click(t + 0.4)
        rem2 = add(Text(10.0, 7.45, "panel.connect(\"button_press_event\", self._on_click)",
                        size=9.5, ha="left", mono=True, color=MUTED))
        rem2.show(t + 0.2, 0.4)
        bc = add(Box(rx, 6.5, 5.6, 0.55, "HeatmapController._on_click(event)", kind="controller",
                     size=11))
        bc.show(t + 0.3, 0.4)
        _send(self, path, t + 0.5, "button_press_event", kind="event", color=EVENT, size=9,
              dur=1.5, keep=1.0, trim=(0.3, 1.2))
        bc.lit(t + 2.0, t + 3.2)
        checks = [(f"cell_at(…) = ({r}, {col})", "✓ клетка есть"),
                  ("event.dblclick = False", "✓ не двойной"),
                  ("event.button = 1", "✓ левая кнопка"),
                  ("panel.navigation_active() = False", "✓ не зум")]
        x_ok = 10.0 + max(measure(a_, 9.5, mono=True)[0] for a_, _b in checks) + 0.25
        for k, (s_, ok) in enumerate(checks):
            for tx in (add(Text(10.0, 5.85 - 0.36 * k, s_, size=9.5, ha="left", mono=True)),
                       add(Text(x_ok, 5.85 - 0.36 * k, ok, size=9.5, ha="left",
                                color=PALETTE["model"][1]))):
                tx.show(t + 2.4 + 0.6 * k, 0.4)
                tx.hide(t + 8.6, 0.4)
        t = 31.4
        self.say(t, 35.4, "Клетка есть, кнопка левая, клик одинарный, режим зума выключен — "
                          "значит, можно открывать точку.")

        # --- show_detail -> DetailController -> окно
        t = 35.6
        self.code(t, 41.4, "main_controller.py · MainController.show_detail()")
        self.say(t, 41.2, f"_on_click вызывает main.show_detail({hv['df_idx']}): номер строки "
                          f"берётся из data.rows[{r}]. Главный контроллер передаёт его дальше.")
        b2 = add(Box(rx, 5.62, 5.6, 0.55, f"MainController.show_detail({hv['df_idx']})",
                     kind="controller", size=11))
        b2.show(t + 0.9, 0.4)
        _send(self, [(xc + 0.12, yc - 0.05), (9.6, yc - 0.05), (9.6, 5.62), (9.95, 5.62)], t + 0.2,
              f"#{hv['df_idx']}", dur=1.3, keep=1.0, trim=(0.3, 0.45))
        _send(self, [(rx, 6.22), (rx, 5.9)], t + 0.4, None, keep=-1, head=0.12)
        b2.lit(t + 1.6, t + 2.6)
        t = 41.6
        self.code(t, 52.0, "detail_controller.py · DetailController.open()")
        self.say(t, 46.6, "DetailController.open(ds, row, window) строит окно вектора RSSI — то "
                          "же самое, что открывается при клике по точке на карте этажа.")
        b3 = add(Box(rx, 4.82, 5.6, 0.55, f"DetailController.open(ds, {hv['df_idx']}, window)",
                     kind="controller", size=10.5))
        b3.show(t + 0.2, 0.4)
        _send(self, [(rx, 5.34), (rx, 5.1)], t + 0.1, None, keep=-1, head=0.1)
        dw = self._detail_window(c, hv, rx, 2.75, 6.1, 3.1, t + 1.0)
        t = 46.8
        self.say(t, 52.0, f"Сверху — сведения о точке #{hv['df_idx']}, ниже — обнаруженные WAP "
                          f"от самого громкого: их {c.det_n} из {ex.n_wap}.")
        dw.title.pulse(t + 0.4, 0.7)
        self.duration = 52.8

    def _detail_window(self, c, hv, x: float, y: float, w: float, h: float,
                       t: float) -> Window:
        """!
        @brief Макет окна DetailView «Запись #(номер) — RSSI по 520 WAP».
        @param c Кэш _prep().
        @param hv ex.hover.
        @param x Центр окна.
        @param y Центр окна.
        @param w Ширина.
        @param h Высота.
        @param t Момент появления.
        @return Окно.
        """
        ex = self.ex
        win = self.add(Window(x, y, w, h, f"Запись #{hv['df_idx']} — RSSI по {ex.n_wap} WAP",
                              size=10, z=8.0))
        top = win.top() - 0.2
        left = -w / 2 + 0.15
        meta = c.det_meta[:8]
        col_x = [left, left + w / 2 - 0.05]
        for i, (k, v) in enumerate(meta):
            yy = top - (i // 2) * 0.27
            xx = col_x[i % 2]
            kt = f"{k}:"
            win.add(Text(xx, yy, kt, size=9, ha="left", weight="bold", z=8.4))
            win.add(Text(xx + measure(kt, 9, weight="bold")[0] + 0.08, yy, str(v), size=9,
                         ha="left", z=8.4))
        yy = top - ((len(meta) + 1) // 2) * 0.27 - 0.08
        win.add(Text(left, yy, f"Обнаружено WAP: {c.det_n} из {ex.n_wap}", size=9, ha="left",
                     z=8.4))
        cb = _checkbox(win, w / 2 - 0.25 - measure("только обнаруженные", 9)[0] - 0.3, yy,
                       "только обнаруженные", True, size=9)
        yy -= 0.33
        tw = w - 0.3
        win.add(Rect(0, yy, tw, 0.27, fc="#eef1f5", ec="#c3c9d1", lw=0.8, r=0.0, z=8.2))
        win.add(Text(left + 0.1, yy, "WAP", size=9, ha="left", weight="bold", z=8.4))
        win.add(Text(0.6, yy, "RSSI, дБм", size=9, weight="bold", z=8.4))
        n_rows = int(max(1, math.floor((yy - 0.27 - (-h / 2 + 0.12)) / 0.25)))
        for k, (nm, v) in enumerate(c.det_items[:n_rows]):
            ry = yy - 0.27 - 0.25 * k
            win.add(Text(left + 0.1, ry, nm, size=9, ha="left", mono=True, z=8.4))
            win.add(Text(0.6, ry, _fmt_rssi(v), size=9, mono=True, z=8.4))
        win.show(t, 0.5)
        win.p0["scale"] = 0.92
        win.to(t, 0.5, "out", scale=1.0)
        return win


# ----------------------------------------------------------------------------
# Сцена 6. Флажок и сортировка WAP
# ----------------------------------------------------------------------------

## @brief Варианты карты в сцене 6 в том порядке, как их переключает пользователь.
OPT_STEPS = [(True, "mean"), (False, "mean"), (True, "mean"), (True, "freq"), (True, "index")]


def _fmt_mean(v: float) -> str:
    """!
    @brief Средний RSSI для таблицы: «−79.1» или «−inf» (WAP ни разу не слышен).
    @param v Значение mean_detected.
    @return Строка с настоящим минусом.
    """
    if not np.isfinite(v):
        return "−inf" if v < 0 else "inf"
    return f"{v:.1f}".replace("-", "−")


def _order_rows(ex, c, key: Tuple[bool, str]) -> List[List[str]]:
    """!
    @brief Строки таблицы «первые три столбца и последний» для варианта карты.
    @param ex Examples.
    @param c Кэш _prep().
    @param key (only_seen, sort_mode).
    @return Строки: место, WAP, средний RSSI, доля.
    """
    o = c.ord[key]
    out = []
    for p in list(range(min(3, o.size))) + [o.size - 1]:
        j = int(o[p])
        out.append([str(p + 1), ex.train.wap_cols[j], _fmt_mean(float(c.mean_by_id[j])),
                    f"{c.freq_by_id[j]:.3f}"])
    out.insert(3, ["…", "…", "…", "…"])
    return out


def _dropdown(scene: Scene, hw: "_HeatWin", t0: float, t1: float, cur: int, target: int,
              t_move: float, size: float = 9.5) -> List[Tuple[float, float]]:
    """!
    @brief Раскрытый список «Сортировка WAP» (как у ttk.Combobox) с переездом подсветки.
    @details Список лежит поверх карты; его надписи помечены allow_overlap —
    перекрытие здесь настоящее и задумано.
    @param scene Сцена.
    @param hw Макет окна heatmap.
    @param t0 Раскрытие.
    @param t1 Сворачивание.
    @param cur Подсвеченный пункт при раскрытии.
    @param target Пункт, к которому переезжает подсветка.
    @param t_move Момент переезда подсветки.
    @param size Кегль.
    @return Центры пунктов в координатах кадра.
    """
    items = list(config.WAP_SORT_LABELS.values())
    w = hw.combo_w
    step = 0.32
    cx, cy = hw.widget_xy("combo")
    y_top = cy - 0.2
    g = scene.add(Group(cx, y_top, z=12))
    g.add(Rect(0, -step * len(items) / 2 - 0.03, w, step * len(items) + 0.06, fc="#ffffff",
               ec="#8a929c", lw=1.0, r=0.03, z=12))
    hl = g.add(Rect(0, -step * (cur + 0.5) - 0.03, w - 0.08, step - 0.04, fc="#cfe3ff", ec="none",
                    r=0.02, z=12.1))
    hl.move(t_move, 0.3, y=-step * (target + 0.5) - 0.03)
    centers = []
    for i, s in enumerate(items):
        yc = -step * (i + 0.5) - 0.03
        tx = g.add(Text(-w / 2 + 0.14, yc, s, size=size, ha="left", z=12.3))
        tx.allow_overlap = True
        centers.append((cx, y_top + yc))
    g.show(t0, 0.25)
    g.hide(t1, 0.25)
    return centers


def _code_lines(scene: Scene, x: float, y0: float, lines: Sequence[str], t0: float, t1: float,
                step: float = 0.34, size: float = 9.5, colors: Optional[Sequence] = None,
                stagger: float = 0.7) -> List[Text]:
    """!
    @brief Строки кода (моноширинные) появляются по очереди и исчезают вместе.
    @param scene Сцена.
    @param x Левый край.
    @param y0 Центр первой строки.
    @param lines Строки.
    @param t0 Появление первой строки.
    @param t1 Исчезновение.
    @param step Шаг строк.
    @param size Кегль.
    @param colors Цвета строк (None — тёмный).
    @param stagger Пауза между строками.
    @return Надписи.
    """
    out = []
    for k, s in enumerate(lines):
        col = colors[k] if colors is not None else INK
        tx = scene.add(Text(x, y0 - step * k, s, size=size, ha="left", mono=True, color=col))
        tx.show(t0 + stagger * k, 0.4)
        tx.hide(t1, 0.4)
        out.append(tx)
    return out


class HeatmapOptions(Scene):
    """!
    @brief Флажок «только WAP, видимые в классе» и список «Сортировка WAP».
    @details Снятие флажка → command → refresh() → draw(…, only_seen=False) →
    build: cols = все 520, у неслышимых WAP среднее −inf, они уходят в конец.
    Выбор в списке → событие ComboboxSelected → refresh() → sort_mode() переводит
    подпись в "freq" / "index" → column_order (np.lexsort((−mean, −freq)))
    или без сортировки. Столбцы карты и столбики долей переезжают на новые
    места; таблица справа показывает первые три столбца и последний.
    """
    chapter = CHAPTER
    title = "Флажок и сортировка WAP"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        c = _prep(ex)
        add = self.add
        n_all = c.n_cols[(False, "mean")]
        orders = [c.ord[k] for k in OPT_STEPS]

        # --- окно с картой (как после сцены 1) и действующие лица справа
        hw = _HeatWin(self, 4.3, 4.52, 8.0, 6.6, two_rows=True)
        hw.win.show(0.1, 0.4)
        fig = _MorphFigure(self, hw.canvas, c.colors_by_id, c.freq_by_id, orders,
                           f"{ex.hm_title}: {c.N} точек x {c.M} WAP", f"WAP ({_sort_label('mean')})",
                           c.groups, c.N)
        fig.show_all(0.2, 0.8)
        hw.status.p0["text"] = _status_default()
        bx = 12.5
        b_ref = add(Box(bx, 7.45, 5.6, 0.55, "HeatmapController.refresh()", kind="controller",
                        size=11))
        b_draw = add(Box(bx, 6.45, 5.6, 0.55, "ClassHeatmapRenderer.draw(…)", kind="lib",
                         size=11))
        b_build = add(Box(bx, 5.45, 5.6, 0.55, "ClassHeatmapBuilder.build(…)", kind="lib",
                          size=11))
        ax_ = 10.3
        a1 = add(Arrow([(ax_, 7.16), (ax_, 6.76)], color=FLOW, lw=2.0, head=0.14, z=6.5))
        a2 = add(Arrow([(ax_, 6.16), (ax_, 5.76)], color=FLOW, lw=2.0, head=0.14, z=6.5))
        arg1 = add(Text(ax_ + 0.22, 6.96, "", size=9.5, ha="left", mono=True))
        arg2 = add(Text(ax_ + 0.22, 5.96, "", size=9.5, ha="left", mono=True))

        # таблица: первые три столбца карты и последний
        tab_x, tab_y = 9.75, 3.42
        cap = add(Text(tab_x, tab_y + 0.27, "столбцы карты слева направо:", size=9.5, ha="left",
                       color=MUTED))
        tab = add(Table(tab_x, tab_y, [0.8, 1.25, 1.85, 1.0], _order_rows(ex, c, OPT_STEPS[0]),
                        header=["место", "WAP", "среднее, дБм", "доля"], row_h=0.3, size=9.5,
                        align=["c", "c", "r", "r"]))
        cap.show(1.2, 0.4)
        tab.show(1.4, 0.5)

        def table_to(t: float, key: Tuple[bool, str]) -> None:
            rows = _order_rows(ex, c, key)
            old = getattr(table_to, "rows", _order_rows(ex, c, OPT_STEPS[0]))
            for r, (ra, rb) in enumerate(zip(old, rows)):
                for k, (va, vb) in enumerate(zip(ra, rb)):
                    if va != vb:
                        tab.set_text(t + 0.05 * r, r, k, vb, 0.5)
            table_to.rows = rows

        def ring(t0: float, t1: float, xy: Tuple[float, float], w: float, h: float = 0.44) -> None:
            rr = add(Rect(xy[0], xy[1], w, h, fc="none", ec=HILITE, lw=2.2, r=0.08, z=9))
            rr.show(t0, 0.25)
            rr.hide(t1, 0.3)

        chk_x, chk_y = hw.widget_xy("chk")
        cb_x, cb_y = hw.widget_xy("combo")
        chk_right = hw.x + hw.chk.right
        gap_x = (chk_right + hw.x + float(hw.png.p0["x"]) - float(hw.png.rect.p0["w"]) / 2) / 2
        path_chk = [(chk_right + 0.12, chk_y), (gap_x, chk_y), (gap_x, cb_y), (8.65, cb_y),
                    (8.65, 7.45), (bx - 2.82, 7.45)]
        path_cb = [(cb_x + hw.combo_w / 2 + 0.08, cb_y), (8.65, cb_y), (8.65, 7.45),
                   (bx - 2.82, 7.45)]
        # посылка <<ComboboxSelected>> широкая: она едет по строке списка и
        # останавливается до поворота, чтобы не налезать на рамки окна и блоков
        cb_trim = (1.3, 0.15 + (7.45 - cb_y) + (bx - 2.82 - 8.65) + 0.15)

        # --- 1. снимаем флажок
        t = 0.4
        self.say(t, 4.6, "В окне heatmap можно менять вид карты. Сначала снимем флажок "
                         "«только WAP, видимые в классе».")
        cur = add(Cursor(7.0, 2.6))
        cur.show(1.0, 0.3)
        cur.go(1.4, 1.3, chk_x - 0.02, chk_y - 0.04)
        cur.click(2.9)
        cur.hide(3.6, 0.3)
        hw.chk.tick.hide(3.0, 0.15)
        for a in (b_ref, b_draw, b_build):
            a.show(1.6, 0.5)

        t = 4.8
        self.code(t, 9.0, "heatmap_view.py · HeatmapView.bind_commands()")
        self.say(t, 9.0, "Флажок связан с refresh(): bind_commands сделал chk_seen.configure("
                         "command=refresh). Клик — и карта перерисуется.")
        _send(self, path_chk, t + 0.2, "клик", dur=1.8, keep=0.6, trim=(0.45, 0.35))
        b_ref.lit(t + 2.0, t + 3.6)

        t = 9.2
        self.code(t, 13.6, "heatmap_controller.py · HeatmapController.refresh()")
        self.say(t, 13.6, "refresh() читает окно: флажок only_seen.get() = False, список "
                          "sort_mode() = \"mean\" — и зовёт художника.")
        arg1.set(t + 0.4, text="only_seen=False, sort_mode=\"mean\"")
        a1.draw(t + 0.3, 0.5)
        arg1.show(t + 0.5, 0.4)
        b_draw.lit(t + 1.0, t + 2.2)
        arg2.set(t + 2.0, text="build(idx, False, \"mean\")")
        a2.draw(t + 1.9, 0.5)
        arg2.show(t + 2.1, 0.4)
        b_build.lit(t + 2.6, t + 4.2)

        # --- 2. build без seen_columns
        t = 13.8
        self.code(t, 19.6, "heatmap.py · ClassHeatmapBuilder.build()")
        self.say(t, 19.6, f"Флажок снят — шаг seen_columns пропускается: cols = np.arange({ex.n_wap}), "
                          f"в карту идут все {ex.n_wap} WAP подряд.")
        _code_lines(self, 9.75, 4.75, [
            f"cols = np.arange({ex.n_wap})            # 0 … {ex.n_wap - 1}",
            "if only_seen: cols = seen_columns(det)   # пропуск"],
            t + 0.4, 30.8, colors=[INK, "#9aa1aa"])

        # --- 3. среднее −inf, карта становится шире
        t = 19.8
        self.code(t, 26.0, "math_core.py · RssiStatistics.mean_detected()")
        self.say(t, 26.0, "У WAP, которого в классе не слышно ни разу, среднего нет: nan → −inf. "
                          "Сортировка по убыванию отправляет такие столбцы в самый конец.")
        _code_lines(self, 9.75, 4.07, ["mean = nan_to_num(…, nan=−inf)   # «нет ни одного да»"],
                            t + 0.4, 30.8)
        fig.morph(t + 1.6, 1, 2.4)
        fig.title.change(t + 2.6, f"{ex.hm_title}: {c.N} точек x {n_all} WAP", 0.6)
        table_to(t + 2.8, OPT_STEPS[1])
        fig.title.pulse(t + 3.4, 0.7)

        t = 26.2
        gx0 = fig.xpos(0) + (fig.mx1 - fig.mx0) * c.M / n_all
        gcx, gcy = (gx0 + fig.mx1) / 2, (fig.my0 + fig.my1) / 2
        self.say(t, 30.6, f"Справа выросла серая полоса: {c.unseen} WAP, которых этот этаж не слышит "
                          f"вовсе. Карта стала шире, но новых сведений в ней нет.")
        gr = add(Rect(gcx, gcy, fig.mx1 - gx0 + 0.06, fig.my1 - fig.my0 + 0.06, fc="none",
                      ec=HILITE, lw=2.4, r=0.04, z=5))
        gr.show(t + 0.3, 0.3)
        gr.hide(t + 4.2, 0.4)
        gl = add(Text(gcx, gcy, f"{c.unseen} WAP:\nни одного «да»", size=11, weight="bold",
                      color="#3b4250", z=5.1))
        gl.show(t + 0.6, 0.4)
        gl.hide(t + 4.2, 0.4)
        ring(t + 0.6, t + 4.2, (tab_x + 2.45, tab_y - 0.3 * 5.5), 4.95, 0.34)

        # --- 4. флажок обратно
        t = 30.8
        self.say(t, 34.6, f"Вернём флажок: seen_columns снова отбирает слышимые WAP, и карта "
                          f"сжимается до {c.M} столбцов.")
        cur.show(t, 0.3)
        cur.go(t + 0.2, 0.8, chk_x - 0.02, chk_y - 0.04)
        cur.click(t + 1.1)
        cur.hide(t + 1.8, 0.3)
        hw.chk.tick.show(t + 1.2, 0.15)
        _send(self, path_chk, t + 1.3, "клик", dur=1.2, keep=0.3, trim=(0.45, 0.35))
        arg1.change(t + 2.4, "only_seen=True, sort_mode=\"mean\"")
        arg2.change(t + 2.6, "build(idx, True, \"mean\")")
        fig.morph(t + 2.0, 2, 1.6)
        fig.title.change(t + 2.6, f"{ex.hm_title}: {c.N} точек x {c.M} WAP", 0.6)
        table_to(t + 2.6, OPT_STEPS[2])

        # --- 5. список: «по частоте обнаружения»
        labels = list(config.WAP_SORT_LABELS.values())
        keys = list(config.WAP_SORT_LABELS.keys())
        i_mean, i_freq, i_index = keys.index("mean"), keys.index("freq"), keys.index("index")
        t = 34.8
        self.say(t, 39.6, f"Теперь список «Сортировка WAP». Откроем его и выберем "
                          f"«{labels[i_freq]}».")
        cur.show(t, 0.3)
        cur.go(t + 0.2, 1.0, cb_x + hw.combo_w / 2 - 0.25, cb_y - 0.04)
        cur.click(t + 1.4)
        items = _dropdown(self, hw, t + 1.5, t + 3.1, i_mean, i_freq, t + 2.6)
        cur.go(t + 1.9, 0.8, items[i_freq][0] + 0.2, items[i_freq][1] - 0.04)
        cur.click(t + 2.9)
        cur.hide(t + 3.5, 0.3)
        hw.combo.label.change(t + 3.1, labels[i_freq] + "  ▾", 0.4)

        t = 39.8
        self.code(t, 45.0, "heatmap_view.py · HeatmapView.sort_mode()")
        self.say(t, 45.0, f"Выбор пункта шлёт <<ComboboxSelected>> — снова refresh(). А sort_mode() "
                          f"переводит подпись в слово: «{labels[i_freq]}» → \"freq\".")
        _send(self, path_cb, t + 0.2, "<<ComboboxSelected>>", kind="event", color=EVENT, size=9,
              dur=1.6, keep=0.4, trim=cb_trim)
        b_ref.lit(t + 1.8, t + 3.0)
        code3 = _code_lines(self, 9.75, 4.75, [
            f"lbl = \"{labels[i_freq]}\"",
            "next(k for k, v in WAP_SORT_LABELS.items()",
            "     if v == lbl)                → \"freq\""],
            t + 1.4, 51.6)
        arg1.change(t + 3.4, "only_seen=True, sort_mode=\"freq\"")
        arg2.change(t + 3.8, "build(idx, True, \"freq\")")
        b_build.lit(t + 4.0, t + 5.0)

        # --- 6. column_order для "freq"
        t = 45.2
        self.code(t, 51.6, "math_core.py · RssiStatistics.column_order()")
        self.say(t, 51.6, "column_order для \"freq\": np.lexsort((−mean, −freq)) — главный ключ теперь "
                          "доля. Слева встают WAP, которых слышно чаще всего: столбики — лесенкой.")
        for tx in code3:
            tx.hide(t + 0.1, 0.3)
        _code_lines(self, 9.75, 4.75, [
            "order = np.lexsort((−mean, −freq))",
            "# главный ключ — последний: −freq,",
            "# при равной доле раньше тот, кто громче"],
            t + 0.5, 51.6, colors=[INK, MUTED, MUTED])
        fig.morph(t + 1.4, 3, 2.6)
        fig.xlabel.change(t + 2.0, f"WAP ({labels[i_freq]})", 0.5)
        table_to(t + 2.4, OPT_STEPS[3])

        # --- 7. «по номеру WAP»
        t = 51.8
        self.code(t, 58.6, "heatmap.py · ClassHeatmapBuilder.build()")
        self.say(t, 54.6, f"Последний пункт списка — «{labels[i_index]}». Выберем его.")
        self.say(t + 3.0, 58.6, f"«{labels[i_index]}» → \"index\". build() сортирует только для "
                                f"\"mean\" и \"freq\", поэтому столбцы идут по возрастанию номера, "
                                f"как их вернул seen_columns.")
        cur.show(t, 0.3)
        cur.go(t + 0.1, 0.8, cb_x + hw.combo_w / 2 - 0.25, cb_y - 0.04)
        cur.click(t + 1.0)
        items = _dropdown(self, hw, t + 1.1, t + 2.6, i_freq, i_index, t + 2.0)
        cur.go(t + 1.4, 0.6, items[i_index][0] + 0.2, items[i_index][1] - 0.04)
        cur.click(t + 2.4)
        cur.hide(t + 3.0, 0.3)
        hw.combo.label.change(t + 2.6, labels[i_index] + "  ▾", 0.4)
        _send(self, path_cb, t + 2.8, "<<ComboboxSelected>>", kind="event", color=EVENT, size=9,
              dur=1.2, keep=0.3, trim=cb_trim)
        arg1.change(t + 3.6, "only_seen=True, sort_mode=\"index\"")
        arg2.change(t + 3.8, "build(idx, True, \"index\")")
        first = ", ".join(ex.train.wap_cols[int(j)] for j in c.ord[OPT_STEPS[4]][:3])
        _code_lines(self, 9.75, 4.75, [
            "if sort_mode in (\"mean\", \"freq\"): …   # пропуск",
            f"cols = seen_columns(det) → {first}, …"],
            t + 3.2, 58.6, colors=["#9aa1aa", INK])
        fig.morph(t + 4.0, 4, 2.4)
        fig.xlabel.change(t + 4.6, f"WAP ({labels[i_index]})", 0.5)
        table_to(t + 4.6, OPT_STEPS[4])

        # --- итог
        t = 58.8
        self.say(t, 63.4, "Флажок и список не трогают модель и главное окно: они лишь заново рисуют "
                          "эту карту через refresh(). Данные класса те же — меняется только вид.")
        b_ref.lit(t + 0.4, t + 2.4)
        self.duration = 64.0
        _glyphify(self)


# ----------------------------------------------------------------------------
# Сцена 7. Кнопки ◀ ▶ и событие «redrawn»
# ----------------------------------------------------------------------------

## @brief Строки MainController.step_class() (сокращённый код).
STEP_LINES = ["self.sync_selection()",
              "bld, flr = self.model.neighbour_class(+1)",
              "self.view.building = bld",
              "self._refresh_floor_list()",
              "self.view.floor = flr",
              "self._refresh_space_list()",
              "self.redraw()"]


class _MainWin:
    """!
    @brief Небольшой макет главного окна MainView: списки Здание / Этаж /
    Помещение, строка информации и карта точек этажа.
    @details Точки — настоящие выборки ViewerModel.sample_points() (первая —
    при запуске, вторая — после ▶), цвет — число обнаруженных WAP (viridis),
    как у FloorPointsPlotter.draw(). Кнопки панели в этом макете опущены.
    """

    def __init__(self, scene: Scene, x: float, y: float, w: float, h: float, ex, c,
                 size: float = 9.5, z: float = 1.0):
        """!
        @brief Строит макет.
        @param scene Сцена.
        @param x Центр.
        @param y Центр.
        @param w Ширина.
        @param h Высота.
        @param ex Examples.
        @param c Кэш _prep().
        @param size Кегль виджетов.
        @param z Порядок наложения.
        """
        self.x, self.y = x, y
        win = scene.add(Window(x, y, w, h, "UJIndoorLoc — просмотр точек по помещениям",
                               size=9.5, z=z))
        self.win = win
        ry = win.top() - 0.25
        xx = -w / 2 + 0.18
        ## @brief Списки: bld, floor, space.
        self.combos: Dict[str, Box] = {}
        ## @brief Центры списков в координатах кадра.
        self.xy: Dict[str, Tuple[float, float]] = {}
        ## @brief Ширины списков.
        self.cw: Dict[str, float] = {}
        for key, lab, val, cw in (("bld", "Здание:", str(ex.b0), 0.62),
                                  ("floor", "Этаж:", str(ex.f0), 0.62),
                                  ("space", "Помещение:", config.ALL, 1.0)):
            lw_ = measure(lab, size)[0]
            win.label(lab, xx, ry, size=size)
            cx = xx + lw_ + 0.08 + cw / 2
            self.combos[key] = win.combo(val, cx, ry, w=cw, h=0.32, size=size)
            self.xy[key] = (x + cx, y + ry)
            self.cw[key] = cw
            xx += lw_ + 0.08 + cw + 0.25
        ## @brief Строка информации.
        self.info = win.label(ex.info0, -w / 2 + 0.18, ry - 0.36, size=9, color="#3b4250")
        ax_top = ry - 0.36 - 0.5
        ax_bot = -h / 2 + 0.12
        ax_w = w - 1.2
        ax_cx = -0.25
        ## @brief Заголовок карты точек.
        self.title = win.add(Text(ax_cx, ax_top + 0.2, ex.title0, size=9.5, z=z + 0.3))
        win.add(Rect(ax_cx, (ax_top + ax_bot) / 2, ax_w, ax_top - ax_bot, fc="#ffffff",
                     ec="#8a929c", lw=0.8, r=0.0, z=z + 0.2))
        grad = matplotlib.colormaps["viridis"](np.linspace(1, 0, 128))[:, None, :]
        win.add(Img(_u8(grad), ax_cx + ax_w / 2 + 0.2, (ax_top + ax_bot) / 2, 0.12,
                    ax_top - ax_bot, z=z + 0.2))
        ## @brief Точки до и после ▶.
        self.dots = []
        for (px, py), counts in (c.pts0, c.pts1):
            xs, ys = fit_xy(px, py, ax_cx - ax_w / 2, ax_bot, ax_w, ax_top - ax_bot, equal=True,
                            pad=0.07)
            self.dots.append(win.add(Dots(xs, ys, values=counts, cmap="viridis", size=11, lw=0.25,
                                          z=z + 0.4)))
        self.dots[1].p0["alpha"] = 0.0

    def ring(self, scene: Scene, key: str, t0: float, t1: float) -> None:
        """!
        @brief Оранжевая рамка вокруг списка на отрезке времени.
        @param scene Сцена.
        @param key bld | floor | space.
        @param t0 Появление.
        @param t1 Исчезновение.
        """
        x, y = self.xy[key]
        rr = scene.add(Rect(x, y, self.cw[key] + 0.14, 0.44, fc="none", ec=HILITE, lw=2.2, r=0.08,
                            z=9))
        rr.show(t0, 0.25)
        rr.hide(t1, 0.3)


def _circle_pts(cx: float, cy: float, r: float, n: int = 20) -> List[Tuple[float, float]]:
    """!
    @brief Вершины многоугольника-круга.
    @param cx Центр.
    @param cy Центр.
    @param r Радиус.
    @param n Число вершин.
    @return Точки.
    """
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(cx + r * math.cos(v), cy + r * math.sin(v)) for v in a]


class _Bell:
    """!
    @brief Нарисованный школьный звонок: купол, ушко, язычок и звуковые кольца.
    @details Модель ViewerModel в этой сцене — «звонок»: emit("redrawn")
    звонит, а подписчики сами откликаются.
    """

    def __init__(self, scene: Scene, x: float, y: float, h: float = 0.95, z: float = 4.0):
        """!
        @brief Строит звонок.
        @param scene Сцена.
        @param x Центр.
        @param y Центр.
        @param h Высота.
        @param z Порядок наложения.
        """
        self.scene, self.x, self.y = scene, x, y
        ## @brief Масштаб (единиц кадра на единицу рисунка).
        self.u = u = h / 1.2
        uu = np.linspace(0.0, 1.0, 25)
        yy = 0.5 - 0.85 * uu
        ww = 0.14 + 0.27 * np.sin(uu * np.pi / 2) ** 0.9 + 0.14 * uu ** 8
        body = [(w * u, v * u) for w, v in zip(ww, yy)] + \
               [(-w * u, v * u) for w, v in zip(ww[::-1], yy[::-1])]
        ## @brief Купол, ушко, язычок.
        self.parts: List[Actor] = [
            scene.add(Poly(x, y, _circle_pts(0, -0.42 * u, 0.1 * u), fc="#8a6d1a", ec="#6b5414",
                           lw=1.0, z=z)),
            scene.add(Poly(x, y, body, fc="#f2c14e", ec="#8a6d1a", lw=1.4, z=z + 0.1)),
            scene.add(Poly(x, y, _circle_pts(0, 0.58 * u, 0.09 * u), fc="#f2c14e", ec="#8a6d1a",
                           lw=1.2, z=z + 0.1)),
        ]
        for a in self.parts:
            a.p0["alpha"] = 0.0

    def show(self, t: float, dur: float = 0.4) -> None:
        """!
        @brief Появление.
        @param t Момент.
        @param dur Длительность.
        """
        for a in self.parts:
            a.show(t, dur)

    def hide(self, t: float, dur: float = 0.4) -> None:
        """!
        @brief Исчезновение.
        @param t Момент.
        @param dur Длительность.
        """
        for a in self.parts:
            a.hide(t, dur)

    def ring(self, t: float, times: int = 3, r1: float = 1.05) -> None:
        """!
        @brief Звон: язычок качается, купол «вздыхает», расходятся кольца.
        @param t Начало.
        @param times Сколько ударов.
        @param r1 Конечный радиус колец.
        """
        clap = self.parts[0]
        for k in range(times):
            tb = t + 0.6 * k
            b = self.scene.add(Dot(self.x, self.y, 0.3, fc="none", ec=EVENT, lw=2.2, z=3.2))
            b.p0["alpha"] = 0.0
            b.set(tb, alpha=1.0, r=0.62 * self.u)
            b.to(tb, 0.7, "out", r=r1, alpha=0.0)
            clap.to(tb, 0.15, x=self.x - 0.1 * self.u)
            clap.to(tb + 0.15, 0.2, x=self.x + 0.1 * self.u)
            clap.to(tb + 0.35, 0.15, x=self.x)
            for a in self.parts[1:]:
                a.pulse(tb, 0.35)


class HeatmapNext(Scene):
    """!
    @brief Кнопка ▶: step_class(+1) → sync_selection, neighbour_class (по
    кругу), списки главного окна, redraw() → notify_redrawn() →
    emit("redrawn") → подписчики → HeatmapController._on_redrawn → refresh()
    → новая карта класса. ◀ — то же с −1.
    """
    chapter = CHAPTER
    title = "Кнопки ◀ ▶ и звонок «redrawn»"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        c = _prep(ex)
        add = self.add
        n_cls = len(ex.classes)
        b0, f0 = ex.b0, ex.f0
        b1, f1 = (int(v) for v in ex.next_bf)
        n2c = int(c.next_data.cols.size)

        # --- окна и действующие лица
        hw = _HeatWin(self, 3.85, 4.52, 7.1, 6.6, two_rows=True)
        hw.win.show(0.1, 0.4)
        xl = f"WAP ({_sort_label('mean')})"
        fig1 = _HeatFigure(self, hw.canvas, ex.hm_rgba, [ex.hm.freq],
                           f"{ex.hm_title}: {c.N} точек x {c.M} WAP", xl, c.groups, c.N)
        fig1.show_all(0.2, 0.8)
        fig2 = _HeatFigure(self, hw.canvas, ex.next_rgba, [c.next_data.freq],
                           f"{ex.next_title}: {ex.next_n} точек x {n2c} WAP", xl, c.next_groups,
                           ex.next_n)
        hw.status.p0["text"] = _status_default()
        mw = _MainWin(self, 11.7, 2.75, 8.0, 3.1, ex, c)
        mw.win.show(0.3, 0.4)
        mc = add(Box(9.35, 7.45, 3.1, 0.62, "MainController", sub="step_class(+1)",
                     kind="controller", size=12))
        vm = add(Box(14.0, 7.45, 3.2, 0.62, "ViewerModel", sub=f"здание {b0}, этаж {f0}",
                     kind="model", size=12))
        mc.show(0.5, 0.4)
        vm.show(0.6, 0.4)
        rec = _Recipe(self, 7.85, 6.78, 4.3, STEP_LINES, step=0.3, size=9.5)

        # --- 1. клик ▶
        t = 0.4
        self.say(t, 4.6, "Нажмём ▶ — «следующий класс». Окно heatmap не меняет карту само: оно "
                         "просит главный контроллер перейти к соседнему классу.")
        nx, ny = hw.widget_xy("next")
        cur = add(Cursor(6.2, 2.6))
        cur.show(1.0, 0.3)
        cur.go(1.4, 1.3, nx - 0.05, ny - 0.05)
        cur.click(2.9)
        hw.next.press(2.9)
        cur.hide(3.5, 0.3)

        t = 4.8
        self.code(t, 9.4, "main_controller.py · MainController.step_class()")
        self.say(t, 9.4, "▶ привязан к lambda: main.step_class(+1). Сначала sync_selection(): модель "
                         f"запоминает то, что выбрано сейчас, — здание {b0}, этаж {f0}.")
        cb_x, cb_y = hw.widget_xy("combo")
        gap_y = (ny + cb_y) / 2
        path = [(nx, ny - 0.19), (nx, gap_y), (cb_x + hw.combo_w / 2 + 0.25, gap_y),
                (cb_x + hw.combo_w / 2 + 0.25, cb_y), (7.6, cb_y), (7.6, 7.45), (7.78, 7.45)]
        lead = abs(gap_y - ny + 0.19) + (cb_x + hw.combo_w / 2 + 0.25 - nx) + abs(gap_y - cb_y)
        _send(self, path, t + 0.1, "клик ▶", dur=1.6, keep=0.5, trim=(lead + 0.55, 0.45),
              lw=1.8)
        mc.lit(t + 1.6, t + 3.2)
        rec.show(t + 0.6, 0.08)
        rec.go(t + 1.9, 0)
        vm.lit(t + 2.6, t + 4.2)
        vm.sub.pulse(t + 2.8, 0.7)

        # --- 2. neighbour_class: по кругу
        t = 9.6
        self.code(t, 16.4, "models.py · ViewerModel.neighbour_class()")
        self.say(t, 16.4, f"neighbour_class(+1): все {n_cls} классов стоят по кругу, как числа на "
                          f"часах. Номер текущего плюс один: ({c.k0} + 1) % {n_cls} = {c.k1} — "
                          f"это класс ({b1}, {f1}).")
        rec.go(t + 0.2, 1)
        _send(self, [(10.95, 7.55), (12.35, 7.55)], t + 0.3, "+1", dur=0.8, keep=0.3,
              trim=(0.3, 0.3), head=0.14)
        vm.lit(t + 1.0, t + 6.2)
        rc_x, rc_y, rad = 14.0, 5.88, 0.95
        ring_parts: List[Actor] = []

        def ang(k: int) -> float:
            return math.pi / 2 - 2 * math.pi * k / n_cls

        for k in range(n_cls):
            px, py = rc_x + rad * math.cos(ang(k)), rc_y + rad * math.sin(ang(k))
            d = add(Dot(px, py, 0.16, fc="#fde6cc" if k == c.k0 else "#ffffff", ec="#7a828c",
                        lw=1.0, z=3.0))
            tx = add(Text(px, py, str(k), size=9, mono=True, z=3.5))
            for a in (d, tx):
                a.show(t + 0.9 + 0.06 * k, 0.3)
            ring_parts += [d, tx]
            if k == c.k1:
                d.to(t + 4.6, 0.4, fc="#fde6cc")
        a0, a1 = ang(c.k0), ang(c.k0) - 2 * math.pi * ((c.k1 - c.k0) % n_cls) / n_cls
        arc = [(rc_x + rad * math.cos(a), rc_y + rad * math.sin(a))
               for a in np.linspace(a0, a1, 16)]
        ptr = add(Dot(arc[0][0], arc[0][1], 0.21, fc="none", ec=HILITE, lw=2.6, z=3.6))
        ptr.show(t + 2.0, 0.3)
        ptr.along(t + 3.4, 1.1, arc)
        f1t = add(Text(rc_x, rc_y + 0.15, f"({c.k0} + 1) % {n_cls}", size=9, mono=True, z=3.5))
        f2t = add(Text(rc_x, rc_y - 0.17, f"= {c.k1}", size=9.5, mono=True, weight="bold", z=3.5))
        f1t.show(t + 2.4, 0.4)
        f2t.show(t + 3.2, 0.4)
        res = add(Text(rc_x, rc_y - rad - 0.42, f"classes()[{c.k1}] = ({b1}, {f1})", size=9.5,
                       mono=True))
        res.show(t + 4.8, 0.4)
        ring_parts += [ptr, f1t, f2t, res]
        _send(self, [(12.35, 7.33), (10.95, 7.33)], t + 5.4, f"({b1}, {f1})", dur=0.8, keep=0.3,
              trim=(0.42, 0.42), head=0.14)
        rec.lines[1].change(t + 6.3, f"bld, flr = ({b1}, {f1})", 0.5)
        for a in ring_parts:
            a.hide(16.6, 0.5)

        # --- 3. списки главного окна
        t = 16.6
        self.code(t, 22.2, "main_controller.py · MainController.step_class()")
        self.say(t, 22.2, f"Главное окно получает новый выбор: view.building = {b1}, список этажей "
                          f"обновляется, view.floor = {f1}, список помещений — заново, с «{config.ALL}».")

        def to_main(i: int, tt: float, text: str) -> None:
            y_ = 6.78 - 0.3 * i
            x_ = 7.85 + measure(rec.lines[i].p0["text"], 9.5, mono=True)[0]
            _send(self, [(x_ + 0.15, y_), (12.6, y_), (12.6, 4.36)], tt, text, dur=1.0, keep=0.2,
                  trim=(0.25, 0.3), size=9.5, head=0.14, lw=1.8,
                  along=[(12.6, y_ - 0.1), (12.6, 4.36)])

        # посылки едут по одной: следующая выезжает, когда предыдущая уже погасла
        rec.go(t + 0.2, 2)
        to_main(2, t + 0.4, f"bld = {b1}")
        mw.ring(self, "bld", t + 1.4, t + 2.4)
        mw.combos["bld"].pulse(t + 1.5, 0.6)
        rec.go(t + 1.6, 3)
        floors = "[" + ", ".join(str(v) for v in c.floors_next) + "]"
        to_main(3, t + 1.8, f"этажи {floors}")
        mw.ring(self, "floor", t + 2.8, t + 3.7)
        mw.combos["floor"].pulse(t + 2.9, 0.6)
        rec.go(t + 3.0, 4)
        to_main(4, t + 3.2, f"flr = {f1}")
        mw.ring(self, "floor", t + 4.2, t + 5.1)
        mw.combos["floor"].label.change(t + 4.3, f"{f1}  ▾", 0.4)
        rec.go(t + 4.4, 5)
        to_main(5, t + 4.6, f"{config.ALL} + {len(c.spaces_next)} помещ.")
        mw.ring(self, "space", t + 5.6, t + 6.4)
        mw.combos["space"].pulse(t + 5.7, 0.6)

        # --- 4. redraw: новый этаж в главном окне
        t = 22.4
        self.code(t, 28.0, "main_controller.py · MainController.redraw()")
        n_pts = int(np.asarray(c.pts1[1]).size)
        self.say(t, 28.0, f"redraw() рисует новый этаж: модель запоминает ({b1}, {f1}), выбирает "
                          f"{n_pts} точек, FloorPointsPlotter их рисует — как при запуске программы.")
        rec.go(t + 0.2, 6)
        y6 = 6.78 - 0.3 * 6
        x6 = 7.85 + measure(STEP_LINES[6], 9.5, mono=True)[0]
        _send(self, [(x6 + 0.15, y6), (12.9, y6), (12.9, 7.14)], t + 0.4,
              f"({b1}, {f1})", dur=1.4, keep=0.2, trim=(0.25, 0.4), head=0.14, lw=1.8,
              along=[(12.9, y6 + 0.1), (12.9, 7.14)])
        vm.sub.change(t + 1.9, f"здание {b1}, этаж {f1}", 0.5)
        vm.lit(t + 1.8, t + 3.0)
        _send(self, [(15.0, 7.13), (15.0, 4.36)], t + 2.6, f"{n_pts} точек", dur=1.0, keep=0.2,
              trim=(0.35, 0.3), size=9.5, head=0.14, lw=1.8)
        mw.dots[0].hide(t + 3.4, 0.6)
        mw.dots[1].show(t + 3.6, 0.2)
        mw.dots[1].pop_in(t + 3.6, 1.4)
        mw.title.change(t + 3.6, c.title1, 0.5)
        mw.info.change(t + 4.0, c.info1, 0.5)

        # --- 5. звонок модели
        t = 28.2
        self.code(t, 33.6, "models.py · ViewerModel.notify_redrawn()")
        self.say(t, 33.6, "В самом конце redraw() модель звонит в звонок: notify_redrawn() → "
                          "emit(\"redrawn\"). Сама модель не знает, какие окна открыты, — она просто "
                          "звонит.")
        rec.hide(t + 0.2)
        mc.sub.change(t + 0.3, "redraw() → готово", 0.4)
        vm.sub.change(t + 0.6, "emit(\"redrawn\")", 0.5)
        vm.lit(t + 0.8, t + 4.6)
        bell = _Bell(self, 14.0, 5.85)
        bell_link = add(Arrow([(14.0, 7.13), (14.0, 6.52)], color=EVENT, lw=2.0, head=0.14,
                              dashed=True, z=6.5))
        bell_cap = add(Text(14.0, 4.62, "звонок «redrawn»", size=10, color="#1d6f6a"))
        bell_link.draw(t + 0.7, 0.4)
        bell.show(t + 0.9, 0.4)
        bell_cap.show(t + 1.1, 0.4)
        bell.ring(t + 1.5, times=3)
        bell.ring(t + 3.4, times=2)
        for a in (bell_link, bell_cap):
            a.hide(33.3, 0.4)
        bell.hide(33.3, 0.4)

        # --- 6. Observable.emit: список подписчиков
        t = 33.8
        self.code(t, 39.6, "mvc.py · Observable.emit()")
        self.say(t, 39.6, "Observable.emit по очереди вызывает всех, кто подписался через listen: "
                          "HeatmapController._on_redrawn и, если открыто окно эталона, "
                          "PrototypeController._on_redrawn.")
        card = add(Group(0, 0))
        card.add(Rect(14.0, 5.72, 3.3, 1.5, fc=PALETTE["event"][0], ec=PALETTE["event"][1], lw=1.4,
                      r=0.1, z=2.0))
        card.add(Text(14.0, 6.22, "подписчики «redrawn»:", size=9.5, weight="bold", z=2.5))
        hl1 = card.add(Rect(14.0, 5.88, 3.1, 0.28, fc="#fff4c2", ec="none", r=0.04, z=2.1))
        hl1.p0["alpha"] = 0.0
        card.add(Text(12.5, 5.88, "HeatmapController._on_redrawn", size=9, mono=True, ha="left",
                      z=2.5))
        card.add(Text(12.5, 5.55, "PrototypeController._on_redrawn", size=9, mono=True, ha="left",
                      color=MUTED, z=2.5))
        card.add(Text(12.5, 5.25, "(если открыто окно эталона)", size=9, ha="left", color=MUTED,
                      z=2.5))
        card.p0["alpha"] = 0.0
        card.show(t + 0.3, 0.5)
        ev = add(Arrow([(14.0, 7.13), (14.0, 6.5)], color=EVENT, lw=2.0, head=0.14, dashed=True,
                       z=6.5))
        ev.draw(t + 0.2, 0.4)
        hl1.show(t + 1.2, 0.3)
        hc = add(Box(9.35, 5.88, 3.1, 0.62, "HeatmapController", sub="_on_redrawn()",
                     kind="controller", size=12))
        hc.show(t + 1.0, 0.4)
        _send(self, [(12.33, 5.88), (10.92, 5.88)], t + 1.6, "redrawn", kind="event", color=EVENT,
              size=9.5, dur=1.0, keep=0.6, trim=(0.4, 0.3), head=0.14)
        hc.lit(t + 2.6, t + 4.0)
        hl1.to(t + 3.4, 0.4, y=5.55)
        hl1.to(t + 3.4, 0.4, fc="#eceff3")
        for a in (card, ev):
            a.hide(39.8, 0.4)

        # --- 7. _on_redrawn: окно открыто? → refresh()
        t = 39.8
        self.code(t, 45.0, "heatmap_controller.py · HeatmapController._on_redrawn()")
        self.say(t, 45.0, "_on_redrawn спрашивает: окно ещё открыто? view.exists() — да, значит "
                          "refresh(). А если окно закрыли — detach(), и звонок его больше не "
                          "тревожит.")
        hc_lines = _code_lines(self, 7.85, 5.2, ["if self.view.exists():   # True",
                                                 "    self.refresh()",
                                                 "else: self.detach()"],
                               t + 0.5, 52.2, step=0.3, colors=[INK, INK, "#9aa1aa"], stagger=0.8)
        hc.sub.change(t + 2.6, "refresh()", 0.4)

        # --- 8. refresh(): новый класс → новая карта
        t = 45.2
        self.code(t, 52.0, "heatmap_controller.py · HeatmapController.refresh()")
        self.say(t, 52.0, f"refresh() берёт у модели новый класс — class_subset(): {ex.next_n} строк "
                          f"и «{ex.next_title}», — и художник рисует новую карту.")
        _send(self, [(10.92, 6.08), (12.2, 6.08), (12.2, 7.33), (12.38, 7.33)], t + 0.2,
              "class_subset()", size=9, dur=1.2, keep=0.2, trim=(1.15, 0.4), head=0.14, lw=1.8)
        vm.sub.change(t + 1.3, f"здание {b1}, этаж {f1}", 0.4)
        vm.lit(t + 1.3, t + 2.4)
        _send(self, [(13.6, 7.13), (13.6, 5.78), (10.92, 5.78)], t + 1.8,
              _wrap_title(ex.next_n, ex.next_title), size=9, dur=1.5, keep=0.4, trim=(0.55, 1.0))
        hc.lit(t + 3.3, t + 4.6)
        hx, hy = hw.widget_xy("combo")
        _send(self, [(7.78, 5.88), (7.6, 5.88), (7.6, hy), (hx + hw.combo_w / 2 + 0.3, hy)], t + 3.4,
              "draw(…)", size=9, dur=0.9, keep=0.6, trim=(0.5, 0.35), head=0.14, lw=1.8)
        for a in fig1.content():
            a.hide(t + 4.0, 0.5)
        fig2.show_content(t + 4.3, 1.4)
        fig2.title.pulse(t + 5.6, 0.7)

        # --- 9. итог: звонок
        t = 52.2
        self.say(t, 58.0, "Вот и весь фокус: модель — как школьный звонок. Зазвенел — и все "
                          "подписанные окна обновились сами. Никто не бегает по окнам вручную.")
        vm.sub.change(t + 0.2, f"здание {b1}, этаж {f1}", 0.3)
        hc.sub.change(t + 0.4, "_on_redrawn()", 0.4)
        bell2 = _Bell(self, 14.0, 5.85)
        bell2.show(t + 0.3, 0.4)
        bell2.ring(t + 0.9, times=2)
        _send(self, [(12.9, 5.88), (10.92, 5.88)], t + 1.6, "redrawn", kind="event", color=EVENT,
              size=9.5, dur=0.9, keep=0.5, trim=(0.45, 0.3), head=0.14)
        hc.lit(t + 2.5, t + 3.6)
        hw.win.title.pulse(t + 3.0, 0.7)
        fig2.title.pulse(t + 3.2, 0.7)
        bell2.hide(57.8, 0.4)

        # --- 10. кнопка ◀
        t = 58.2
        prev = (c.k0 - 1) % n_cls
        pb, pf = ex.classes[prev]
        self.say(t, 63.0, f"Кнопка ◀ — то же самое с −1: ({c.k1} − 1) % {n_cls} = {c.k0}, назад к "
                          f"({b0}, {f0}). А от первого класса ◀ уводит по кругу к последнему: "
                          f"({c.k0} − 1) % {n_cls} = {prev}, это ({pb}, {pf}).")
        px_, py_ = hw.widget_xy("prev")
        cur.show(t, 0.3)
        cur.go(t + 0.3, 1.0, px_ - 0.05, py_ - 0.05)
        cur.hide(t + 2.0, 0.3)
        rr = add(Rect(px_, py_, 0.52, 0.44, fc="none", ec=HILITE, lw=2.2, r=0.08, z=9))
        rr.show(t + 1.3, 0.3)
        mc.sub.change(t + 1.4, "step_class(-1)", 0.4)
        mc.lit(t + 1.6, t + 3.4)
        self.duration = 63.6
        _glyphify(self)


## @brief Сцены модуля по порядку.
SCENES = [HeatmapOpen, HeatmapRows, HeatmapStats, HeatmapDraw, HeatmapHover,
          HeatmapOptions, HeatmapNext]
