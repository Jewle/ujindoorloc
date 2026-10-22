# -*- coding: utf-8 -*-
"""!
@file scenes_research1.py
@brief Часть 3 презентации: эталон класса и подготовка исследования.

@details Сцены по порядку:
- кнопка «Эталон класса»: MainController.open_prototype() →
  PrototypeController и PrototypeView, помощники builder/plotter, подписка
  на «redrawn» и первый refresh();
- нормировка RSSI: RssiMath.to_unit_range() (100 → −105, обрезка,
  (x + 105) / 105) и normalize_energy() (длина вектора 1);
- эталон = среднее нормированных векторов класса
  (PrototypeClassifier.class_mean), ClassPrototype и его график по 520 WAP;
- окно исследования: open_research(), ResearchModel, ResearchController,
  ResearchView, «Запустить» → parse_int_list → ExperimentConfig → start(),
  рабочий поток и очередь строк отчёта (опрос каждые 100 мс);
- рабочий поток: загрузка валидации, ExperimentRunner.run(): проверка
  столбцов, матрицы, метки здание*10 + этаж, 13 классов, RssiNormalizer.unit,
  ApSelectionStudy;
- критерий Фишера: между- и внутриклассовый разброс, F для всех 520 WAP,
  select_columns().

Все числа берутся из samples.Examples (self.ex) или считаются здесь теми же
функциями ujiapp по ex.train (результат кэшируется в ex._r1_cache).
"""

import math
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.path import Path
from matplotlib.patches import PathPatch

from ujiapp import config
from ujiapp.prototype import NORM_LABELS, ClassPrototypeBuilder
from ujiapp.research_plots import ResearchPlotter

from .engine import (Actor, Arrow, Box, Cursor, Dot, Dots, Group, INK, MUTED, PALETTE, Rect, Scene,
                     Table, Text, Token, Window, measure, rgba, with_alpha)

## @brief Название части.
CHAPTER = "Часть 3. Эталон и подготовка исследования"
## @brief Цвет столбиков (как в ClassPrototypePlotter.draw).
BAR_BLUE = "#4c72b0"
## @brief Цвет стрелок потока данных.
FLOW = "#e07b00"
## @brief Цвет стрелок событий модели.
EVENT = PALETTE["event"][1]
## @brief Заливка подсвеченной ячейки или строки.
MARK_FC = "#ffe8a3"


# ----------------------------------------------------------------------------
# Свои акторы и мелкие помощники
# ----------------------------------------------------------------------------

class _PathActor(Actor):
    """!
    @brief Актор из одного составного пути matplotlib (PathPatch).
    @details Подклассы возвращают геометрию в geometry(t) в локальных
    координатах (относительно x, y). Один PathPatch рисуется быстро даже для
    сотен столбиков.
    """
    DEFAULTS = {"fc": rgba(BAR_BLUE), "ec": rgba("none"), "lw": 1.0}

    def __init__(self, x: float, y: float, fc=BAR_BLUE, ec="none", lw: float = 1.0,
                 z: float = 2.5, **props):
        """!
        @brief Создаёт актора.
        @param x Точка привязки.
        @param y Точка привязки.
        @param fc Заливка.
        @param ec Обводка.
        @param lw Толщина обводки, пт.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, fc=fc, ec=ec, lw=lw, **props)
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
        self._p = PathPatch(Path(np.zeros((2, 2))), zorder=self.z, capstyle="butt")
        ax.add_patch(self._p)
        self.artists = [self._p]

    def render(self, t: float, ctx) -> None:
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
        self._p.set_facecolor(with_alpha(self.val("fc", t), a))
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


class _ManyBars(_PathActor):
    """!
    @brief Много столбиков одним путём (например, все 520 WAP).
    @details (x, y) — левый нижний угол области w x h, vmax — значение на
    полной высоте. frames — наборы (места, высоты): место — номер слота
    0..n-1 слева направо. Свойство k (дробное) плавно переводит столбики от
    набора к набору (столбики «переезжают» на новые места и меняют высоту),
    grow (0..1) — рост от нуля волной слева направо. mask оставляет только
    часть столбиков (для подсветки поверх основного набора).
    """
    DEFAULTS = {"grow": 1.0, "k": 0.0}

    def __init__(self, x: float, y: float, w: float, h: float, values: Sequence[float],
                 vmax: Optional[float] = None, slots: Optional[Sequence[float]] = None,
                 n_slots: Optional[int] = None, color=BAR_BLUE, gap: float = 0.0,
                 mask: Optional[Sequence[bool]] = None, z: float = 2.5, **props):
        """!
        @brief Создаёт столбики.
        @param x Левый край.
        @param y Нижний край (ось).
        @param w Ширина области.
        @param h Высота, соответствующая vmax.
        @param values Высоты первого набора.
        @param vmax Максимум шкалы (по умолчанию — максимум значений).
        @param slots Места столбиков первого набора (по умолчанию 0..n-1).
        @param n_slots Число мест по ширине (по умолчанию — число значений).
        @param color Цвет.
        @param gap Доля промежутка между столбиками.
        @param mask Какие столбики рисовать (None — все).
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(x, y, fc=color, z=z, **props)
        v = np.asarray(values, dtype=float)
        self.n = v.size
        self.n_slots = int(n_slots or self.n)
        self.w, self.h, self.gap = w, h, gap
        self.vmax = float(vmax) if vmax else (float(v.max()) if v.max() > 0 else 1.0)
        pos = np.arange(self.n, dtype=float) if slots is None else np.asarray(slots, float)
        ## @brief Наборы (места, высоты).
        self.frames: List[Tuple[np.ndarray, np.ndarray]] = [(pos, v)]
        self.mask = None if mask is None else np.asarray(mask, dtype=bool)

    def add_frame(self, values: Sequence[float], slots: Optional[Sequence[float]] = None) -> int:
        """!
        @brief Добавляет набор.
        @param values Высоты.
        @param slots Места (None — как в первом наборе).
        @return Номер набора (значение k).
        """
        pos = self.frames[0][0] if slots is None else np.asarray(slots, dtype=float)
        self.frames.append((pos, np.asarray(values, dtype=float)))
        return len(self.frames) - 1

    def grow_in(self, t: float, dur: float = 1.6) -> "_ManyBars":
        """!
        @brief Столбики вырастают волной слева направо.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        if "grow" not in self.tweens:
            self.p0["grow"] = 0.0
        return self.to(t, dur, "linear", grow=1.0)

    def slot_x(self, slot: float) -> float:
        """!
        @brief Центр места в координатах родителя.
        @param slot Номер места.
        @return x.
        """
        return float(self.p0["x"]) + (slot + 0.5) / self.n_slots * self.w

    def top_y(self, value: float) -> float:
        """!
        @brief Высота верха столбика со значением value в координатах родителя.
        @param value Значение.
        @return y.
        """
        return float(self.p0["y"]) + max(0.0, value) / self.vmax * self.h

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
        pa, ha = self.frames[f0]
        pb, hb = self.frames[f1]
        pos = pa + (pb - pa) * u
        hv = ha + (hb - ha) * u
        g = float(self.val("grow", t))
        if g < 1.0:
            loc = np.clip((g - 0.55 * pos / max(self.n_slots, 1)) / 0.45, 0.0, 1.0)
            hv = hv * (1.0 - (1.0 - loc) ** 3)
        keep = hv > 1e-6
        if self.mask is not None:
            keep &= self.mask
        if not keep.any():
            return None
        bw = self.w / self.n_slots
        xc = (pos[keep] + 0.5) * bw
        half = bw * (1.0 - self.gap) / 2
        top = np.minimum(hv[keep], self.vmax * 1.6) / self.vmax * self.h
        return _rects(xc - half, np.zeros(keep.sum()), xc + half, top)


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
        """!
        @brief Точка на ломаной на расстоянии s от начала.
        @param s Расстояние вдоль пути.
        @return (x, y).
        """
        return (float(np.interp(s, cum, p[:, 0])), float(np.interp(s, cum, p[:, 1])))

    inner = [tuple(q) for q, c in zip(p, cum) if a < c < L - b]
    return [at(a)] + inner + [at(L - b)]


def _send(scene: Scene, pts: Sequence[Tuple[float, float]], t: float, text: Optional[str] = None,
          color=FLOW, dur: float = 1.0, size: float = 10.0, kind: str = "token",
          keep: float = 1.2, trim: Tuple[float, float] = (0.3, 0.3), label: Optional[str] = None,
          label_off: float = 0.22, label_at: float = 0.5, dashed: bool = False,
          head: float = 0.18, lw: float = 2.2) -> Tuple[Arrow, Optional[Token]]:
    """!
    @brief Стрелка-«труба» и посылка с данными, которая едет по ней.
    @details Стрелка прорисовывается с момента t, посылка выезжает чуть позже
    и исчезает в конце пути; стрелка гаснет через keep секунд после прибытия.
    @param scene Сцена.
    @param pts Точки пути.
    @param t Начало.
    @param text Текст посылки (None — без посылки).
    @param color Цвет стрелки.
    @param dur Время пути посылки.
    @param size Кегль посылки.
    @param kind Роль посылки (token, event…).
    @param keep Сколько секунд держать стрелку после прибытия (<0 — не гасить).
    @param trim Сколько единиц пути не проезжать в начале и в конце.
    @param label Подпись у стрелки.
    @param label_off Смещение подписи.
    @param label_at Положение подписи вдоль пути.
    @param dashed Пунктир.
    @param head Длина наконечника.
    @param lw Толщина.
    @return (стрелка, посылка или None).
    """
    arr = scene.add(Arrow(pts, color=color, lw=lw, head=head, label=label, label_off=label_off,
                          label_size=10.0, label_at=label_at, dashed=dashed, z=6.5))
    arr.draw(t, 0.5)
    tok = None
    if text:
        path = _trim(arr.points(), *trim)
        tok = scene.add(Token(path[0][0], path[0][1], text, size=size, kind=kind, z=7.5))
        tok.show(t + 0.15, 0.25)
        tok.along(t + 0.2, dur, path)
        tok.hide(t + 0.2 + dur, 0.3)
    if keep >= 0:
        arr.hide(t + 0.2 + dur + keep, 0.45)
    return arr, tok


def _checkbox(win: Window, rx: float, ry: float, text: str, size: float = 9.0) -> SimpleNamespace:
    """!
    @brief Флажок ttk на макете окна: квадратик, галочка и надпись.
    @param win Окно.
    @param rx Левый край квадратика (относительно центра окна).
    @param ry Центр по высоте.
    @param text Надпись.
    @param size Кегль.
    @return Пространство имён (box, tick, label, right — правый край надписи).
    """
    z = win.z + 0.3
    box = win.add(Rect(rx + 0.1, ry, 0.2, 0.2, fc="#ffffff", ec="#6b7480", lw=1.0, r=0.03, z=z))
    tick = win.add(Text(rx + 0.1, ry + 0.005, "✓", size=10, weight="bold", color="#2f6db3",
                        z=z + 0.1))
    lab = win.add(Text(rx + 0.28, ry, text, size=size, ha="left", z=z))
    return SimpleNamespace(box=box, tick=tick, label=lab, right=rx + 0.28 + measure(text, size)[0])


def _field(win: Window, text: str, rx: float, ry: float, w: float, size: float = 9.0) -> Box:
    """!
    @brief Поле ввода (ttk.Entry) на макете окна.
    @param win Окно.
    @param text Текст в поле.
    @param rx Левый край.
    @param ry Центр по высоте.
    @param w Ширина.
    @param size Кегль.
    @return Плашка поля; текст — box.label.
    """
    return win.add(Box(rx + w / 2, ry, w, 0.34, text, kind="plain", size=size, weight="normal",
                       fc="#ffffff", ec="#a9afb7", lw=1.0, r=0.04, z=win.z + 0.3))


def _main_window(scene: Scene, x: float, y: float, w: float, h: float, ex) -> SimpleNamespace:
    """!
    @brief Макет панели главного окна MainView (две строки виджетов).
    @param scene Сцена.
    @param x Центр.
    @param y Центр.
    @param w Ширина.
    @param h Высота.
    @param ex Examples.
    @return Пространство имён (win, buttons — {надпись: (кнопка, x, y)}).
    """
    win = scene.add(Window(x, y, w, h, "UJIndoorLoc — просмотр точек по помещениям", size=9))
    r1, r2 = win.top() - 0.25, win.top() - 0.7
    cx = -w / 2 + 0.2
    for lab, val, cw in (("Здание:", str(ex.b0), 0.55), ("Этаж:", str(ex.f0), 0.55),
                         ("Помещение:", config.ALL, 0.95), ("Точек:", str(ex.points_limit), 0.7)):
        lw_ = measure(lab, 9)[0]
        win.label(lab, cx, r1, size=9)
        win.combo(val, cx + lw_ + 0.06 + cw / 2, r1, w=cw, size=9)
        cx += lw_ + 0.06 + cw + 0.18
    buttons = {}
    cx = -w / 2 + 0.2
    for lab in ("Обновить", "Heatmap класса", "Эталон класса", "Исследование…"):
        bw = measure(lab, 9)[0] + 0.3
        b = win.button(lab, cx + bw / 2, r2, w=bw, size=9)
        buttons[lab] = (b, x + cx + bw / 2, y + r2)
        cx += bw + 0.1
    return SimpleNamespace(win=win, buttons=buttons)


def _nice_ticks(vmax: float) -> List[float]:
    """!
    @brief Круглые деления оси от 0 до vmax.
    @param vmax Максимум.
    @return Список значений.
    """
    raw = vmax / 3.0
    p = 10 ** math.floor(math.log10(raw))
    step = min((s * p for s in (1, 2, 2.5, 5, 10) if s * p >= raw), default=p * 10)
    return [k * step for k in range(int(vmax / step) + 1)]


class _ProtoWin:
    """!
    @brief Макет окна PrototypeView («UJIndoorLoc — эталон класса»).
    @details Те же виджеты, что в views/prototype_view.py: ◀ ▶,
    «Нормировка:» со списком, «PNG всех классов…», полотно графика и строка
    состояния. График — столбики эталона по всем 520 WAP, как в
    ClassPrototypePlotter.draw().
    """

    def __init__(self, scene: Scene, x: float, y: float, w: float, h: float, proto_vec: np.ndarray,
                 title: str, wap_names: Sequence[str], z: float = 1.0):
        """!
        @brief Строит окно.
        @param scene Сцена.
        @param x Центр.
        @param y Центр.
        @param w Ширина.
        @param h Высота.
        @param proto_vec Эталон (520 значений).
        @param title Заголовок графика (как в ClassPrototypePlotter.draw).
        @param wap_names Имена WAP.
        @param z Порядок наложения.
        """
        self.x, self.y, self.w, self.h = x, y, w, h
        win = scene.add(Window(x, y, w, h, "UJIndoorLoc — эталон класса", size=9, z=z))
        self.win = win
        ry = win.top() - 0.26
        cx = -w / 2 + 0.12
        self.prev = win.button("◀", cx + 0.17, ry, w=0.34, size=9)
        self.next = win.button("▶", cx + 0.55, ry, w=0.34, size=9)
        cx += 0.9
        self.norm_lab = win.label("Нормировка:", cx, ry, size=9)
        cx += measure("Нормировка:", 9)[0] + 0.06
        text = NORM_LABELS["energy"]
        cw = measure(text + "  ▾", 9)[0] + 0.18
        self.combo = win.combo(text, cx + cw / 2, ry, w=cw, size=9)
        self.combo_xy = (x + cx + cw / 2, y + ry)
        pw = measure("PNG всех классов…", 9)[0] + 0.3
        self.png = win.button("PNG всех классов…", w / 2 - 0.12 - pw / 2, ry, w=pw, size=9)
        sy = -h / 2 + 0.2
        win.add(Rect(0, sy, w - 0.04, 0.32, fc="#f4f5f7", ec="none", r=0.02, z=z + 0.05))
        self.status = win.label("", -w / 2 + 0.2, sy, size=9, color="#3b4250")
        # --- график
        v = np.asarray(proto_vec, dtype=float)
        self.vec = v
        self.ax_x0, self.ax_x1 = -w / 2 + 0.75, w / 2 - 0.2
        self.ax_y0 = sy + 0.68
        top_room = win.top() - 0.55 - 0.5
        self.ax_h = top_room - self.ax_y0
        vmax = float(v.max()) * 1.08 if v.max() > 0 else 1.0
        self.vmax = vmax
        aw = self.ax_x1 - self.ax_x0
        self.bars = win.add(_ManyBars(self.ax_x0, self.ax_y0, aw, self.ax_h, v, vmax=vmax,
                                      color=BAR_BLUE, z=z + 0.4))
        self.axis = [win.add(Arrow([(self.ax_x0, self.ax_y0), (self.ax_x1, self.ax_y0)],
                                   color="#7a828c", lw=1.0, head=0, z=z + 0.45)),
                     win.add(Arrow([(self.ax_x0, self.ax_y0), (self.ax_x0, self.ax_y0 + self.ax_h)],
                                   color="#7a828c", lw=1.0, head=0, z=z + 0.45))]
        self.ticks = []
        for val in _nice_ticks(vmax):
            yy = self.ax_y0 + val / vmax * self.ax_h
            self.ticks.append(win.label(f"{val:g}", self.ax_x0 - 0.07, yy, size=9, ha="right",
                                        color=MUTED))
            if val > 0:
                self.ticks.append(win.add(Arrow([(self.ax_x0, yy), (self.ax_x1, yy)],
                                                color="#e3e6ea", lw=0.8, head=0, z=z + 0.35)))
        n = v.size
        for j in (0, 119, 239, 359, 479):
            if j < n:
                xx = self.ax_x0 + (j + 0.5) / n * aw if j else self.ax_x0
                self.ticks.append(win.label(wap_names[j], xx, self.ax_y0 - 0.16, size=9,
                                            ha="center" if j else "left", color=MUTED))
        self.ticks.append(win.label(f"WAP (все {n})", (self.ax_x0 + self.ax_x1) / 2,
                                    self.ax_y0 - 0.4, size=9, ha="center", color=MUTED))
        head, _, tail = title.partition(": усреднено")
        two = f"{head}:\nусреднено{tail}" if tail else title
        self.title = win.add(Text((self.ax_x0 + self.ax_x1) / 2, top_room + 0.27, two, size=9,
                                  z=z + 0.4))
        for a in [self.bars, self.title] + self.axis + self.ticks:
            a.p0["alpha"] = 0.0

    def bar_xy(self, j: int) -> Tuple[float, float]:
        """!
        @brief Верх столбика WAP j в координатах кадра.
        @param j Номер WAP (0..519).
        @return (x, y).
        """
        aw = self.ax_x1 - self.ax_x0
        xx = self.x + self.ax_x0 + (j + 0.5) / self.vec.size * aw
        yy = self.y + self.ax_y0 + max(0.0, float(self.vec[j])) / self.vmax * self.ax_h
        return xx, yy

    def show_frame(self, t: float, stagger: float = 0.12) -> None:
        """!
        @brief Окно и виджеты появляются (график пока пуст).
        @param t Начало.
        @param stagger Пауза между виджетами.
        """
        self.win.show(t, 0.5)
        for k, a in enumerate((self.prev, self.next, self.norm_lab, self.combo, self.png)):
            a.show(t + 0.3 + k * stagger, 0.35)

    def draw_chart(self, t: float, dur: float = 1.8) -> None:
        """!
        @brief Рисует график: оси, подписи, столбики волной, заголовок.
        @param t Начало.
        @param dur Длительность роста столбиков.
        """
        for a in self.axis + self.ticks:
            a.show(t, 0.4)
        self.bars.p0["alpha"] = 1.0
        self.bars.grow_in(t + 0.2, dur)
        self.title.show(t + 0.4, 0.5)


def _r1(ex) -> SimpleNamespace:
    """!
    @brief Примеры, которые считаются здесь (быстро, с кэшем на ex._r1_cache).
    @details Четыре настоящих вектора класса (b0, f0) в нормировке "energy"
    теми же функциями, что у ClassPrototypeBuilder.vectors(): значения по
    WAP ex.proto_top и их среднее.
    @param ex Examples.
    @return Пространство имён.
    """
    c = getattr(ex, "_r1_cache", None)
    if c is not None:
        return c
    c = SimpleNamespace()
    top = list(ex.proto_top[:4])
    c.top = top
    idx = np.asarray(ex.floor_idx, dtype=int)
    builder = ClassPrototypeBuilder(ex.train)
    raw = ex.train.wap_matrix()[idx][:, top]
    seen = np.where((raw != config.NOT_DETECTED).sum(axis=1) >= 3)[0]
    pick = list(seen[:4]) if len(seen) >= 4 else list(range(min(4, idx.size)))
    c.rows = [int(idx[i]) for i in pick]
    vec = builder.vectors(np.array(c.rows), "energy")
    c.vals = vec[:, top]
    c.mean4 = vec.sum(axis=0)[top] / vec.shape[0]
    c.proto_vals = ex.proto.vector[top]
    zero = np.where(ex.proto.vector <= 0)[0]
    c.zero_j = int(zero[len(zero) // 2]) if zero.size else int(top[-1])
    ex._r1_cache = c
    return c


class _CellStrip(_PathActor):
    """!
    @brief Одна строка ячеек таблицы одним путём (заливка и сетка).
    @details (x, y) — левый верхний угол строки.
    """

    def __init__(self, x: float, y: float, edges: Sequence[float], row_h: float, fc,
                 z: float = 1.95):
        """!
        @brief Создаёт строку.
        @param x Левый край таблицы.
        @param y Верхний край строки.
        @param edges Границы столбцов от 0 (длина — число столбцов + 1).
        @param row_h Высота строки.
        @param fc Заливка.
        @param z Порядок наложения.
        """
        super().__init__(x, y, fc=fc, ec="#c3c9d1", lw=0.8, z=z)
        e = np.asarray(edges, dtype=float)
        self._geo = _rects(e[:-1], np.full(e.size - 1, -row_h), e[1:], np.zeros(e.size - 1))

    def geometry(self, t: float):
        """!
        @brief Прямоугольники ячеек.
        @param t Время.
        @return (вершины, коды).
        """
        return self._geo


class _ChipRow(_PathActor):
    """!
    @brief Ряд одинаковых плашек одним путём; плашки появляются по очереди.
    @details (x, y) — левый край и центр по высоте. Свойство n — сколько
    плашек уже видно (дробная часть — ещё растущая плашка).
    """
    DEFAULTS = {"n": 0.0}

    def __init__(self, x: float, y: float, slot: float, count: int, h: float, z: float = 2.0):
        """!
        @brief Создаёт ряд.
        @param x Левый край.
        @param y Центр по высоте.
        @param slot Шаг плашек.
        @param count Число плашек.
        @param h Высота плашки.
        @param z Порядок наложения.
        """
        super().__init__(x, y, fc=PALETTE["data"][0], ec=PALETTE["data"][1], lw=1.2, z=z)
        self.slot, self.count, self.h = slot, count, h

    def reveal(self, t: float, dur: float) -> "_ChipRow":
        """!
        @brief Плашки появляются по очереди слева направо.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        return self.to(t, dur, "linear", n=float(self.count))

    def geometry(self, t: float):
        """!
        @brief Прямоугольники видимых плашек.
        @param t Время.
        @return (вершины, коды) или None.
        """
        n = float(self.val("n", t))
        k = np.arange(self.count)
        grow = np.clip(n - k, 0.0, 1.0)
        keep = grow > 0.01
        if not keep.any():
            return None
        cx = (k[keep] + 0.5) * self.slot
        half_w = (self.slot - 0.08) / 2 * grow[keep]
        half_h = self.h / 2 * grow[keep]
        return _rects(cx - half_w, -half_h, cx + half_w, half_h)


class _FastTable:
    """!
    @brief Лёгкая таблица: строка ячеек — один путь, в ячейках — надписи.
    @details Раскладка как у engine.Table (шапка жирным, ячейки моноширинным,
    по центру). Строки и шапка появляются через show_row(), подсветка
    ячейки — mark() (отдельный прямоугольник поверх строки). Акторов
    намного меньше, чем у Table, поэтому кадр рисуется быстрее.
    """

    def __init__(self, scene: Scene, x: float, y: float, cols: Sequence[float],
                 rows: Sequence[Sequence[str]], header: Sequence[str], row_h: float = 0.42,
                 size: float = 10.0, head_fc="#eef1f5"):
        """!
        @brief Создаёт таблицу (все ячейки сначала невидимы).
        @param scene Сцена.
        @param x Левый край.
        @param y Верхний край.
        @param cols Ширины столбцов.
        @param rows Строки.
        @param header Шапка.
        @param row_h Высота строки.
        @param size Кегль.
        @param head_fc Заливка шапки.
        """
        self.scene, self.x, self.y, self.row_h = scene, x, y, row_h
        self.cols = list(cols)
        self.edges = np.r_[0.0, np.cumsum(self.cols)]
        self.n_rows, self.n_cols = len(rows), len(self.cols)
        self._texts = {}
        for r, row in [(-1, header)] + list(enumerate(rows)):
            for c, s_ in enumerate(row):
                tx = scene.add(Text(x + self.edges[c] + self.cols[c] / 2,
                                    y - (r + 1) * row_h - row_h / 2, s_, size=size,
                                    mono=r >= 0, weight="bold" if r < 0 else "normal", z=2.5))
                tx.p0["alpha"] = 0.0
                self._texts[(r, c)] = tx
        ## @brief Строки-пути по номеру строки (-1 — шапка).
        self.strips = {}
        for r in range(-1, self.n_rows):
            st = scene.add(_CellStrip(x, y - (r + 1) * row_h, self.edges, row_h,
                                      head_fc if r == -1 else "#ffffff"))
            st.p0["alpha"] = 0.0
            self.strips[r] = st
        self._marks: List[Tuple[int, Rect]] = []
        self._dy: Dict[int, float] = {}

    def lift_row(self, t: Optional[float], r: int, dy: float, dur: float = 0.6) -> None:
        """!
        @brief Сдвигает строку вверх вместе с подсветкой (после удаления строк выше).
        @param t Начало; None — сразу (для ещё не показанной строки).
        @param r Строка.
        @param dy Сдвиг вверх.
        @param dur Длительность.
        """
        self._dy[r] = self._dy.get(r, 0.0) + dy
        y_cell = self.y - (r + 1) * self.row_h + self._dy[r]
        acts = [(self.strips[r], y_cell)]
        acts += [(self._texts[(r, c)], y_cell - self.row_h / 2) for c in range(self.n_cols)]
        acts += [(m, y_cell) for rr, m in self._marks if rr == r]
        for a, y_new in acts:
            if t is None:
                a.p0["y"] = y_new
            else:
                a.move(t, dur, y=y_new)

    def text(self, r: int, c: int) -> Text:
        """!
        @brief Надпись ячейки.
        @param r Строка (-1 — шапка).
        @param c Столбец.
        @return Text.
        """
        return self._texts[(r, c)]

    def show_row(self, r: int, t: float, step: float = 0.1) -> None:
        """!
        @brief Строка проявляется: сетка, затем надписи слева направо.
        @param r Строка (-1 — шапка).
        @param t Начало.
        @param step Пауза между ячейками.
        """
        self.strips[r].show(t, 0.3)
        for c in range(self.n_cols):
            self._texts[(r, c)].show(t + step * c, 0.3)

    def hide_rows(self, rows: Sequence[int], t: float) -> None:
        """!
        @brief Прячет строки вместе с подсветкой.
        @param rows Номера строк.
        @param t Начало.
        """
        rows = set(rows)
        for r in rows:
            self.strips[r].hide(t, 0.4)
            for c in range(self.n_cols):
                self._texts[(r, c)].hide(t, 0.4)
        for r, m in self._marks:
            if r in rows:
                m.hide(t, 0.4)

    def mark(self, t: float, r: int, c: int, fc, dur: float = 0.3) -> Rect:
        """!
        @brief Подсвечивает ячейку цветом.
        @param t Начало.
        @param r Строка.
        @param c Столбец.
        @param fc Цвет.
        @param dur Длительность.
        @return Прямоугольник подсветки.
        """
        m = self.scene.add(Rect(self.x + self.edges[c],
                                self.y - (r + 1) * self.row_h + self._dy.get(r, 0.0),
                                self.cols[c], self.row_h, fc=fc, ec="#c3c9d1", lw=0.8, r=0.0,
                                anchor="tl", z=2.1))
        m.p0["alpha"] = 0.0
        m.to(t, dur, alpha=1.0)
        self._marks.append((r, m))
        return m

    def set_text(self, t: float, r: int, c: int, s: str) -> None:
        """!
        @brief Меняет текст ячейки с мерцанием.
        @param t Начало.
        @param r Строка.
        @param c Столбец.
        @param s Новый текст.
        """
        self._texts[(r, c)].change(t, s, 0.3)


# ----------------------------------------------------------------------------
# C1. Кнопка «Эталон класса»
# ----------------------------------------------------------------------------

class PrototypeButton(Scene):
    """!
    @brief Кнопка «Эталон класса»: кто создаётся и как считается первый эталон.

    @details MainController.open_prototype(): sync_selection(), затем
    PrototypeController.open(main) создаёт PrototypeView и контроллер. В
    __init__ контроллер заводит ClassPrototypeBuilder (внутри —
    RssiNormalizer) и ClassPrototypePlotter, подписывается на «redrawn» и
    вызывает refresh(): class_subset() → build(idx, "energy") → vectors() →
    wap_matrix()[idx] → RssiNormalizer.full() → class_mean() →
    ClassPrototype → draw().
    """
    chapter = CHAPTER
    title = "Кнопка «Эталон класса»"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        add = self.add
        n_cls = int(ex.proto.count)
        b0, f0 = ex.b0, ex.f0

        mw = _main_window(self, 3.95, 7.05, 7.3, 1.4, ex)
        btn, bx, by = mw.buttons["Эталон класса"]
        mc = add(Box(9.75, 7.05, 3.3, 0.75, "MainController", sub="open_prototype()",
                     kind="controller", size=11.5))
        vm = add(Box(14.0, 7.05, 3.1, 0.75, "ViewerModel", sub=f"здание {b0}, этаж {f0}",
                     kind="model", size=11.5))
        pc = add(Box(4.55, 5.6, 8.5, 0.8, "PrototypeController", sub="open(main)",
                     kind="controller", size=12, sub_size=9.5))
        pw = _ProtoWin(self, 4.55, 3.05, 8.5, 3.6, ex.proto.vector, ex.proto_title,
                       ex.train.wap_cols)
        builder = add(Box(13.9, 5.6, 3.2, 0.8, "ClassPrototypeBuilder", sub="prototype.py",
                          kind="lib", size=11))
        ds = add(Box(13.9, 4.2, 3.2, 0.8, "UjiDataset", sub=f"{ex.n_train} x {ex.n_wap}",
                     kind="data", size=11))
        norm = add(Box(13.9, 2.8, 3.2, 0.8, "RssiNormalizer", sub="data.py · builder.norm",
                       kind="lib", size=11))
        mathb = add(Box(13.9, 1.55, 3.2, 0.7, "PrototypeClassifier", sub="math_core.py",
                        kind="math", size=11))
        plot = add(Box(9.95, 7.05, 3.0, 0.75, "ClassPrototypePlotter", sub="prototype.py",
                       kind="lib", size=11))

        for a in (mw.win, mc, vm):
            a.show(0.2, 0.5)

        # --- клик
        t = 0.4
        self.say(t, 4.4, "Пользователь нажимает «Эталон класса». Эталон — это «средний портрет» "
                         "класса: каким в среднем слышит Wi‑Fi этот этаж.")
        cur = add(Cursor(6.0, 4.4))
        cur.show(0.6, 0.3)
        cur.go(0.9, 1.1, bx - 0.1, by - 0.05)
        cur.click(2.1)
        btn.press(2.1)
        cur.hide(3.0, 0.4)
        t = 2.4
        self.code(t, 8.4, "main_controller.py · MainController.open_prototype()")
        _send(self, [(bx, by - 0.2), (bx, 6.2), (7.85, 6.2), (7.85, 6.86), (8.1, 6.86)], t,
              "клик", dur=0.9, keep=0.5, trim=(0.2, 0.15))
        mc.lit(t + 0.9, t + 2.4)

        t = 4.6
        self.say(t, 8.4, "MainController.open_prototype() сначала вызывает sync_selection(): "
                         "выбор здания и этажа из списков переписывается в модель.")
        mc.sub.change(t + 0.2, "sync_selection()")
        _send(self, [(10.4, 6.67), (10.4, 6.3), (13.2, 6.3), (13.2, 6.67)], t + 0.7,
              f"select({b0}, {f0}, None)", dur=1.0, keep=0.5, trim=(0.35, 0.35))
        vm.lit(t + 1.6, t + 3.0)
        vm.sub.change(t + 1.7, f"здание {b0}, этаж {f0} ✓")

        # --- PrototypeController.open(main) → PrototypeView
        t = 8.6
        self.code(t, 14.6, "prototype_controller.py · PrototypeController.open()")
        self.say(t, 14.6, "Окна эталона ещё нет, поэтому вызывается PrototypeController.open(main): "
                          "он строит окно PrototypeView, а потом сам контроллер.")
        mc.sub.change(t, "PrototypeController.open(self)")
        pc.show(t + 0.4, 0.5)
        _send(self, [(9.3, 6.67), (9.3, 5.75), (8.8, 5.75)], t + 0.4, "open(main)", dur=0.8,
              keep=0.4, trim=(0.3, 0.0))
        pc.lit(t + 1.3, t + 5.4)
        pc.sub.change(t + 1.6, "view = PrototypeView(main.view.window)")
        pw.show_frame(t + 2.2)
        pc.sub.change(t + 4.4, "cls(main, view)  →  __init__()")
        t = 12.2
        for k, a in enumerate((pw.prev, pw.next, pw.combo, pw.png)):
            a.pulse(t + 0.45 * k, 0.6)

        t = 14.8
        self.say(t, 19.6, "В окне: ◀ ▶ — соседний класс, «Нормировка» (по умолчанию — как в "
                          "исследовании) и «PNG всех классов…». Внизу — строка состояния.")
        mw.win.hide(t + 0.2, 0.6)
        mc.hide(t + 0.2, 0.6)
        pw.combo.pulse(t + 1.2, 0.8)
        pw.png.pulse(t + 2.4, 0.8)

        # --- __init__: помощники и подписка
        t = 19.8
        self.code(t, 31.2, "prototype_controller.py · PrototypeController.__init__()")
        self.say(t, 24.6, "Контроллер заводит помощников. ClassPrototypeBuilder считает эталоны "
                          "и хранит готовые в кэше; у него внутри свой RssiNormalizer.")
        pc.lit(t, t + 11.0)
        pc.sub.change(t + 0.2, "self.builder = ClassPrototypeBuilder(main.model.ds)")
        _send(self, [(8.8, 5.6), (12.3, 5.6)], t + 0.6, "ds", dur=0.9, keep=0.4)
        builder.show(t + 1.5, 0.5)
        ds.show(t + 1.5, 0.5)
        builder.sub.change(t + 2.2, "self.norm = RssiNormalizer()")
        link = add(Arrow([(12.3, 5.4), (12.0, 5.4), (12.0, 2.95), (12.3, 2.95)],
                         color=PALETTE["lib"][1], lw=1.4, head=0.14, dashed=True, z=1.6))
        norm.show(t + 2.6, 0.5)
        link.draw(t + 2.6, 0.6)
        link.hide(t + 4.8, 0.4)

        t = 24.8
        self.say(t, 28.0, "ClassPrototypePlotter рисует эталон. Ему передают имена всех "
                          f"{ex.n_wap} столбцов WAP — для подписей под графиком.")
        pc.sub.change(t + 0.1, "self.plotter = ClassPrototypePlotter(main.model.ds.wap_cols)")
        _send(self, [(8.2, 6.0), (8.2, 6.35), (9.6, 6.35), (9.6, 6.67)], t + 0.5,
              f"{ex.n_wap} имён WAP", dur=0.9, keep=0.4, trim=(0.0, 0.3))
        plot.show(t + 1.3, 0.5)

        t = 28.2
        self.say(t, 31.2, "Потом подписка: когда главное окно перерисуется, модель разошлёт "
                          "«redrawn» — и эталон обновится сам.")
        pc.sub.change(t + 0.1, 'self.listen("redrawn", self._on_redrawn)')
        _send(self, [(12.9, 6.67), (12.9, 6.3), (7.4, 6.3), (7.4, 6.0)], t + 0.6, "redrawn",
              color=EVENT, kind="event", dur=1.1, keep=0.6, dashed=True, trim=(0.35, 0.0))

        # --- refresh(): класс и нормировка
        t = 31.4
        self.code(t, 38.6, "prototype_controller.py · PrototypeController.refresh()")
        self.say(t, 35.2, "И сразу refresh(). Сначала вопрос модели: какие строки таблицы в "
                          "текущем классе и как он называется?")
        pc.lit(t, t + 7.2)
        pc.sub.change(t + 0.1, "idx, title = self.model.class_subset()")
        _send(self, [(2.0, 6.0), (2.0, 6.3), (12.75, 6.3), (12.75, 6.67)], t + 0.6,
              "class_subset()", dur=1.1, keep=0.2, trim=(0.0, 0.35))
        vm.lit(t + 1.6, t + 3.6)
        _send(self, [(13.6, 6.67), (13.6, 6.3), (3.0, 6.3), (3.0, 6.0)], t + 2.1,
              f"idx: {n_cls} строк\n«{ex.hm_title}»", dur=1.4, keep=0.2, trim=(0.4, 0.3))

        t = 35.4
        self.say(t, 38.6, "Из окна берётся выбранная нормировка: view.norm_mode() отвечает "
                          "ключом «energy».")
        pw.combo.lit(t + 0.2, t + 1.8)
        cx, cy = pw.combo_xy
        _send(self, [(cx + 1.6, cy + 0.18), (cx + 1.6, 5.2)], t + 0.6, '"energy"', dur=0.7,
              keep=0.3, trim=(0.25, 0.3), head=0.12)

        # --- build(): кэш, vectors(), full(), class_mean()
        t = 38.8
        self.code(t, 50.6, "prototype.py · ClassPrototypeBuilder.build() · vectors()")
        self.say(t, 42.6, "build(idx, \"energy\") сначала смотрит в кэш: ключ — набор строк и "
                          "нормировка. Там пусто, значит, считаем.")
        pc.sub.change(t + 0.1, 'self.builder.build(idx, "energy")')
        _send(self, [(8.8, 5.6), (12.3, 5.6)], t + 0.5, f'build(idx, "energy")', dur=1.0,
              keep=0.3)
        builder.lit(t + 1.5, t + 11.6)
        builder.sub.change(t + 1.7, "кэш: такого ключа нет")

        t = 42.8
        self.say(t, 46.6, f"vectors(): из таблицы вырезаются строки класса — {n_cls} строк по "
                          f"{ex.n_wap} чисел RSSI, ещё в дБм, с «100» там, где WAP не слышен.")
        builder.sub.change(t + 0.1, "vectors(idx, \"energy\")")
        raw4 = ", ".join(str(int(v)) for v in ex.p_raw[ex.p_win][:3])
        _send(self, [(12.3, 5.4), (11.2, 5.4), (11.2, 4.2), (12.3, 4.2)], t + 0.5,
              "ds.wap_matrix()[idx]", dur=1.0, keep=0.2, trim=(1.0, 1.0))
        ds.lit(t + 1.4, t + 3.6)
        ds.sub.change(t + 1.5, f"→ {n_cls} x {ex.n_wap}")
        _send(self, [(12.3, 4.0), (11.2, 4.0), (11.2, 2.8), (12.3, 2.8)], t + 2.0,
              f"raw [{raw4}, …]", dur=1.1, keep=0.2, trim=(1.0, 1.0))

        t = 46.8
        en3 = ", ".join(f"{v:.3g}" for v in ex.p_energy[ex.p_win][:3])
        self.say(t, 50.6, "RssiNormalizer.full(raw) переводит числа в [0, 1] и делает длину "
                          "каждой строки 1. Эти векторы build() отдаёт в class_mean() из math_core.")
        norm.lit(t + 0.1, t + 2.0)
        norm.sub.change(t + 0.1, "full(raw)")
        _send(self, [(12.3, 2.6), (11.2, 2.6), (11.2, 1.55), (12.3, 1.55)], t + 0.7,
              f"x [{en3}, …]", dur=1.0, keep=0.2, trim=(1.0, 1.0))
        mathb.show(t + 0.4, 0.5)
        mathb.lit(t + 1.7, t + 3.4)
        mathb.sub.change(t + 1.8, "class_mean(x)")
        builder.sub.change(t + 1.6, "class_mean(self.vectors(…))")

        # --- ClassPrototype и рисование
        t = 50.8
        self.code(t, 64.4, "prototype.py · ClassPrototypePlotter.draw()")
        self.say(t, 54.6, f"Готов эталон — {ex.n_wap} средних чисел. Он ложится в кэш как "
                          f"ClassPrototype и возвращается контроллеру.")
        _send(self, [(12.3, 1.4), (10.6, 1.4), (10.6, 5.75), (12.3, 5.75)], t + 0.2,
              f"{ex.n_wap} средних", dur=1.4, keep=0.2, trim=(1.0, 1.0))
        builder.sub.change(t + 1.8, "кэш ← ClassPrototype")
        _send(self, [(12.3, 5.6), (8.8, 5.6)], t + 2.4,
              f'ClassPrototype\n(vec, {n_cls}, "energy")', dur=1.0, keep=0.3,
              trim=(1.1, 0.3))

        t = 54.8
        self.say(t, 59.4, f"plotter.draw() рисует {ex.n_wap} столбиков — по одному на WAP, а "
                          "строка состояния подсказывает: наведите мышь на столбик.")
        pc.sub.change(t + 0.1, "self.plotter.draw(fig, proto, title)")
        _send(self, [(8.2, 6.0), (8.2, 6.35), (9.6, 6.35), (9.6, 6.67)], t + 0.3,
              "draw(fig, proto, title)", dur=0.9, keep=0.3, trim=(0.0, 0.3))
        plot.lit(t + 1.2, t + 3.6)
        _send(self, [(11.45, 6.85), (11.9, 6.85), (11.9, 4.85), (8.8, 4.85)], t + 1.5,
              f"{ex.n_wap} столбиков", dur=1.1, keep=0.3, trim=(0.7, 0.2))
        pw.draw_chart(t + 2.6, 1.6)
        pw.status.change(t + 3.8, "наведите на столбик — WAP и среднее нормированное значение",
                         0.4)
        self.say(59.6, 64.4, "Высокий столбик — этот роутер в классе слышно хорошо. Нулевой — "
                             "его здесь не слышно вовсе. Дальше разберём, откуда эти числа.")
        self.duration = 65.0



# ----------------------------------------------------------------------------
# C2. Нормировка: из дБм в [0, 1] и длина 1
# ----------------------------------------------------------------------------

class Normalization(Scene):
    """!
    @brief Нормировка RSSI на окне точки P: to_unit_range() и normalize_energy().

    @details Таблица из 8 соседних WAP точки P (ex.p_win): сырые дБм →
    100 заменено на −105 → обрезка в [−105, 0] → (x + 105) / 105 (ex.p_unit)
    → деление на длину ||x|| (ex.p_unit_norm) → ex.p_energy. Внизу «линейка
    громкости»: точки P переезжают с оси дБм на ось [0, 1], затем столбики
    слышимых WAP делятся на длину вектора.
    """
    chapter = CHAPTER
    title = "Нормировка: из дБм в [0, 1] и длина 1"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        add = self.add
        nd, floor_ = config.NOT_DETECTED, config.RSSI_FLOOR
        win = list(ex.p_win)
        raw = ex.p_raw.astype(float)
        names = [ex.train.wap_cols[j] for j in win]
        rawv = [int(raw[j]) for j in win]
        rep = [floor_ if v == nd else v for v in rawv]
        clip = [min(max(v, floor_), 0.0) for v in rep]
        unit = [float(ex.p_unit[j]) for j in win]
        energy = [float(ex.p_energy[j]) for j in win]
        L = float(ex.p_unit_norm)
        det = list(ex.p_det)
        n_det, n_nd = len(det), ex.n_wap - len(det)

        def fu(v: float) -> str:
            """!
            @brief Число в ячейке: ноль без знаков после запятой.
            @param v Значение.
            @return Строка.
            """
            return "0" if v == 0 else f"{v:.4f}"

        rows = [[ "сырые RSSI, дБм"] + [str(v) for v in rawv],
                ["100 → −105"] + [f"{v:g}" for v in rep],
                ["обрезка [−105, 0]"] + [f"{v:g}" for v in clip],
                ["(x + 105) / 105"] + [fu(v) for v in unit],
                ["x / ||x||"] + [fu(v) for v in energy]]
        tab = _FastTable(self, 0.45, 6.5, [2.6] + [1.0] * 8, rows, ["точка P"] + names,
                         row_h=0.46, size=10)
        base_y = {(r, c): float(tab.text(r, c).p0["y"]) for r in range(-1, 5) for c in range(9)}

        def show_row(r: int, t: float, step: float = 0.1) -> None:
            """!
            @brief Показывает строку таблицы.
            @param r Строка.
            @param t Начало.
            @param step Пауза между ячейками.
            """
            tab.show_row(r, t, step)

        def fly_row(r: int, t: float, step: float = 0.14) -> None:
            """!
            @brief Строка таблицы «вылетает» из предыдущей: числа съезжают вниз.
            @details Ячейка едет вниз копией числа из строки выше и меняется на
            новое число, только когда доехала, — по дороге надписи не налезают.
            @param r Строка.
            @param t Начало.
            @param step Пауза между ячейками.
            """
            tab.strips[r].show(t, 0.4)
            for c in range(9):
                tx = tab.text(r, c)
                if c == 0:
                    tx.show(t, 0.3)
                    continue
                tx.allow_overlap = True
                y_to = float(tx.p0["y"])
                tx.p0["y"] = base_y[(r - 1, c)]
                if rows[r - 1][c] != rows[r][c]:
                    tx.p0["text"] = rows[r - 1][c]
                    tx.set(t + step * c + 0.7, text=rows[r][c])
                tx.show(t + step * c, 0.2)
                tx.move(t + step * c, 0.7, y=y_to)

        # --- цепочка вызовов
        fa = add(Box(2.75, 7.3, 4.6, 0.8, "RssiNormalizer.full(raw)",
                     sub="normalize_energy(unit(raw))", kind="lib", size=11.5))
        fb = add(Box(7.95, 7.3, 4.6, 0.8, "RssiMath.to_unit_range(raw, 100, −105)",
                     sub="шаг 1 · math_core.py", kind="math", size=10.5))
        fc = add(Box(13.1, 7.3, 4.6, 0.8, "RssiMath.normalize_energy(x)",
                     sub="шаг 2 · math_core.py", kind="math", size=10.5))
        ar1 = add(Arrow([(5.05, 7.3), (5.65, 7.3)], color="#9aa3ad", lw=1.6, head=0.14))
        ar2 = add(Arrow([(10.25, 7.3), (10.8, 7.3)], color="#9aa3ad", lw=1.6, head=0.14))
        t = 0.3
        self.code(t, 13.6, "data.py · RssiNormalizer.full()")
        self.say(t, 4.6, "Перед сравнением числа RSSI приводят к общему виду. Это делает "
                         "RssiNormalizer.full(): сначала шаг 1, потом шаг 2.")
        fa.show(t + 0.2)
        ar1.draw(t + 1.0, 0.4)
        fb.show(t + 1.2)
        ar2.draw(t + 2.0, 0.4)
        fc.show(t + 2.2)

        # --- сырые числа
        t = 4.8
        self.say(t, 9.0, "Возьмём точку P и 8 соседних WAP. Сырые числа — в дБм: чем ближе к "
                         "нулю, тем громче. А 100 значит «не слышно».")
        show_row(-1, t + 0.2)
        show_row(0, t + 0.6)
        for c, v in enumerate(rawv):
            if v == nd:
                tab.mark(t + 2.4 + 0.1 * c, 0, c + 1, "#e9ebee")

        # --- линейка громкости
        xl, xr, ya, yb = 1.45, 10.25, 2.75, 1.55

        def xpos(v: float) -> float:
            """!
            @brief Положение значения в дБм на линейке.
            @param v Значение, дБм.
            @return x на линейке.
            """
            return xl + (v - floor_) / (-floor_) * (xr - xl)

        line_a = add(Arrow([(xl, ya), (xr, ya)], color="#7a828c", lw=1.4, head=0))
        line_b = add(Arrow([(xl, yb), (xr, yb)], color="#7a828c", lw=1.4, head=0))
        lab_a = add(Text(0.4, ya, "дБм", size=10, ha="left", color=MUTED))
        lab_b = add(Text(0.4, yb, "[0, 1]", size=10, ha="left", color=MUTED))
        ticks_a, ticks_b = [], []
        for v in (-105, -90, -75, -60, -45, -30, -15, 0):
            ticks_a.append(add(Text(xpos(v), ya - 0.25, str(v), size=9, color=MUTED)))
        for v in (0.0, 0.25, 0.5, 0.75, 1.0):
            xx = xl + v * (xr - xl)
            ticks_b.append(add(Text(xx, yb - 0.25, f"{v:g}", size=9, color=MUTED)))
        in_win = set(win)
        dots_g = add(Group(0.0, 0.0, z=3.0))
        dots = dots_g.add(Dots([xpos(raw[j]) for j in det], [ya] * len(det),
                               colors=[FLOW if j in in_win else BAR_BLUE for j in det],
                               size=80, ec="#ffffff", lw=0.6, z=3.0))
        pile = add(Dot(11.4, ya, 0.2, fc="#9aa1aa", z=3.1))
        pile_lab = add(Text(11.4, ya + 0.36, f"100 × {n_nd}", size=10, mono=True))
        t = 9.2
        self.say(t, 14.0, "Положим числа на линейку громкости: слева тихо (−105 дБм), справа "
                          f"громко (0). Серая кучка — {n_nd} пометок «100»: это не громкость.")
        for a in (line_a, lab_a):
            a.show(t + 0.2, 0.4)
        for k, a in enumerate(ticks_a):
            a.show(t + 0.3 + 0.03 * k, 0.3)
        dots.pop_in(t + 0.9, 1.4)
        pile.show(t + 2.4, 0.4)
        pile_lab.show(t + 2.4, 0.4)

        # --- шаг 1а: 100 -> -105
        t = 14.2
        self.code(t, 30.4, "math_core.py · RssiMath.to_unit_range()")
        self.say(t, 18.8, "Шаг 1. Пометку 100 заменяем на −105 — самый тихий сигнал. Теперь "
                          "каждое число — настоящая громкость.")
        fb.lit(t, t + 16.0)
        fly_row(1, t + 0.4)
        for c, v in enumerate(rawv):
            if v == nd:
                tab.mark(t + 1.3 + 0.14 * c, 1, c + 1, MARK_FC)
        pile.move(t + 2.0, 1.2, x=xl)
        pile_lab.move(t + 2.0, 1.2, x=xl + 0.55)
        pile_lab.set(t + 2.6, text=f"−105 × {n_nd}")

        # --- шаг 1б: обрезка
        t = 19.0
        rep_all = np.where(raw == nd, floor_, raw)
        n_clip = int(np.sum(rep_all != np.clip(rep_all, floor_, 0.0)))
        clip_txt = ("У точки P все числа уже внутри — ничего не меняется." if n_clip == 0 else
                    f"У точки P так прижимается чисел: {n_clip}.")
        self.say(t, 23.4, "Потом обрезка в [−105, 0]: что тише −105 или громче 0, прижимается "
                          "к краю. " + clip_txt)
        fly_row(2, t + 0.3)

        # --- шаг 1в: (x + 105) / 105
        j1 = next((c for c, v in enumerate(rawv) if v != nd), 0)
        f_scale = add(Text(13.55, 5.85, r"$x \;\to\; \dfrac{x + 105}{105}$", size=17))
        ex_line = add(Text(13.55, 4.75, f"({rawv[j1]} + 105) / 105\n= {unit[j1]:.4f}", size=11,
                           mono=True))
        t = 23.6
        self.say(t, 30.4, "И растягиваем линейку на отрезок от 0 до 1: −105 → 0, а 0 дБм → 1. "
                          f"Например, ({rawv[j1]} + 105) / 105 = {unit[j1]:.4f}.")
        f_scale.show(t + 0.2, 0.5)
        fly_row(3, t + 1.0)
        tab.mark(t + 2.4, 3, j1 + 1, MARK_FC)
        ex_line.show(t + 2.4, 0.5)
        line_b.show(t + 3.0, 0.4)
        lab_b.show(t + 3.0, 0.4)
        for k, a in enumerate(ticks_b):
            a.show(t + 3.1 + 0.03 * k, 0.3)
        dots_g.move(t + 3.6, 0.9, y=yb - ya)
        pile.move(t + 3.6, 0.9, y=yb)
        pile_lab.move(t + 3.6, 0.9, y=yb + 0.36)
        pile_lab.set(t + 4.1, text=f"0 × {n_nd}")

        # --- шаг 2: длина вектора
        t = 30.6
        self.code(t, 49.0, "math_core.py · RssiMath.normalize_energy()")
        self.say(t, 35.4, "Шаг 2. Один телефон слышит всё чуть громче, другой — тише. Чтобы это "
                          "не мешало сравнивать форму, все векторы приводят к одной длине.")
        fc.lit(t, t + 18.0)
        dy2 = 2 * tab.row_h
        tab.hide_rows([1, 2], t + 0.2)
        tab.lift_row(t + 0.6, 3, dy2)
        tab.lift_row(None, 4, dy2)
        for c in range(9):
            base_y[(3, c)] += dy2
        for a in [line_a, line_b, lab_a, lab_b, pile, pile_lab, dots_g] + ticks_a + ticks_b:
            a.hide(t + 0.2, 0.5)
        f_scale.hide(t + 0.2, 0.4)
        ex_line.hide(t + 0.2, 0.4)
        uvals = np.array([float(ex.p_unit[j]) for j in det])
        evals = np.array([float(ex.p_energy[j]) for j in det])
        vmax = float(max(uvals.max(), evals.max())) * 1.1
        bars = add(_ManyBars(0.9, 1.4, 9.8, 1.55, uvals, vmax=vmax, gap=0.3, z=2.6))
        k_en = bars.add_frame(evals)
        bars.p0["alpha"] = 1.0
        bars.grow_in(t + 0.9, 1.4)
        bars_lab = add(Text(5.8, 3.25, f"{n_det} слышимых WAP точки P по убыванию "
                                       f"(остальные {n_nd} — нули)", size=10, color=MUTED))
        bars_lab.show(t + 0.9, 0.4)

        t = 35.6
        f_len = add(Text(13.4, 5.85, r"$\|x\| = \sqrt{\sum_{j=1}^{%d} x_j^{\,2}}$" % ex.n_wap,
                         size=16))
        a0, a1 = float(ex.p_unit[det[0]]), float(ex.p_unit[det[1]])
        sq = L * L
        sum_txt = add(Text(13.4, 4.75, f"{a0:.4f}² + {a1:.4f}² + …\n= {sq:.4f}", size=10.5,
                           mono=True))
        root_txt = add(Text(13.4, 3.95, f"√{sq:.4f} = {L:.4f}", size=12, mono=True,
                            weight="bold"))
        self.say(t, 41.4, f"Длина вектора — корень из суммы квадратов всех {ex.n_wap} чисел. Нули "
                          f"ничего не добавляют, работают только {n_det} слышимых. У P длина "
                          f"{L:.4f}.")
        f_len.show(t + 0.2, 0.5)
        sum_txt.show(t + 1.6, 0.5)
        root_txt.show(t + 3.0, 0.5)
        unit_w = min(2.6, 3.8 / max(L, 1e-9))
        ruler = add(Rect(11.6, 2.35, unit_w * L, 0.3, fc=FLOW, ec="none", r=0.04, anchor="ll",
                         z=2.6))
        ruler_lab = add(Text(11.6, 2.95, f"длина ||x|| = {L:.4f}", size=10, ha="left"))
        one_mark = add(Arrow([(11.6 + unit_w, 2.2), (11.6 + unit_w, 2.8)], color=INK, lw=1.2,
                             head=0, dashed=True))
        one_lab = add(Text(11.6 + unit_w, 1.95, "1", size=10, color=MUTED))
        ruler.show(t + 3.6, 0.4)
        ruler_lab.show(t + 3.6, 0.4)
        one_mark.show(t + 3.6, 0.4)
        one_lab.show(t + 3.6, 0.4)

        # --- деление на длину
        t = 41.6
        self.say(t, 49.0, f"Делим каждое число на {L:.4f} — и длина становится ровно 1. "
                          "Все столбики меняют рост в одно и то же число раз, форма та же: важно, "
                          "какие WAP громче, а не насколько громкий телефон.")
        f_len.change(t + 0.2, r"$x \;\to\; \dfrac{x}{\|x\|}$", 0.6)
        sum_txt.hide(t + 0.2, 0.4)
        root_txt.hide(t + 0.2, 0.4)
        fly_row(4, t + 1.0)
        bars.to(t + 2.6, 1.4, "inout", k=float(k_en))
        ruler.to(t + 2.6, 1.4, "inout", w=unit_w)
        ruler_lab.change(t + 3.2, "длина ||x|| = 1", 0.6)
        for c, v in enumerate(energy):
            if v > 0:
                tab.mark(t + 3.0, 4, c + 1, MARK_FC)

        # --- итог
        t = 49.2
        self.code(t, 59.4, "prototype.py · ClassPrototypeBuilder.vectors()")
        self.say(t, 54.2, "Окно эталона по умолчанию делает оба шага — full(). В режиме «[0, 1] "
                          "без нормирования длины» — только шаг 1: unit().")
        fa.lit(t + 0.2, t + 4.6)
        t = 54.4
        self.say(t, 59.4, "Если строка совсем пустая (ничего не слышно), её длина 0. На ноль "
                          "делить нельзя, поэтому такая строка просто остаётся нулями.")
        fc.lit(t + 0.2, t + 4.6)
        self.duration = 60.0





# ----------------------------------------------------------------------------
# C3. Эталон = среднее класса
# ----------------------------------------------------------------------------

class PrototypeMean(Scene):
    """!
    @brief Эталон — среднее нормированных векторов класса; график и наведение.

    @details Четыре настоящих вектора класса (нормировка "energy") по WAP
    ex.proto_top: сумма по столбцам, деление на 4, «съезжание» столбиков в
    среднее; затем настоящий эталон по всем точкам класса
    (PrototypeClassifier.class_mean: x.sum(axis=0) / x.shape[0]),
    ClassPrototype(vector, count, norm), ClassPrototypePlotter.draw() и
    наведение: wap_at() → строка состояния.
    """
    chapter = CHAPTER
    title = "Эталон = среднее класса"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        add = self.add
        c = _r1(ex)
        n_cls = int(ex.proto.count)
        top = c.top
        nw = len(top)
        names = [ex.train.wap_cols[j] for j in top]
        vals = np.asarray(c.vals)
        k_pts = vals.shape[0]
        ssum = vals.sum(axis=0)

        def f4(v: float) -> str:
            """!
            @brief Число в ячейке: ноль без знаков после запятой.
            @param v Значение.
            @return Строка.
            """
            return "0" if v == 0 else f"{v:.4f}"

        rows = [[f"точка № {r}"] + [f4(v) for v in vals[i]] for i, r in enumerate(c.rows)]
        rows.append(["сумма"] + [f4(v) for v in ssum])
        rows.append([f"сумма ÷ {k_pts}"] + [f4(v) for v in c.mean4])
        rows.append([f"эталон: ÷ {n_cls}"] + [f4(v) for v in c.proto_vals])
        n_rows = len(rows)
        tab = _FastTable(self, 0.4, 7.15, [2.55] + [1.15] * nw, rows, ["вектор"] + names,
                         row_h=0.5, size=10)
        r_sum, r_mean, r_proto = k_pts, k_pts + 1, k_pts + 2

        # --- столбики: по группе на WAP, в группе по столбику на точку
        bx0, bw, by0, bh = 8.4, 7.0, 1.95, 2.9
        n_slots = nw * (k_pts + 1)
        vmax = float(max(vals.max(), c.proto_vals.max())) * 1.12
        shades = ["#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c"]
        point_bars = []
        for i in range(k_pts):
            slots = [w * (k_pts + 1) + i + 0.5 for w in range(nw)]
            pb = add(_ManyBars(bx0, by0, bw, bh, vals[i], vmax=vmax, slots=slots,
                               n_slots=n_slots, color=shades[(i + 2) % len(shades)], gap=0.15,
                               z=2.5 + 0.01 * i))
            pb.add_frame(c.mean4, [w * (k_pts + 1) + (k_pts - 1) / 2 + 0.5 for w in range(nw)])
            pb.p0["alpha"] = 1.0
            point_bars.append(pb)
        mid = [w * (k_pts + 1) + (k_pts - 1) / 2 + 0.5 for w in range(nw)]
        mean_bars = add(_ManyBars(bx0, by0, bw, bh, c.mean4, vmax=vmax, slots=mid,
                                  n_slots=n_slots, color=FLOW, gap=0.15, z=2.7))
        mean_bars.add_frame(c.proto_vals, mid)
        mean_bars.p0["alpha"] = 0.0
        axis = add(Arrow([(bx0, by0), (bx0 + bw, by0)], color="#7a828c", lw=1.2, head=0))
        wlabs = [add(Text(mean_bars.slot_x(m), by0 - 0.22, nm, size=9.5, mono=True))
                 for m, nm in zip(mid, names)]
        mean_labs = [add(Text(mean_bars.slot_x(m), mean_bars.top_y(v) + 0.2, f4(v), size=9.5,
                              mono=True, color="#9a4f00"))
                     for m, v in zip(mid, c.mean4)]
        formula = add(Text(11.9, 6.75, r"$p_c = \dfrac{1}{N_c}\;\cdot\;\sum_{i=1}^{N_c} x_i$",
                           size=19))
        code_line = add(Text(11.9, 5.75, "x.sum(axis=0) / x.shape[0]", size=10.5, mono=True,
                             color=MUTED))

        t = 0.3
        self.code(t, 25.0, "math_core.py · PrototypeClassifier.class_mean()")
        self.say(t, 4.6, "Что такое эталон? Как средний рост в классе: сложить рост всех "
                         "учеников и разделить на их число. Только складываем векторы.")
        tab.show_row(-1, t + 0.5)
        t = 4.8
        self.say(t, 9.6, f"Возьмём {k_pts} настоящие точки этого класса, уже нормированные. По "
                         f"{nw} самым сильным WAP эталона у каждой точки своё число.")
        axis.show(t, 0.4)
        for w in wlabs:
            w.show(t, 0.4)
        for i in range(k_pts):
            tab.show_row(i, t + 0.5 + 0.9 * i, 0.08)
            point_bars[i].grow_in(t + 0.7 + 0.9 * i, 0.8)

        t = 9.8
        self.say(t, 14.6, "Складываем числа по столбцам — получаем сумму. Делим её на "
                          f"количество точек ({k_pts}) — получаем среднее.")
        tab.show_row(r_sum, t + 0.8)
        for col in range(1, nw + 1):
            tab.mark(t + 1.4, r_sum, col, "#e3eefa")
        tab.show_row(r_mean, t + 2.6)
        for col in range(1, nw + 1):
            tab.mark(t + 3.2, r_mean, col, MARK_FC)

        t = 14.8
        self.say(t, 19.8, f"Столбики {k_pts} точек съезжаются в один: его высота — среднее. "
                          "Так и записывается формула эталона.")
        for pb in point_bars:
            pb.to(t + 0.4, 1.6, "inout", k=1.0)
        mean_bars.show(t + 1.9, 0.4)
        for pb in point_bars:
            pb.hide(t + 2.2, 0.3)
        for k, ml in enumerate(mean_labs):
            ml.show(t + 2.3 + 0.1 * k, 0.4)
        formula.show(t + 2.8, 0.6)
        code_line.show(t + 3.4, 0.5)

        t = 20.0
        self.say(t, 25.0, f"Программа делает то же сразу для всех {n_cls} точек класса и всех "
                          f"{ex.n_wap} WAP. Числа уже другие — это настоящий эталон всего класса.")
        tab.show_row(r_proto, t + 0.4)
        for col in range(1, nw + 1):
            tab.mark(t + 1.0, r_proto, col, "#fde6cc")
        mean_bars.to(t + 1.4, 1.2, "inout", k=1.0)
        for ml, m, v in zip(mean_labs, mid, c.proto_vals):
            ml.change(t + 1.6, f4(v), 0.5)
            ml.move(t + 1.4, 1.2, y=mean_bars.top_y(v) + 0.2)

        # --- часть 2: ClassPrototype и график
        t = 25.2
        fade = [axis, mean_bars, formula, code_line] + wlabs + mean_labs
        for a in fade:
            a.hide(t, 0.5)
        tab.hide_rows(range(-1, n_rows), t)
        pw = _ProtoWin(self, 5.2, 4.32, 9.8, 6.25, ex.proto.vector, ex.proto_title,
                       ex.train.wap_cols)
        cp_title = add(Text(13.05, 7.45, "ClassPrototype", size=12, weight="bold"))
        cp = add(Table(10.55, 7.15, [1.5, 3.5], [["vector", f"{ex.n_wap} чисел"],
                                                 ["count", str(n_cls)],
                                                 ["norm", '"energy"']], row_h=0.42, size=10))
        plot = add(Box(13.05, 4.55, 4.6, 0.8, "ClassPrototypePlotter",
                       sub="draw(fig, proto, title)", kind="lib", size=11.5))
        wap_at = add(Box(13.05, 2.75, 4.6, 0.8, "plotter.wap_at(ax, proto, event)",
                         sub="j = round(event.xdata) − 1", kind="lib", size=10.5))
        ctrl = add(Box(13.05, 1.65, 4.6, 0.62, "PrototypeController._on_motion", kind="controller",
                       size=10.5))
        self.code(t, 36.2, "prototype.py · ClassPrototype · ClassPrototypePlotter.draw()")
        self.say(t, 30.2, "Результат упаковывается в ClassPrototype: сам вектор, сколько точек "
                          "усреднено и какая нормировка.")
        cp_title.show(t + 0.6, 0.4)
        for r in range(3):
            for col in range(2):
                cp.rect(r, col).p0["alpha"] = 0.0
                cp.text(r, col).p0["alpha"] = 0.0
                cp.rect(r, col).show(t + 0.8 + 0.4 * r, 0.3)
                cp.text(r, col).show(t + 0.8 + 0.4 * r, 0.3)
        pw.show_frame(t + 1.0)
        plot.show(t + 2.6, 0.5)

        t = 30.4
        self.say(t, 36.2, f"ClassPrototypePlotter.draw() ставит по столбику на каждый из "
                          f"{ex.n_wap} WAP. В заголовке — сколько векторов усреднено, сколько "
                          "WAP не нули и какова длина эталона.")
        _send(self, [(13.05, 5.83), (13.05, 4.95)], t + 0.2, "proto", dur=0.6, keep=0.3,
              trim=(0.1, 0.1))
        plot.lit(t + 0.9, t + 4.0)
        _send(self, [(10.75, 4.55), (10.1, 4.55)], t + 1.2, None, keep=0.6)
        pw.draw_chart(t + 1.5, 1.8)
        pw.status.change(t + 3.6, "наведите на столбик — WAP и среднее нормированное значение",
                         0.4)

        # --- наведение
        def hover(t0: float, j: int, caption: str, t1: float) -> None:
            """!
            @brief Курсор наводится на столбик WAP j, строка состояния меняется.
            @param t0 Начало.
            @param j Номер WAP.
            @param caption Подпись.
            @param t1 Конец подписи.
            """
            bx, byy = pw.bar_xy(j)
            ytip = max(byy, pw.y + pw.ax_y0 + 0.25) + 0.05
            cur.go(t0, 1.0, bx, ytip)
            mark = add(Rect(bx, pw.y + pw.ax_y0, 0.06, pw.ax_h, fc=FLOW, ec="none", r=0.0,
                            anchor="bottom", z=2.9, alpha=0.0))
            mark.to(t0 + 1.0, 0.3, alpha=0.55)
            mark.hide(t1 - 0.6, 0.4)
            xdata = j + 1 + 0.2
            _send(self, [(10.1, 3.1), (10.75, 3.1)], t0 + 1.2, None, keep=0.8)
            wap_at.lit(t0 + 1.5, t0 + 3.6)
            wap_at.sub.change(t0 + 1.6, f"round({xdata:.1f}) − 1 = {j}")
            ctrl.lit(t0 + 2.6, t0 + 4.4)
            v = float(ex.proto.vector[j])
            extra = "" if v > 0 else " (не виден в классе)"
            pw.status.change(t0 + 3.0, f"{ex.train.wap_cols[j]}: {v:.4f}{extra}", 0.4)
            self.say(t0, t1, caption)

        cur = add(Cursor(10.6, 6.5))
        wap_at.show(36.4, 0.5)
        ctrl.show(36.6, 0.5)
        cur.show(36.4, 0.3)
        jt = int(top[0])
        self.code(36.4, 48.6, "prototype_controller.py · _on_motion() · prototype.py · wap_at()")
        hover(36.6, jt, "Наводим мышь на высокий столбик. wap_at() переводит положение курсора "
                        "в номер WAP: j = round(xdata) − 1. Строка состояния: имя WAP и число.",
              42.4)
        hover(42.6, c.zero_j, "А у нулевого столбика — приписка «не виден в классе»: этот роутер "
                              "на этаже не услышала ни одна точка.", 48.6)
        cur.hide(48.4, 0.4)
        t = 48.8
        self.say(t, 54.6, f"Кстати, длина эталона {ex.proto_norm:.3f} — меньше 1: точки класса "
                          "немного разные, и их среднее «короче» каждого отдельного вектора.")
        pw.title.pulse(t + 0.5, 0.8)
        self.duration = 55.4



class _Rule(_PathActor):
    """!
    @brief Двойная черта на месте строки «=====» в отчёте.
    @details Строка из одних «=» рисуется двумя тонкими полосками той же
    длины: выглядит так же, а рисуется быстрее текста.
    """

    def __init__(self, x: float, y: float, w: float, color=INK, z: float = 2.0):
        """!
        @brief Создаёт черту.
        @param x Левый край.
        @param y Середина по высоте.
        @param w Длина.
        @param color Цвет.
        @param z Порядок наложения.
        """
        super().__init__(x, y, fc=color, ec="none", z=z)
        self.w = float(w)

    def geometry(self, t: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """!
        @brief Две полоски.
        @param t Время.
        @return (вершины, коды).
        """
        return _rects(np.array([0.0, 0.0]), np.array([0.025, -0.055]),
                      np.array([self.w, self.w]), np.array([0.05, -0.03]))


class _ResearchWin:
    """!
    @brief Макет окна ResearchView («UJIndoorLoc — исследование…»).
    @details Те же надписи, что в views/research_view.py: «M (WAP по Фишеру):»,
    «Ранги r:», «Повторов замера:», флажок «эталоны», «Запустить», справа
    «Отчёт…» и «PNG графиков…»; вторая строка — «Валидация:» с путём и
    «Файл валидации…»; слева текстовый отчёт, справа вкладки графиков
    (ResearchPlotter.TITLES), внизу строка состояния и индикатор.
    """

    ## @brief Число видимых строк отчёта.
    SLOTS = 5

    def __init__(self, scene: Scene, ex, x: float = 8.0, y: float = 2.9, w: float = 15.4,
                 h: float = 3.4):
        """!
        @brief Строит окно.
        @param scene Сцена.
        @param ex Examples.
        @param x Центр.
        @param y Центр.
        @param w Ширина.
        @param h Высота.
        """
        self.scene, self.x, self.y = scene, x, y
        win = scene.add(Window(x, y, w, h, "UJIndoorLoc — исследование: отбор WAP по Фишеру и SVD",
                               size=9))
        self.win = win
        r1, r2 = win.top() - 0.25, win.top() - 0.68
        cx = -w / 2 + 0.15
        self.widgets = []

        def lab(text: str) -> None:
            """!
            @brief Надпись в строке полей окна.
            @param text Текст.
            """
            nonlocal cx
            self.widgets.append(win.label(text, cx, r1, size=9))
            cx += measure(text, 9)[0] + 0.05

        def fld(text: str) -> Box:
            """!
            @brief Поле ввода в строке полей окна.
            @param text Текст поля.
            @return Box поля.
            """
            nonlocal cx
            fw = measure(text, 9)[0] + 0.16
            b = _field(win, text, cx, r1, fw)
            self.widgets.append(b)
            cx += fw + 0.12
            return b

        lab("M (WAP по Фишеру):")
        self.m_field = fld(ex.m_text)
        lab("Ранги r:")
        self.r_field = fld(ex.ranks_text)
        lab("Повторов замера:")
        self.rep_field = fld(f"{config.TIMING_REPEATS}  ⇕")
        chk = _checkbox(win, cx, r1, "эталоны")
        self.widgets += [chk.box, chk.tick, chk.label]
        cx = chk.right + 0.14
        rw = measure("Запустить", 9)[0] + 0.3
        self.run_btn = win.button("Запустить", cx + rw / 2, r1, w=rw, size=9)
        self.run_xy = (x + cx + rw / 2, y + r1)
        self.widgets.append(self.run_btn)
        pw_ = measure("PNG графиков…", 9)[0] + 0.3
        ow = measure("Отчёт…", 9)[0] + 0.3
        self.widgets.append(win.button("PNG графиков…", w / 2 - 0.15 - pw_ / 2, r1, w=pw_, size=9))
        self.widgets.append(win.button("Отчёт…", w / 2 - 0.15 - pw_ - 0.08 - ow / 2, r1, w=ow,
                                       size=9))
        cx = -w / 2 + 0.15
        self.widgets.append(win.label("Валидация:", cx, r2, size=9))
        cx += measure("Валидация:", 9)[0] + 0.08
        self.widgets.append(win.label(config.VAL_CSV_PATH, cx, r2, size=9, mono=True))
        cx += measure(config.VAL_CSV_PATH, 9, mono=True)[0] + 0.2
        vw = measure("Файл валидации…", 9)[0] + 0.3
        self.widgets.append(win.button("Файл валидации…", cx + vw / 2, r2, w=vw, size=9))
        # --- отчёт и вкладки
        top_b, bot_b = r2 - 0.27, -h / 2 + 0.36
        rep_w = 6.0
        self.rep_x0 = -w / 2 + 0.15
        self.report = win.add(Rect(self.rep_x0, bot_b, rep_w, top_b - bot_b, fc="#ffffff",
                                   ec="#b7bec7", lw=1.0, r=0.02, anchor="ll", z=1.2))
        self.rep_top = top_b
        self.rep_chars = int((rep_w - 0.2) / measure("x" * 10, 9, mono=True)[0] * 10)
        tx = self.rep_x0 + rep_w + 0.2
        right = w / 2 - 0.15
        strip = ""
        for i, title in enumerate(ResearchPlotter.TITLES):
            cand = f"{strip} │ {title}" if strip else title
            if i >= 2 or measure(cand + " │ …", 9)[0] > right - tx - 0.25:
                strip += " │ …"
                break
            strip = cand
        self.tabs = [win.add(Rect(tx, top_b - 0.3, right - tx, 0.3, fc="#eef0f3", ec="#c3c9d1",
                                  lw=0.8, r=0.03, anchor="ll", z=1.25)),
                     win.label(strip, tx + 0.1, top_b - 0.15, size=9)]
        self.panel = win.add(Rect(self.rep_x0 + rep_w + 0.2, bot_b, right - self.rep_x0 - rep_w - 0.2,
                                  top_b - 0.3 - bot_b, fc="#fafbfc", ec="#c3c9d1", lw=0.8, r=0.02,
                                  anchor="ll", z=1.2))
        sy = -h / 2 + 0.17
        self.status = win.label("Нажмите «Запустить».", -w / 2 + 0.2, sy, size=9, color="#3b4250")
        self.track = win.add(Rect(w / 2 - 1.1, sy, 1.6, 0.14, fc="#e6e9ee", ec="#b7bec7", lw=0.8,
                                  r=0.03, z=1.3, alpha=0.0))
        self.block = win.add(Rect(w / 2 - 1.7, sy, 0.4, 0.1, fc="#2f6db3", ec="none", r=0.03,
                                  z=1.35, alpha=0.0))
        self._lines: List[Text] = []
        self._line_t: List[float] = []

    def field_xy(self, box: Box) -> Tuple[float, float]:
        """!
        @brief Центр поля в координатах кадра.
        @param box Поле.
        @return (x, y).
        """
        return self.x + float(box.p0["x"]), self.y + float(box.p0["y"])

    def show(self, t: float) -> None:
        """!
        @brief Окно появляется, виджеты — по очереди.
        @param t Начало.
        """
        self.win.show(t, 0.5)
        for k, a in enumerate(self.widgets):
            a.show(t + 0.3 + 0.06 * k, 0.3)

    def running(self, t: float, until: float) -> None:
        """!
        @brief set_running(True): кнопка «Запустить» неактивна, бегает индикатор.
        @param t Начало.
        @param until До какого момента бегает индикатор.
        """
        self.run_btn.rect.to(t, 0.3, fc="#eceef1")
        self.run_btn.label.to(t, 0.3, color="#a3a9b2")
        self.track.to(t, 0.3, alpha=1.0)
        self.block.to(t, 0.3, alpha=1.0)
        x0 = float(self.block.p0["x"])
        tt, k = t, 0
        while tt < until:
            self.block.to(tt, 0.7, "inout", x=x0 + (1.2 if k % 2 == 0 else 0.0))
            tt += 0.7
            k += 1

    def append(self, t: float, line: str) -> None:
        """!
        @brief append_log(): строка дописывается в отчёт, старые уезжают вверх.
        @param t Момент.
        @param line Строка отчёта.
        """
        n = self.rep_chars
        s = line.strip("\n")
        if len(s) > n:
            s = s[:n] if set(s) == {"="} else s[:n - 1] + "…"
        k = len(self._lines)
        step = 0.3
        y0 = self.y + self.rep_top - 0.17
        lx, ly = self.x + self.rep_x0 + 0.1, y0 - min(k, self.SLOTS - 1) * step
        if s and set(s) == {"="}:
            tx = self.scene.add(_Rule(lx, ly, measure(s, 9, mono=True)[0]))
        else:
            tx = self.scene.add(Text(lx, ly, s, size=9, mono=True, ha="left", z=2.0))
        tx.show(t, 0.4)
        if k >= self.SLOTS:
            for i, old in enumerate(self._lines):
                slot = i - (k + 1 - self.SLOTS)
                if slot < 0:
                    if slot == -1:
                        old.hide(t - 0.05, 0.25)
                else:
                    old.move(t - 0.05, 0.3, y=y0 - slot * step)
        self._lines.append(tx)

    def hide_lines(self, t: float) -> None:
        """!
        @brief Прячет все строки отчёта.
        @param t Момент.
        """
        for ln in self._lines:
            ln.hide(t, 0.4)


# ----------------------------------------------------------------------------
# C4. Окно исследования и кнопка «Запустить»
# ----------------------------------------------------------------------------

class ResearchStart(Scene):
    """!
    @brief Окно исследования, «Запустить» и два потока с очередью.

    @details MainController.open_research(): ResearchModel(ds) создаётся один
    раз → ResearchController.open(model, master) → ResearchView. Контроллер
    подписывается на started, log, finished, failed. «Запустить» → run():
    parse_int_list() → ExperimentConfig → model.start() → «started» →
    _on_started → Thread(target=_work, daemon=True).start(). Затем рабочий
    поток кладёт строки в очередь, а главный поток каждые 100 мс вызывает
    _poll() → model.poll() → «log» → _on_log → append_log.
    """
    chapter = CHAPTER
    title = "Окно исследования и кнопка «Запустить»"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        add = self.add
        mw = _main_window(self, 3.95, 7.05, 7.3, 1.4, ex)
        btn, bx, by = mw.buttons["Исследование…"]
        mc = add(Box(9.75, 7.05, 3.3, 0.75, "MainController", sub="open_research()",
                     kind="controller", size=11.5))
        rm = add(Box(13.95, 7.05, 3.3, 0.75, "ResearchModel", sub="report = None", kind="model",
                     size=11.5))
        rc = add(Box(9.75, 5.45, 3.9, 0.8, "ResearchController", sub="open(model, master)",
                     kind="controller", size=11.5))
        rw = _ResearchWin(self, ex)
        for a in (mw.win, mc):
            a.show(0.2, 0.5)

        # --- A. открытие окна
        t = 0.4
        self.say(t, 4.6, "Пользователь нажимает «Исследование…». В этом окне программа узнаёт, "
                         "сколько роутеров нужно, чтобы угадывать здание и этаж.")
        cur = add(Cursor(6.5, 4.9))
        cur.show(0.6, 0.3)
        cur.go(0.9, 1.1, bx - 0.1, by - 0.05)
        cur.click(2.1)
        btn.press(2.1)
        cur.hide(3.0, 0.4)
        t = 2.4
        self.code(t, 9.6, "main_controller.py · open_research()")
        _send(self, [(bx + 0.4, by - 0.2), (bx + 0.4, 6.2), (7.85, 6.2), (7.85, 6.86), (8.1, 6.86)],
              t, "клик", dur=0.9, keep=0.5, trim=(0.2, 0.15))
        mc.lit(t + 0.9, t + 7.0)

        t = 4.8
        self.say(t, 9.6, "Модель исследования создаётся только в первый раз: ResearchModel(ds) "
                         "живёт в MainController и хранит последний отчёт, даже если окно закрыть.")
        mc.sub.change(t + 0.2, "ResearchModel(self.model.ds)")
        rm.show(t + 0.6, 0.5)
        _send(self, [(11.4, 7.05), (12.3, 7.05)], t + 0.7, None, keep=0.8)
        rm.lit(t + 1.2, t + 3.0)

        t = 9.8
        self.code(t, 19.6, "research_controller.py · open()")
        self.say(t, 14.6, "Потом ResearchController.open(model, master): тексты полей берутся из "
                          "model.cfg, и строится окно ResearchView.")
        mc.sub.change(t, "ResearchController.open(…)")
        rc.show(t + 0.3, 0.5)
        _send(self, [(9.75, 6.67), (9.75, 5.85)], t + 0.3, None, keep=0.6)
        rc.lit(t + 0.9, t + 4.6)
        _send(self, [(13.95, 6.67), (13.95, 6.1), (11.7, 6.1), (11.7, 5.85)], t + 1.0,
              "model.cfg", dur=0.9, keep=0.3, trim=(0.3, 0.35))
        rc.sub.change(t + 2.0, "ResearchView(master, TITLES, …)")
        rw.show(t + 2.4)

        t = 14.8
        self.say(t, 19.6, "В окне: поля M и рангов r, «Повторов замера», флажок «эталоны», "
                          "«Запустить». Слева будет текстовый отчёт, справа — вкладки графиков.")
        mw.win.hide(t, 0.5)
        for k, a in enumerate((rw.m_field, rw.r_field, rw.rep_field, rw.run_btn)):
            a.pulse(t + 0.4 + 0.5 * k, 0.6)
        rw.report.pulse(t + 2.6, 0.7)
        rw.panel.pulse(t + 3.2, 0.7)

        # --- B. подписка на события модели
        t = 19.8
        self.code(t, 24.8, "research_controller.py · __init__()")
        self.say(t, 24.8, "Контроллер подписывается на четыре события модели: started, log, "
                          "finished, failed — у каждого свой обработчик.")
        mc.hide(t, 0.5)
        rc.sub.change(t + 0.2, "self.listen(…) × 4")
        rc.lit(t, t + 4.6)
        chips = []
        spots = [(2.0, 6.85), (5.65, 6.85), (2.0, 6.25), (5.65, 6.25)]
        for k, (ev, (sx, sy)) in enumerate(zip(("started", "log", "finished", "failed"), spots)):
            ch = add(Token(6.0, 5.45, f'listen("{ev}", _on_{ev})', size=9, kind="event", w=3.4))
            ch.show(t + 0.6 + 0.8 * k, 0.3)
            ch.move(t + 0.6 + 0.8 * k, 0.8, x=sx, y=sy)
            ch.hide(25.0, 0.4)
            chips.append(ch)

        # --- C. «Запустить» → run()
        t = 25.0
        self.say(t, 28.6, "Пользователь нажимает «Запустить».")
        rx_, ry_ = rw.run_xy
        cur2 = add(Cursor(9.0, 1.9))
        cur2.show(t, 0.3)
        cur2.go(t + 0.3, 1.0, rx_ - 0.1, ry_ - 0.05)
        cur2.click(t + 1.4)
        rw.run_btn.press(t + 1.4)
        cur2.hide(t + 2.2, 0.4)
        t = 26.6
        self.code(t, 33.6, "research_controller.py · run()")
        _send(self, [(rx_ + 0.3, ry_ + 0.18), (rx_ + 0.3, 4.8), (11.2, 4.8), (11.2, 5.05)], t,
              "клик", dur=0.8, keep=0.3, trim=(0.0, 0.1))
        rc.lit(t + 0.9, t + 16.0)
        rc.sub.change(t + 1.0, "run()")

        t = 28.8
        self.say(t, 33.6, "run() читает поля. parse_int_list() превращает текст в список: "
                          "запятые и пробелы — разделители, повторы убираются, числа "
                          "сортируются, и все должны быть больше нуля.")
        lines = [(0.5, 7.5, f'ranks = parse_int_list("{ex.ranks_text}")', INK),
                 (0.5, 7.12, f"      → {ex.ranks_parsed}", "#9a4f00"),
                 (0.5, 6.62, f'm_grid = parse_int_list("{ex.m_text}")', INK),
                 (0.5, 6.24, f"      → {ex.m_parsed}", "#9a4f00"),
                 (0.5, 5.74, f"repeats = max(1, int({config.TIMING_REPEATS}))"
                             f" = {config.TIMING_REPEATS}", INK)]
        parse_txt = [add(Text(x_, y_, s_, size=9.5, mono=True, ha="left", color=col))
                     for x_, y_, s_, col in lines]
        note = add(Text(0.5, 5.22, '";" и " " → "," · разрезать · int · set · sorted · все > 0',
                        size=9, mono=True, ha="left", color=MUTED))
        rw.r_field.lit(t + 0.2, t + 1.4)
        parse_txt[0].type_on(t + 0.2, 1.0)
        parse_txt[1].show(t + 1.4, 0.4)
        rw.m_field.lit(t + 1.8, t + 3.0)
        parse_txt[2].type_on(t + 1.8, 1.1)
        parse_txt[3].show(t + 3.1, 0.4)
        rw.rep_field.lit(t + 3.3, t + 4.2)
        parse_txt[4].type_on(t + 3.3, 0.8)
        note.show(t + 4.0, 0.4)

        t = 33.8
        self.code(t, 42.8, "models.py · ResearchModel.start()")
        self.say(t, 37.8, "Из этих чисел собирается ExperimentConfig. Он ложится в model.cfg, и "
                          "model.start() запускает расчёт.")
        rc.sub.change(t + 0.1, "model.cfg = ExperimentConfig(…)")
        _send(self, [(11.7, 5.6), (13.6, 5.6), (13.6, 6.67)], t + 0.5,
              f"ExperimentConfig(m_grid, ranks,\n timing_repeats={config.TIMING_REPEATS}, "
              "prototypes=True)", dur=1.2, keep=0.3, trim=(1.75, 0.3), size=9)
        rm.lit(t + 1.8, t + 9.0)
        rm.sub.change(t + 2.0, "start()")

        t = 38.0
        self.say(t, 42.8, "start() рассылает событие «started». _on_started() очищает отчёт, "
                          "выключает «Запустить», включает бегущий индикатор и пишет «Идёт "
                          "расчёт…».")
        rm.sub.change(t + 0.1, 'emit("started")')
        for a in parse_txt + [note]:
            a.hide(t, 0.5)
        _send(self, [(12.6, 6.67), (12.6, 5.3), (11.7, 5.3)], t + 0.3, '"started"', color=EVENT,
              kind="event", dur=0.8, keep=0.3, trim=(0.35, 0.0), dashed=True)
        rc.sub.change(t + 1.3, "_on_started()")
        rw.report.pulse(t + 1.6, 0.6)
        rw.running(t + 2.0, 71.0)
        rw.status.change(t + 2.4, "Идёт расчёт…", 0.4)

        t = 43.0
        self.code(t, 47.6, "models.py · ResearchModel.start()")
        self.say(t, 47.6, "И главное: start() заводит отдельный рабочий поток — "
                          "threading.Thread(target=_work, daemon=True).start(). Считать будет "
                          "он, а не окно.")
        rm.sub.change(t + 0.2, "Thread(target=_work).start()")
        rm.pulse(t + 1.0, 0.8)
        rc.sub.change(t + 0.4, "after(100, _poll)")

        # --- D. два потока и очередь
        t = 47.8
        for a in (rc, rm):
            a.hide(t, 0.5)
        lane_w = add(Rect(8.0, 7.3, 15.4, 0.8, fc="#eef8ee", ec=PALETTE["model"][1], lw=1.2,
                          r=0.1, z=1.0))
        lane_t = add(Rect(8.0, 5.3, 15.4, 0.8, fc="#eef5fd", ec=PALETTE["view"][1], lw=1.2,
                          r=0.1, z=1.0))
        pipe = add(Rect(8.9, 6.33, 12.2, 0.46, fc="#eceff3", ec="#5f6b7a", lw=1.4, r=0.2, z=1.1))
        lab_w = [add(Text(0.5, 7.3, "рабочий поток\n«повар»", size=10, weight="bold",
                          ha="left"))]
        lab_t = [add(Text(0.5, 5.3, "главный поток Tk\n«официант»", size=10, weight="bold",
                          ha="left"))]
        lab_q = add(Text(0.5, 6.33, "queue.Queue", size=9.5, mono=True, ha="left"))
        w_load = add(Box(6.0, 7.3, 2.45, 0.46, "loader.load(val_path)", kind="model", size=9.5,
                         mono=True, weight="normal", lw=1.2))
        w_run = add(Box(9.75, 7.3, 2.8, 0.46, "ExperimentRunner(…).run()", kind="model", size=9.5,
                        mono=True, weight="normal", lw=1.2))
        w_put = add(Box(13.65, 7.3, 2.35, 0.46, 'q.put(("log", line))', kind="model", size=9.5,
                        mono=True, weight="normal", lw=1.2))
        t_poll = add(Box(7.6, 5.3, 2.65, 0.46, "_poll() · каждые 100 мс", kind="controller",
                         size=9.5, mono=True, weight="normal", lw=1.2))
        t_emit = add(Box(11.75, 5.3, 3.55, 0.46, 'poll() → emit("log") → _on_log()',
                         kind="controller", size=9.5, mono=True, weight="normal", lw=1.2))
        for k, a in enumerate([lane_w, lane_t, pipe] + lab_w + lab_t + [lab_q]):
            a.show(t + 0.3 + 0.08 * k, 0.4)
        for k, a in enumerate((w_load, w_run, w_put, t_poll, t_emit)):
            a.show(t + 1.0 + 0.15 * k, 0.4)
        self.code(t, 57.0, "models.py · ResearchModel._work() · poll()")
        self.say(t, 52.6, "Теперь работают двое, как в кафе. Повар — рабочий поток — готовит "
                          "на кухне и ставит готовое на раздачу: в очередь queue.Queue.")

        log = [f"Загрузка валидации: {config.VAL_CSV_PATH}", f"  {ex.val.path}"] + \
            list(ex.log_lines[:6])
        t0 = 50.0
        gap = 2.0
        for k, line in enumerate(log):
            s_ = line.strip()
            tok_txt = s_ if len(s_) <= 20 else s_[:19] + "…"
            ts = t0 + k * gap
            src = w_load if k <= 1 else w_run
            src.lit(ts - 0.4, ts + 0.3)
            w_put.lit(ts - 0.1, ts + 0.5)
            path = [(13.65, 6.86), (13.65, 6.33), (3.6, 6.33)]
            tok = add(Token(13.65, 6.86, tok_txt, size=9, z=7.5))
            tok.show(ts, 0.25)
            tok.along(ts + 0.1, 1.3, path)
            tick = ts + 1.55
            t_poll.lit(tick - 0.15, tick + 0.45)
            tok.along(tick, 0.45, [(3.6, 6.33), (3.6, 4.78)])
            tok.hide(tick + 0.4, 0.25)
            t_emit.lit(tick + 0.15, tick + 0.7)
            rw.append(tick + 0.55, line)

        t = 52.8
        self.say(t, 58.6, "Официант — главный поток Tk — каждые 100 мс (здесь замедлено) "
                          "вызывает _poll(): model.poll() забирает строки из очереди и рассылает "
                          "событие «log».")
        t = 58.8
        self.code(t, 70.6, "research_controller.py · _on_log()")
        self.say(t, 64.6, "_on_log() передаёт строку окну, append_log() дописывает её в отчёт и "
                          "прокручивает вниз. Это настоящие первые строки отчёта.")
        t = 64.8
        self.say(t, 70.6, "Окно не зависает: главный поток свободен. А трогать виджеты Tk можно "
                          "только из главного потока — поэтому повар не выходит в зал, а "
                          "ставит всё в очередь.")
        self.duration = 71.2



class _Recipe:
    """!
    @brief Список строк кода («рецепт») с подсветкой текущей строки.
    @details Ещё не выполненные строки — серые, текущая — на жёлтой плашке,
    выполненные — тёмные.
    """

    def __init__(self, scene: Scene, x: float, y_top: float, w: float, lines: Sequence[str],
                 step: float = 0.42, size: float = 9.5):
        """!
        @brief Создаёт список.
        @param scene Сцена.
        @param x Левый край.
        @param y_top Центр первой строки.
        @param w Ширина плашки подсветки.
        @param lines Строки.
        @param step Шаг строк.
        @param size Кегль.
        """
        self.scene, self.x, self.y_top, self.step = scene, x, y_top, step
        self.bar = scene.add(Rect(x - 0.08, y_top - step * 0.43, w, step * 0.86, fc="#fff1bf",
                                  ec="#e2c25a", lw=1.0, r=0.06, anchor="ll", z=1.6))
        self.bar.p0["alpha"] = 0.0
        self.lines = [scene.add(Text(x, y_top - i * step, s_, size=size, ha="left", mono=True,
                                     color="#9aa1aa", z=2.2)) for i, s_ in enumerate(lines)]
        self._cur: Optional[int] = None
        self._off = 0

    def show(self, t: float, stagger: float = 0.1) -> "_Recipe":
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
        @brief Делает текущей строку i (предыдущая — выполненная).
        @param t Момент.
        @param i Номер строки.
        @return self.
        """
        y = self.y_top - (i - self._off) * self.step - self.step * 0.43
        if self._cur is None:
            self.bar.set(t, y=y)
            self.bar.to(t, 0.35, alpha=1.0)
        else:
            self.bar.move(t, 0.45, y=y)
            self.lines[self._cur].to(t, 0.3, color=INK)
        self.lines[i].to(t, 0.3, color=INK)
        self._cur = i
        return self

    def drop(self, t: float, n: int, dur: float = 0.6) -> "_Recipe":
        """!
        @brief Убирает уже пройденные первые строки и поднимает остальные.
        @details Строки с номерами меньше n гаснут, оставшиеся (и плашка
        подсветки) плавно сдвигаются вверх — в кадре меньше текста.
        @param t Начало.
        @param n Сколько первых строк убрать (всего, считая убранные раньше).
        @param dur Длительность сдвига.
        @return self.
        """
        for ln in self.lines[self._off:n]:
            ln.hide(t, dur * 0.6)
        for i in range(n, len(self.lines)):
            self.lines[i].move(t, dur, y=self.y_top - (i - n) * self.step)
        if self._cur is not None and self._cur >= n:
            self.bar.move(t, dur, y=self.y_top - (self._cur - n) * self.step - self.step * 0.43)
        self._off = n
        return self


# ----------------------------------------------------------------------------
# C5. Рабочий поток: данные для исследования
# ----------------------------------------------------------------------------

class WorkerData(Scene):
    """!
    @brief Что делает рабочий поток до самого исследования.

    @details ResearchModel._work(): загрузка валидации один раз
    (UjiDataLoader.load → UjiDataset, запоминается в model._val),
    ExperimentRunner(train, val, cfg, log). ExperimentRunner.run(): проверка
    столбцов WAP, wap_matrix(), labels() = BUILDINGID*10 + FLOOR,
    np.unique → 13 классов, первые строки отчёта, RssiNormalizer.unit()
    для обеих таблиц и ApSelectionStudy(norm, log).run(…).
    """
    chapter = CHAPTER
    title = "Рабочий поток: данные для исследования"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        add = self.add
        n_cls = len(ex.classes_lab)
        rec = _Recipe(self, 0.45, 7.45, 6.75, [
            "ResearchModel._work():",
            "  if self._val is None:",
            "    self._val = self.loader.load(self.val_path)",
            "  runner = ExperimentRunner(train, _val, cfg, log)",
            "ExperimentRunner.run():",
            "  train.wap_cols != val.wap_cols → ValueError",
            "  xtr_raw, ytr = train.wap_matrix(), train.labels()",
            "  xva_raw, yva = val.wap_matrix(), val.labels()",
            "  classes = np.unique(ytr)",
            "  self.log(…)   # строки отчёта → очередь",
            "  xtr_scaled, xva_scaled = norm.unit(…), norm.unit(…)",
            "  ApSelectionStudy(norm, self.log).run(…)"])
        rm = add(Box(8.85, 7.3, 2.5, 0.7, "ResearchModel", sub="_val = None", kind="model",
                     size=11))
        runner = add(Box(13.4, 7.3, 4.2, 0.7, "ExperimentRunner", sub="research.py", kind="lib",
                         size=11))
        t = 0.3
        self.say(t, 4.8, "Что делает повар на кухне? Пройдём по его рецепту: сначала "
                         "ResearchModel._work(), потом ExperimentRunner.run().")
        rec.show(t + 0.3, 0.12)
        rm.show(t + 1.6, 0.5)

        # --- A. валидация загружается один раз
        loader = add(Box(8.85, 5.6, 2.5, 0.7, "UjiDataLoader", sub="data.py · load()", kind="lib",
                         size=11))
        vfile = add(Box(13.4, 5.6, 3.6, 0.7, ex.val_file, sub=f"{ex.n_val} строк",
                        kind="data", size=11))
        again = add(Text(11.5, 4.15, "при следующем «Запустить»: _val уже есть → загрузки нет",
                         size=9.5, color=MUTED))
        t = 5.0
        self.code(t, 14.8, "models.py · _work() · UjiDataLoader.load()")
        self.say(t, 10.6, "Валидационную таблицу читают только один раз. UjiDataLoader ищет файл "
                          "(регистр букв не важен), читает CSV и отдаёт UjiDataset.")
        rec.go(t, 1)
        rec.go(t + 1.2, 2)
        rm.lit(t, t + 1.4)
        loader.show(t + 0.8, 0.4)
        vfile.show(t + 0.8, 0.4)
        _send(self, [(8.85, 6.95), (8.85, 5.95)], t + 1.2, f'"{config.VAL_CSV_PATH}"', dur=0.7,
              keep=0.3, size=9)
        loader.lit(t + 2.0, t + 5.4)
        _send(self, [(9.6, 5.25), (9.6, 4.75), (13.4, 4.75), (13.4, 5.25)],
              t + 2.3, "resolve(path) → read_csv", dur=1.3, keep=0.3, trim=(0.95, 0.35), size=9)
        vfile.lit(t + 3.5, t + 4.6)
        _send(self, [(9.85, 5.95), (9.85, 6.95)], t + 4.4, f"UjiDataset · {ex.n_val} строк",
              dur=0.7, keep=0.3, size=9)

        t = 10.8
        self.say(t, 14.8, "Готовая таблица запоминается в model._val. При следующем запуске "
                          "загрузка пропускается — таблица уже в памяти.")
        rm.sub.change(t + 0.2, f"_val = {ex.n_val} строк")
        rm.lit(t + 0.2, t + 2.0)
        again.show(t + 1.2, 0.5)

        # --- B. ExperimentRunner
        t = 15.0
        self.code(t, 19.8, "research.py · ExperimentRunner.__init__()")
        self.say(t, 19.8, "Потом создаётся ExperimentRunner: ему дают обе таблицы, параметры cfg "
                          "и функцию log — она кладёт каждую строку отчёта в очередь.")
        rec.go(t, 3)
        for a in (loader, vfile, again):
            a.hide(t, 0.4)
        runner.show(t + 0.3, 0.5)
        for k, name in enumerate(("train", "_val", "cfg", "log")):
            _send(self, [(10.1, 7.3), (11.3, 7.3)], t + 0.8 + 0.6 * k, name, dur=0.45, keep=0.1,
                  trim=(0.35, 0.35), size=9, head=0.12)
        runner.sub.change(t + 3.4, 'log = lambda line: q.put(("log", line))')
        runner.lit(t + 3.2, t + 4.6)

        # --- C. проверка столбцов
        wc = ex.train.wap_cols
        vc = ex.val.wap_cols
        same = list(wc) == list(vc)
        c_tr = add(Text(7.6, 6.2, f"train.wap_cols: [{wc[0]}, {wc[1]}, …, {wc[-1]}]  ({len(wc)})",
                        size=10, mono=True, ha="left"))
        c_va = add(Text(7.6, 5.75, f"val.wap_cols:   [{vc[0]}, {vc[1]}, …, {vc[-1]}]  ({len(vc)})",
                        size=10, mono=True, ha="left"))
        c_ok = add(Text(7.6, 5.2, "✓ состав и порядок совпадают" if same else
                        "× не совпадают → ValueError", size=11, weight="bold", ha="left",
                        color=PALETTE["model"][1] if same else PALETTE["math"][1]))
        c_no = add(Text(7.6, 4.75, "иначе ValueError: «… Сравнение невозможно.» — и окно "
                                   "покажет ошибку", size=9.5, ha="left", color=MUTED))
        t = 20.0
        self.code(t, 31.0, "research.py · ExperimentRunner.run()")
        self.say(t, 24.8, "run() сначала проверяет, что столбцы WAP в двух файлах одинаковые и "
                          "идут в том же порядке. Иначе сравнивать нельзя — будет ошибка.")
        rec.go(t, 4)
        rec.go(t + 0.8, 5)
        runner.sub.change(t + 0.2, "run()")
        runner.lit(t, t + 30.0)
        c_tr.type_on(t + 0.9, 1.0)
        c_va.type_on(t + 1.6, 1.0)
        c_ok.show(t + 2.8, 0.4)
        c_no.show(t + 3.4, 0.4)

        # --- D. матрицы и метки
        t = 25.0
        for a in (c_tr, c_va, c_ok, c_no):
            a.hide(t, 0.4)
        m_tr = add(Box(8.95, 6.1, 2.9, 0.7, "xtr_raw", sub=f"{ex.n_train} x {ex.n_wap}",
                       kind="data", size=11, mono=True))
        m_va = add(Box(8.95, 5.1, 2.9, 0.7, "xva_raw", sub=f"{ex.n_val} x {ex.n_wap}",
                       kind="data", size=11, mono=True))
        lab_f = add(Text(13.05, 6.6, "метка = BUILDINGID · 10 + FLOOR", size=10, mono=True))
        rows = [[str(r), str(b), str(f), "?"] for r, b, f, _ in ex.label_examples]
        tab = _FastTable(self, 10.6, 6.3, [1.0, 1.45, 0.95, 1.5], rows,
                         ["строка", "BUILDINGID", "FLOOR", "метка"], row_h=0.42, size=10)
        self.say(t, 30.8, f"Из таблиц берутся матрицы RSSI: {ex.n_train} x {ex.n_wap} и "
                          f"{ex.n_val} x {ex.n_wap}. А номер класса — метка: здание × 10 + этаж.")
        rec.drop(t, 4)
        rec.go(t + 0.7, 6)
        m_tr.show(t + 0.6, 0.4)
        rec.go(t + 1.6, 7)
        m_va.show(t + 1.9, 0.4)
        lab_f.show(t + 2.4, 0.4)
        tab.show_row(-1, t + 2.6)
        for k, (_, b, f, lab) in enumerate(ex.label_examples):
            tab.show_row(k, t + 3.0 + 0.5 * k, 0.06)
            tab.set_text(t + 3.5 + 0.5 * k, k, 3, str(lab))
            tab.mark(t + 3.5 + 0.5 * k, k, 3, MARK_FC)

        # --- E. классы
        cl_lab = add(Text(7.6, 3.75, f"classes = np.unique(ytr) → {n_cls} классов", size=10,
                          mono=True, ha="left"))
        slot = min(0.62, 7.9 / max(n_cls, 1))
        chip_row = add(_ChipRow(7.6, 3.2, slot, n_cls, 0.42))
        chips = [chip_row] + [add(Text(7.6 + slot * (i + 0.5), 3.2, str(int(c_)), size=10,
                                       mono=True)) for i, c_ in enumerate(ex.classes_lab)]
        for ch in chips[1:]:
            ch.p0["alpha"] = 0.0
        t = 31.0
        self.code(t, 41.8, "research.py · ExperimentRunner.run()")
        self.say(t, 36.2, f"np.unique собирает все разные метки: их {n_cls}. Это и есть {n_cls} "
                          f"классов — {n_cls} этажей в {len(ex.buildings)} зданиях.")
        rec.go(t, 8)
        cl_lab.show(t + 0.3, 0.4)
        chip_row.reveal(t + 0.8, 0.12 * n_cls)
        for i, ch in enumerate(chips[1:]):
            ch.show(t + 0.8 + 0.12 * i, 0.3)

        # --- F. строки отчёта
        rep = add(Rect(7.5, 1.3, 8.15, 1.3, fc="#ffffff", ec="#b7bec7", lw=1.0, r=0.03,
                       anchor="ll", z=1.2))
        n_chars = int((8.15 - 0.25) / measure("x" * 10, 9, mono=True)[0] * 10)
        rep_lines = []
        for k, line in enumerate([ex.log_lines[1]] + list(ex.log_lines[3:6])):
            s_ = line.strip("\n")
            if len(s_) > n_chars:
                s_ = s_[:n_chars - 1] + "…"
            rep_lines.append(add(Text(7.62, 2.4 - 0.29 * k, s_, size=9, mono=True, ha="left",
                                      z=2.0)))
        t = 36.4
        self.say(t, 41.8, "Первые строки отчёта уходят через log в очередь — именно их мы видели "
                          "в окне. Повар сообщает, что начал готовить.")
        rec.go(t, 9)
        rep.show(t + 0.3, 0.4)
        for k, ln in enumerate(rep_lines):
            ln.type_on(t + 0.6 + 1.0 * k, 0.9)

        # --- G. norm.unit
        t = 42.0
        for a in [m_tr, m_va, lab_f, cl_lab, rep] + chips + rep_lines:
            a.hide(t, 0.4)
        tab.hide_rows(range(-1, len(rows)), t)
        win = list(ex.p_win)
        names = [ex.train.wap_cols[j] for j in win]
        rawv = [int(ex.p_raw[j]) for j in win]
        unit = [float(ex.p_unit[j]) for j in win]
        u_tr = add(Text(7.6, 6.45, f"xtr_scaled = norm.unit(xtr_raw)   # {ex.n_train} x {ex.n_wap}",
                        size=9.5, mono=True, ha="left"))
        u_va = add(Text(7.6, 6.05, f"xva_scaled = norm.unit(xva_raw)   # {ex.n_val} x {ex.n_wap}",
                        size=9.5, mono=True, ha="left"))
        ptab = _FastTable(self, 7.6, 5.55, [1.55] + [0.78] * 8,
                          [["P, дБм"] + [str(v) for v in rawv],
                           ["P в [0, 1]"] + ["0" if v == 0 else f"{v:.4f}" for v in unit]],
                          ["точка P"] + names, row_h=0.42, size=9)
        u_note = add(Text(7.6, 4.05, "длину пока не трогают: её нормируют позже, уже на "
                                     "отобранных WAP", size=9.5, ha="left", color=MUTED))
        self.code(t, 48.6, "data.py · RssiNormalizer.unit()")
        self.say(t, 48.6, "Потом шаг 1 нормировки для обеих таблиц: norm.unit() переводит всё в "
                          "[0, 1], как в сцене про нормировку. Длину вектора здесь не трогают.")
        rec.go(t + 0.2, 10)
        u_tr.type_on(t + 0.6, 0.9)
        u_va.type_on(t + 1.4, 0.9)
        ptab.show_row(-1, t + 2.4, 0.05)
        ptab.show_row(0, t + 2.7, 0.05)
        ptab.show_row(1, t + 3.6, 0.08)
        for c_, v in enumerate(unit):
            if v > 0:
                ptab.mark(t + 4.4, 1, c_ + 1, MARK_FC)
        u_note.show(t + 4.8, 0.4)

        # --- H. ApSelectionStudy
        study = add(Box(11.55, 4.3, 7.9, 0.8, "ApSelectionStudy(norm, log).run(…)",
                        sub="xtr_scaled, ytr, xva_scaled, yva, cfg", kind="lib", size=11.5,
                        sub_size=10))
        t = 48.8
        self.code(t, 55.0, "research.py · ApSelectionStudy.run()")
        self.say(t, 55.0, "И всё это передаётся в ApSelectionStudy.run(): начинается само "
                          "исследование. Его первый шаг — критерий Фишера, о нём следующая сцена.")
        rec.go(t + 0.2, 11)
        ptab.hide_rows(range(-1, 2), t)
        u_note.hide(t, 0.4)
        study.show(t + 0.6, 0.5)
        _send(self, [(11.55, 5.8), (11.55, 4.7)], t + 1.1, "4 массива + cfg", dur=0.6,
              keep=0.4, size=9, trim=(0.1, 0.1))
        study.lit(t + 1.8, t + 5.6)
        self.duration = 55.6



# ----------------------------------------------------------------------------
# C6. Критерий Фишера
# ----------------------------------------------------------------------------

class FisherScores(Scene):
    """!
    @brief Критерий Фишера: какие WAP различают классы, и отбор M лучших.

    @details FisherCriterion.scatter_per_feature(): для каждого WAP j общее
    среднее mu_j, средние по классам mu_cj, межклассовый разброс
    B_j = sum n_c (mu_cj − mu_j)^2 и внутриклассовый W_j = sum (x_ij − mu_cj)^2;
    feature_scores(): F_j = B_j / (W_j + 1e-12). Сильный (ex.fisher_best) и
    слабый (ex.fisher_weak) WAP, затем все 520 значений по убыванию и
    select_columns(scores, M): argsort[::-1][:M] → np.sort.
    """
    chapter = CHAPTER
    title = "Критерий Фишера: какие роутеры различают этажи"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        add = self.add
        best, weak = ex.fisher_best, ex.fisher_weak
        labs = [int(c) for c in ex.classes_lab]
        n_c = len(labs)
        vm = max(float(np.max(best["class_mu"])), float(np.max(weak["class_mu"]))) * 1.15

        def chart(x0: float, d: dict, title: str, mu_left: bool) -> SimpleNamespace:
            """!
            @brief График средних по классам для одного WAP.
            @param x0 Левый край.
            @param d Данные WAP (ex.fisher_best / fisher_weak).
            @param title Заголовок.
            @param mu_left Подпись μ слева.
            @return Акторы графика.
            """
            w, y0, h = 6.6, 3.4, 3.0
            bars = add(_ManyBars(x0, y0, w, h, d["class_mu"], vmax=vm, gap=0.25, z=2.5))
            bars.p0["alpha"] = 1.0
            axis = add(Arrow([(x0, y0), (x0 + w, y0)], color="#7a828c", lw=1.2, head=0))
            ticks = [add(Text(bars.slot_x(i), y0 - 0.22, str(c_), size=9, mono=True,
                              color=MUTED)) for i, c_ in enumerate(labs)]
            cap = add(Text(x0 + w / 2, y0 - 0.52, "метка класса (здание·10 + этаж)", size=9,
                           color=MUTED))
            head = add(Text(x0 + w / 2, 7.4, title, size=12, weight="bold"))
            sub = add(Text(x0 + w / 2, 7.02, "средний RSSI в [0, 1] на каждом этаже: μ_cj",
                           size=9.5, color=MUTED))
            ym = bars.top_y(d["mu"])
            mu_line = add(Arrow([(x0, ym), (x0 + w, ym)], color=FLOW, lw=1.6, head=0,
                                dashed=True, z=2.8))
            mu_lab = add(Text(x0 + 0.08 if mu_left else x0 + w - 0.08, ym + 0.17,
                              f"μ_j = {d['mu']:.4f} (все точки)", size=9.5, color="#9a4f00",
                              ha="left" if mu_left else "right"))
            nums = add(Text(x0 + w / 2, 2.25, f"B = {d['between']:.2f}    W = {d['within']:.2f}"
                                              f"    F = {d['F']:.3f}", size=10.5, mono=True))
            return SimpleNamespace(bars=bars, rest=[axis, cap, head, sub] + ticks, mu=[mu_line,
                                   mu_lab], nums=nums)

        s_ch = chart(0.7, best, f"сильный роутер {best['name']}", False)
        w_ch = chart(8.75, weak, f"слабый роутер {weak['name']}", True)
        for ch in (s_ch, w_ch):
            for a in ch.rest + ch.mu + [ch.nums]:
                a.p0["alpha"] = 0.0
            ch.bars.p0["grow"] = 0.0

        t = 0.3
        self.code(t, 11.4, "math_core.py · feature_scores")
        self.say(t, 5.6, "Хороший роутер громко слышен на одном этаже и тихо на других — по "
                         "нему легко угадать этаж. Критерий Фишера измеряет это одним числом.")
        study = add(Box(3.2, 4.6, 3.6, 0.85, "ApSelectionStudy.run()", sub="research.py",
                        kind="lib", size=11))
        fisher = add(Box(11.2, 4.6, 4.6, 0.85, "FisherCriterion.feature_scores()",
                         sub="math_core.py", kind="math", size=11))
        link = add(Arrow([(5.05, 4.6), (8.85, 4.6)], color="#9aa3ad", lw=1.6, head=0.14))
        tok_x = add(Token(6.4, 5.15, f"xtr_scaled: {ex.n_train} x {ex.n_wap}", size=9.5))
        tok_y = add(Token(6.4, 4.05, f"ytr: {ex.n_train} меток", size=9.5))
        study.show(0.5, 0.4)
        study.lit(0.7, 2.0)
        link.draw(1.2, 0.5)
        fisher.show(1.6, 0.4)
        for k, tok in enumerate((tok_x, tok_y)):
            y = float(tok.p0["y"])
            tok.show(1.9 + 0.3 * k, 0.25)
            tok.along(2.0 + 0.3 * k, 1.4, [(6.4, y), (7.4, y)])
            tok.hide(3.6 + 0.3 * k, 0.3)
        fisher.lit(3.4, 5.4)
        for a in (study, fisher, link):
            a.hide(5.5, 0.35)

        t = 5.8
        self.say(t, 11.4, f"Возьмём сильный роутер {best['name']}. Столбики — его средняя "
                          f"громкость в [0, 1] на каждом из {n_c} этажей-классов.")
        for k, a in enumerate(s_ch.rest):
            a.show(t + 0.2 + 0.03 * k, 0.4)
        s_ch.bars.grow_in(t + 0.8, 1.6)

        # --- формулы на примере сильного WAP
        fx = 8.6
        f_head = add(Text(fx, 7.4, "scatter_per_feature(): для каждого WAP j", size=11,
                          weight="bold", ha="left"))
        f_b = add(Text(fx, 6.6, r"$B_j = \sum_c n_c\,(\mu_{cj} - \mu_j)^2$", size=15, ha="left"))
        f_b_note = add(Text(fx, 6.0, "разброс средних этажей вокруг общего (n_c — точек в классе)",
                            size=9.5, ha="left", color=MUTED))
        f_w = add(Text(fx, 5.25, r"$W_j = \sum_c \sum_{i \in c} (x_{ij} - \mu_{cj})^2$", size=15,
                       ha="left"))
        f_w_note = add(Text(fx, 4.55, "разброс точек внутри своего этажа", size=9.5, ha="left",
                            color=MUTED))
        f_f = add(Text(fx, 3.6, r"$F_j = \dfrac{B_j}{W_j + 10^{-12}}$", size=16, ha="left"))
        v_b = add(Text(15.5, 6.6, f"= {best['between']:.2f}", size=12, mono=True, ha="right",
                       weight="bold"))
        v_w = add(Text(15.5, 5.25, f"= {best['within']:.2f}", size=12, mono=True, ha="right",
                       weight="bold"))
        v_f = add(Text(15.5, 3.6, f"= {best['F']:.3f}", size=13, mono=True, ha="right",
                       weight="bold", color="#9a4f00"))
        formulas = [f_head, f_b, f_b_note, f_w, f_w_note, f_f, v_b, v_w, v_f]

        t = 11.6
        self.code(t, 28.2, "math_core.py · FisherCriterion")
        self.say(t, 17.0, "Пунктир — среднее по всем точкам μ_j. Межклассовый разброс B: "
                          "насколько средние этажей отличаются от общего, с весом n_c — числом "
                          "точек класса.")
        for a in s_ch.mu:
            a.show(t + 0.3, 0.5)
        f_head.show(t + 0.8, 0.4)
        f_b.show(t + 1.3, 0.6)
        f_b_note.show(t + 1.9, 0.4)
        v_b.show(t + 3.4, 0.4)
        t = 17.2
        self.say(t, 22.6, "Внутриклассовый разброс W: насколько точки разбросаны внутри своего "
                          "этажа — сумма квадратов отклонений от среднего своего класса.")
        f_w.show(t + 0.3, 0.6)
        f_w_note.show(t + 0.9, 0.4)
        v_w.show(t + 2.6, 0.4)
        t = 22.8
        self.say(t, 28.2, f"F = B / (W + 1e−12): крошечная добавка спасает от деления на ноль. "
                          f"У {best['name']} F = {best['F']:.3f} — громкий на одном этаже, тихий "
                          "на других.")
        f_f.show(t + 0.3, 0.6)
        v_f.show(t + 1.8, 0.4)
        v_f.pulse(t + 2.4, 0.8)

        # --- слабый WAP рядом
        t = 28.4
        self.say(t, 35.0, f"А слабый роутер {weak['name']} слышен тише и сразу на нескольких "
                          f"этажах. Его F = {weak['F']:.3f} — по нему угадать этаж труднее.")
        for a in formulas:
            a.hide(t, 0.4)
        s_ch.nums.show(t + 0.5, 0.4)
        for k, a in enumerate(w_ch.rest):
            a.show(t + 0.6 + 0.03 * k, 0.4)
        w_ch.bars.grow_in(t + 1.2, 1.4)
        for a in w_ch.mu:
            a.show(t + 2.6, 0.4)
        w_ch.nums.show(t + 3.2, 0.4)
        s_ch.nums.pulse(t + 4.2, 0.7)
        w_ch.nums.pulse(t + 4.6, 0.7)

        # --- все 520 значений
        F = np.asarray(ex.fisher, dtype=float)
        n = F.size
        rank = np.empty(n)
        rank[np.asarray(ex.fisher_rank, dtype=int)] = np.arange(n)
        fmax = float(F.max()) * 1.05 if F.max() > 0 else 1.0
        x0, y0, w, h = 0.8, 2.45, 14.4, 3.2
        allb = add(_ManyBars(x0, y0, w, h, F, vmax=fmax, z=2.5))
        k_sorted = allb.add_frame(F, rank)
        allb.p0["alpha"] = 1.0
        allb.p0["grow"] = 0.0
        m_ = int(ex.demo_m)
        top_mask = rank < m_
        hib = add(_ManyBars(x0, y0, w, h, F, vmax=fmax, mask=top_mask, color=FLOW, z=2.6))
        hib.add_frame(F, rank)
        hib.p0["alpha"] = 0.0
        hib.p0["k"] = float(k_sorted)
        a_axis = add(Arrow([(x0, y0), (x0 + w, y0)], color="#7a828c", lw=1.2, head=0))
        a_title = add(Text(0.8, 7.4, f"F для всех {n} WAP", size=12, weight="bold", ha="left"))
        a_lab = add(Text(5.0, 2.15, f"номер WAP: 1 … {n}", size=9.5, color=MUTED))
        a_log = add(Text(0.8, 6.95, f"Столбцов с ненулевым критерием: {ex.fisher_nonzero} из {n}",
                         size=10, mono=True, ha="left"))
        n_zero = n - int(ex.fisher_nonzero)
        zx0 = allb.slot_x(int(ex.fisher_nonzero)) - 0.5 * w / n
        zero_br = add(Arrow([(zx0, 2.3), (x0 + w, 2.3)], color=MUTED, lw=1.4, head=0))
        zero_lab = add(Text(x0 + w, 2.05, f"{n_zero} WAP с F = 0: постоянные, например нигде "
                                          "не слышны", size=9.5, ha="right", color=MUTED))
        for a in (a_axis, a_title, a_lab, a_log, zero_br, zero_lab):
            a.p0["alpha"] = 0.0

        t = 35.2
        self.code(t, 47.0, "math_core.py · feature_scores")
        self.say(t, 41.0, f"Так F считается для каждого из {n} WAP — сразу для всех столбцов "
                          "матрицы, одним проходом по классам.")
        for ch in (s_ch, w_ch):
            for a in ch.rest + ch.mu + [ch.nums, ch.bars]:
                a.hide(t, 0.5)
        a_axis.show(t + 0.6, 0.4)
        a_title.show(t + 0.6, 0.4)
        a_lab.show(t + 0.6, 0.4)
        allb.grow_in(t + 0.9, 2.0)

        t = 41.2
        self.say(t, 47.0, "Отсортируем по убыванию: слева лучшие роутеры, справа бесполезные. "
                          f"В отчёт идёт строка «Столбцов с ненулевым критерием: "
                          f"{ex.fisher_nonzero} из {n}».")
        allb.to(t + 0.4, 2.2, "inout", k=float(k_sorted))
        a_lab.change(t + 1.0, "WAP по убыванию F", 0.5)
        a_log.type_on(t + 2.8, 1.2)
        if n_zero > 0:
            zero_br.show(t + 3.6, 0.4)
            zero_lab.show(t + 3.6, 0.4)

        # --- select_columns
        cols = [int(c_) for c_ in ex.demo_cols]
        sel_head = add(Text(7.75, 7.4, f"FisherCriterion.select_columns(scores, M = {m_}):",
                            size=10.5, mono=True, ha="left", weight="bold"))
        sel_1 = add(Text(7.75, 7.0, f"order = np.argsort(scores)[::-1][:{m_}]", size=10,
                         mono=True, ha="left"))
        sel_2 = add(Text(7.75, 6.6, "np.sort(order)  → номера столбцов (с нуля):", size=10,
                         mono=True, ha="left"))
        per = max(1, int(7.9 / measure("000, ", 9.5, mono=True)[0]))
        chunks = [", ".join(str(c_) for c_ in cols[i:i + per]) for i in range(0, len(cols), per)]
        list_lines = []
        for k, ch_ in enumerate(chunks):
            pre = "[" if k == 0 else " "
            post = "]" if k == len(chunks) - 1 else ","
            list_lines.append(add(Text(7.75, 6.2 - 0.35 * k, pre + ch_ + post, size=9.5,
                                       mono=True, ha="left", color="#9a4f00")))
        t = 47.2
        self.code(t, 60.2, "math_core.py · select_columns")
        self.say(t, 54.0, f"select_columns(scores, M) берёт M лучших: argsort по возрастанию, "
                          f"[::-1] — разворот, [:M] — первые M. Для M = {m_} это первые {m_} "
                          "столбиков.")
        sel_head.type_on(t + 0.3, 1.0)
        sel_1.type_on(t + 1.5, 1.0)
        hib.show(t + 2.6, 0.5)
        hib.pulse(t + 3.2, 0.6)
        t = 54.2
        self.say(t, 60.2, "Потом номера сортируются по возрастанию — np.sort. Получается набор "
                          "столбцов, одинаковый для всех точек и всех классов.")
        sel_2.type_on(t + 0.2, 1.0)
        f_sorted = np.sort(F)[::-1]
        x_start = allb.slot_x(min(n - 1, m_ + 8))
        y_tok = min(5.2, allb.top_y(float(f_sorted[min(n - 1, m_)])) + 0.35)
        _send(self, [(x_start, y_tok), (7.1, y_tok), (7.1, 6.2), (7.62, 6.2)], t + 0.6, f"номера: {m_}",
              dur=1.0, keep=0.4, size=9.5, trim=(0.1, 0.25))
        for k, ln in enumerate(list_lines):
            ln.type_on(t + 1.8 + 0.8 * k, 0.9)
        t = 60.4
        m_txt = ", ".join(str(m) for m in ex.m_parsed[:2]) + ", …, " + str(ex.m_parsed[-1])
        self.code(t, 66.0, "research.py · ApSelectionStudy")
        self.say(t, 66.0, f"Так отбор делается для каждого M из списка ({m_txt}). При M = {n} "
                          "берутся все столбцы — это «полная матрица» для сравнения.")
        sel_head.pulse(t + 0.6, 0.8)
        self.duration = 66.6


## @brief Сцены модуля по порядку.
SCENES = [PrototypeButton, Normalization, PrototypeMean, ResearchStart, WorkerData, FisherScores]
