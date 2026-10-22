# -*- coding: utf-8 -*-
"""!
@file scenes_start.py
@brief Часть 1 презентации: запуск программы, загрузка таблицы, карта точек и клик по точке.

@details Пять сцен по порядку:
- LaunchScene — python3 main.py → main() → run_gui() → UjiDataLoader → pandas → UjiDataset
  и UjiColumns (роли столбцов);
- AssemblyScene — ViewerModel, MainView и MainController; привязка событий и заполнение
  списков «Этаж» и «Помещение» настоящими значениями;
- SelectScene — MainController.redraw(): маска этажа и случайная выборка 300 точек;
- ColorScene — FloorPointsPlotter.draw(): координаты, число обнаруженных WAP, цвет точки;
- PickScene — клик по точке: pick_event → picked_row → DetailController → DetailView.

Все показанные числа берутся из self.ex (samples.Examples) или считаются здесь теми же
функциями ujiapp (только быстрые выборки из self.ex.train).
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.ticker import MaxNLocator

from ujiapp import config
from .engine import (Arrow, Box, Cursor, Dot, Dots, Group, HILITE, INK, MUTED, Poly, Rect,
                     Scene, Table, Text, Token, Window, cmap_color, fit_xy, fmt_vec, measure)

## @brief Название части (одинаково у всех сцен модуля).
CHAPTER = "Часть 1. Запуск и карта точек"
## @brief Цвет «живой» стрелки, по которой едут данные.
FLOW = "#e07b00"
## @brief Цвет спокойных соединительных линий.
WIRE = "#9aa3ad"
## @brief Заливка карточек с кодом и пояснениями.
CARD_FC = "#f8f9fb"
## @brief Обводка карточек.
CARD_EC = "#c9cfd8"
## @brief Заливка ячейки «да».
YES_FC = "#cdeccd"
## @brief Заливка ячейки «нет».
NO_FC = "#f6dcdc"
## @brief Заливка подсвеченной ячейки или строки.
MARK_FC = "#ffe8a3"
## @brief Цвет точек, вытянутых в «лотерее».
PICK_FC = "#f08c00"
## @brief Заголовок главного окна программы (как в MainView).
MAIN_TITLE = "UJIndoorLoc — просмотр точек по помещениям"
## @brief Цвета ролей столбцов UjiColumns в шапке таблицы.
ROLE_FC = {"wap": "#f6d9ab", "lon": "#cdeccd", "lat": "#cdeccd", "floor": "#d0e1fb",
           "bld": "#b9cff4", "space": "#d2efe9", "relpos": "#d2efe9"}


# ----------------------------------------------------------------------------
# Общие помощники
# ----------------------------------------------------------------------------

def _trim_path(pts: Sequence[Tuple[float, float]], tail: float) -> List[Tuple[float, float]]:
    """!
    @brief Ломаная без последних tail единиц длины (посылка останавливается раньше конца).
    @param pts Точки пути.
    @param tail Сколько отрезать от конца, единицы.
    @return Новые точки пути.
    """
    out = [tuple(p) for p in pts]
    left = float(tail)
    while left > 1e-9 and len(out) >= 2:
        (x0, y0), (x1, y1) = out[-2], out[-1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg > left:
            u = (seg - left) / seg
            out[-1] = (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)
            break
        out.pop()
        left -= seg
    return out


def _fly(scene: Scene, pts: Sequence[Tuple[float, float]], text: str, t: float,
         dur: float = 1.0, size: float = 10.0, curve: float = 0.0, keep: float = 0.6,
         stay: bool = False, color: str = FLOW, lw: float = 2.2,
         tail: float = 0.0, below: Optional[float] = None) -> Tuple[Arrow, Token]:
    """!
    @brief «Посылка» с данными, которая едет по прорисовывающейся стрелке.
    @param scene Сцена.
    @param pts Точки пути (две и более).
    @param text Текст посылки.
    @param t Момент старта, с.
    @param dur Время в пути, с.
    @param size Кегль посылки.
    @param curve Изгиб дуги (для двух точек).
    @param keep Сколько стрелка видна после прибытия, с.
    @param stay True — посылка остаётся у получателя (не гаснет).
    @param color Цвет стрелки.
    @param lw Толщина стрелки.
    @param tail Посылка останавливается за столько единиц до конца стрелки (чтобы не
           закрывать надписи получателя).
    @param below Если задано — посылка едет только по той части стрелки, что ниже этого
           уровня (у дуги под плашками — не заезжает на их подписи ни на старте, ни на финише).
    @return (стрелка, посылка).
    """
    arr = scene.add(Arrow(pts, color=color, lw=lw, curve=curve, head=0.17, z=7))
    arr.draw(t, 0.45)
    path = arr.points()
    if below is not None:
        low = [p for p in path if p[1] <= below]
        if len(low) >= 2:
            path = low
    if tail > 0:
        path = _trim_path(path, tail)
    tok = scene.add(Token(path[0][0], path[0][1], text, size=size, z=8))
    tok.label.allow_overlap = True
    tok.show(t, 0.25)
    tok.along(t + 0.15, dur, path)
    end = t + 0.15 + dur
    if not stay:
        tok.hide(end, 0.3)
    arr.hide(end + keep, 0.4)
    return arr, tok


def _fly_arc(scene: Scene, x1: float, x2: float, y: float, text: str, t: float,
             dip: float = 0.3, **kw) -> Tuple[Arrow, Token]:
    """!
    @brief Посылка по дуге под рядом плашек: от нижнего края одной к нижнему краю другой.
    @param scene Сцена.
    @param x1 Центр плашки-отправителя по x.
    @param x2 Центр плашки-получателя по x.
    @param y Уровень нижних краёв плашек.
    @param text Текст посылки.
    @param t Момент старта.
    @param dip Насколько дуга провисает вниз.
    @param kw Прочие параметры _fly(); below по умолчанию y − 0.2 — посылка едет по
           провисшей части дуги и не закрывает подписи плашек.
    @return (стрелка, посылка).
    """
    curve = -2.0 * dip / (x2 - x1)
    kw.setdefault("below", y - 0.2)
    return _fly(scene, [(x1, y), (x2, y)], text, t, curve=curve, **kw)


def _card(scene: Scene, x: float, y: float, lines: Sequence[str], size: float = 9.5,
          pitch: float = 0.36, width: Optional[float] = None, mono: bool = True,
          z: float = 2.0) -> Tuple[Group, List[Text], float, float]:
    """!
    @brief Карточка со строками текста (кусок кода или пояснение).
    @param scene Сцена.
    @param x Левый край.
    @param y Верхний край.
    @param lines Строки.
    @param size Кегль.
    @param pitch Шаг строк.
    @param width Ширина (None — по самой длинной строке).
    @param mono Моноширинный шрифт.
    @param z Порядок наложения.
    @return (группа, надписи строк, ширина, высота).
    """
    g = scene.add(Group(x, y, z=z))
    w = width or max(measure(s, size, mono=mono)[0] for s in lines) + 0.32
    h = len(lines) * pitch + 0.16
    g.add(Rect(0, 0, w, h, fc=CARD_FC, ec=CARD_EC, lw=1.0, r=0.08, anchor="tl", z=z))
    texts = [g.add(Text(0.16, -0.08 - pitch * (i + 0.5), s, size=size, mono=mono, ha="left",
                        z=z + 0.5)) for i, s in enumerate(lines)]
    return g, texts, w, h


def _line_bar(card: Group, width: float, pitch: float = 0.36) -> Rect:
    """!
    @brief Подсветка текущей строки в карточке с кодом (двигается по строкам).
    @param card Группа карточки.
    @param width Ширина карточки.
    @param pitch Шаг строк.
    @return Прямоугольник подсветки (anchor 'tl').
    """
    return card.add(Rect(0.05, -0.08, width - 0.1, pitch, fc=MARK_FC, ec="none", r=0.04,
                         anchor="tl", z=2.2))


def _bar_to(bar: Rect, t: float, first: int, count: int = 1, pitch: float = 0.36) -> None:
    """!
    @brief Переводит подсветку на строки first..first+count-1.
    @param bar Прямоугольник подсветки.
    @param t Момент.
    @param first Первая строка.
    @param count Сколько строк.
    @param pitch Шаг строк.
    """
    bar.to(t, 0.45, y=-0.08 - pitch * first, h=pitch * count)


def _dropdown(scene: Scene, x: float, y_top: float, items: Sequence[str], t0: float,
              t1: float, selected: int = 0, min_w: float = 0.7, size: float = 9.5) -> Group:
    """!
    @brief Раскрытый выпадающий список под полем (как у ttk.Combobox).
    @param scene Сцена.
    @param x Центр по x.
    @param y_top Верхний край.
    @param items Пункты.
    @param t0 Момент раскрытия.
    @param t1 Момент сворачивания.
    @param selected Выбранный пункт.
    @param min_w Минимальная ширина.
    @param size Кегль.
    @return Группа списка.
    """
    w = max(min_w, max(measure(s, size, mono=True)[0] for s in items) + 0.3)
    step = 0.27
    g = scene.add(Group(x, y_top, z=12))
    g.add(Rect(0, -step * len(items) / 2 - 0.03, w, step * len(items) + 0.06, fc="#ffffff",
               ec="#8a929c", lw=1.0, r=0.03, z=12))
    for i, s in enumerate(items):
        yc = -step * (i + 0.5) - 0.03
        if i == selected:
            g.add(Rect(0, yc, w - 0.08, step - 0.02, fc="#cfe3ff", ec="none", r=0.02, z=12.1))
        g.add(Text(-w / 2 + 0.12, yc, s, size=size, mono=True, ha="left", z=12.3))
    g.show(t0, 0.3)
    g.hide(t1, 0.3)
    return g


def _main_window(scene: Scene, ex, cx: float, cy: float, w: float, h: float,
                 filled: bool) -> Dict[str, object]:
    """!
    @brief Макет главного окна MainView: панель Здание/Этаж/Помещение/Точек и кнопки.
    @param scene Сцена.
    @param ex Examples.
    @param cx Центр окна.
    @param cy Центр окна.
    @param w Ширина.
    @param h Высота.
    @param filled True — списки уже заполнены (этаж, «(все)»), есть строка информации.
    @return Словарь: окно, виджеты и их центры (ключи *_xy — в координатах кадра).
    """
    size = 9.5
    win = scene.add(Window(cx, cy, w, h, MAIN_TITLE, size=10))
    ry = h / 2 - Window.BAR - 0.31
    ui: Dict[str, object] = {"win": win, "ry": ry}
    x = -w / 2 + 0.18

    def put_label(s: str) -> None:
        nonlocal x
        win.label(s, x, ry, size=size)
        x += measure(s, size)[0] + 0.07

    def put_box(key: str, value: str, bw: float, combo: bool = True) -> None:
        nonlocal x
        if combo:
            b = win.combo(value, x + bw / 2, ry, w=bw, h=0.34, size=size)
        else:
            b = win.add(Box(x + bw / 2, ry, bw, 0.34, value, kind="plain", size=size,
                            weight="normal", fc="#ffffff", ec="#a9afb7", lw=1.0, r=0.06,
                            z=win.z + 0.3))
        ui[key] = b
        ui[key + "_xy"] = (cx + x + bw / 2, cy + ry)
        ui[key + "_w"] = bw
        x += bw + 0.2

    def put_button(key: str, text: str) -> None:
        nonlocal x
        bw = measure(text, size)[0] + 0.3
        ui[key] = win.button(text, x + bw / 2, ry, w=bw, h=0.34, size=size)
        ui[key + "_xy"] = (cx + x + bw / 2, cy + ry)
        x += bw + 0.12

    put_label("Здание:")
    put_box("bld", str(ex.buildings[0]), 0.72)
    put_label("Этаж:")
    put_box("floor", str(ex.floors_b0[0]) if filled else "", 0.72)
    put_label("Помещение:")
    put_box("space", config.ALL if filled else "", 1.05)
    put_label("Точек:")
    put_box("npts", str(config.POINTS_PER_VIEW), 0.75, combo=False)
    x += 0.08
    put_button("refresh", "Обновить")
    put_button("heat", "Heatmap класса")
    put_button("proto", "Эталон класса")
    put_button("research", "Исследование…")
    info = ex.info0 if filled else ""
    # Прижата вправо, но выровнена влево: так type_on() печатает слева направо, не сдвигая строку.
    ui["info"] = win.label(info, w / 2 - 0.2 - measure(info, 9)[0], ry - 0.4, size=9,
                           ha="left")
    ui["info_y"] = cy + ry - 0.4
    return ui


def _floor_map(scene: Scene, ex, cx: float, cy: float) -> Dict[str, object]:
    """!
    @brief Рисунок карты этажа, как его строит FloorPointsPlotter.draw().
    @details Оси с сеткой, 300 точек (координаты — fit_xy с сохранением пропорций,
    как ax.set_aspect('equal')), цвет — число обнаруженных WAP по viridis (шкала от
    минимума до максимума, как у scatter), цветовая шкала «Обнаружено WAP в точке»,
    заголовок и подписи осей. Всё лежит в одной группе с центром (cx, cy).
    @param scene Сцена.
    @param ex Examples.
    @param cx Центр рисунка.
    @param cy Центр рисунка.
    @return Словарь частей: group, axes, grid, dots, cbar (список), ticks, cb_label,
            title, xlabel, ylabel, xs, ys (координаты точек в группе), vmin, vmax.
    """
    aw, ah = 5.0, 4.1
    g = scene.add(Group(cx, cy, z=2.0))
    axes = g.add(Rect(0, 0, aw, ah, fc="#ffffff", ec="#8a929c", lw=1.0, r=0.0, z=2.0))
    grid = []
    for k in (1, 2, 3):
        gx = -aw / 2 + aw * k / 4
        gy = -ah / 2 + ah * k / 4
        grid.append(g.add(Arrow([(gx, -ah / 2), (gx, ah / 2)], color="#e6e9ed", lw=0.8,
                                head=0, z=2.05)))
        grid.append(g.add(Arrow([(-aw / 2, gy), (aw / 2, gy)], color="#e6e9ed", lw=0.8,
                                head=0, z=2.05)))
    xs, ys = fit_xy(ex.shown_x, ex.shown_y, -aw / 2, -ah / 2, aw, ah, equal=True, pad=0.06)
    counts = np.asarray(ex.shown_counts, dtype=float)
    vmin, vmax = float(counts.min()), float(counts.max())
    dots = g.add(Dots(xs, ys, values=counts, cmap="viridis", size=26, lw=0.3, z=3.0))
    cbar = []
    nseg = 40
    for k in range(nseg):
        u = (k + 0.5) / nseg
        cbar.append(g.add(Rect(2.8, -ah / 2 + ah * k / nseg, 0.2, ah / nseg + 0.004,
                               fc=cmap_color(u), ec="none", r=0.0, anchor="ll", z=2.1)))
    cbar.append(g.add(Rect(2.9, 0, 0.2, ah, fc="none", ec="#8a929c", lw=0.8, r=0.0, z=2.15)))
    ticks = []
    for v in MaxNLocator(nbins=5, integer=True).tick_values(vmin, vmax):
        if vmin - 1e-9 <= v <= vmax + 1e-9 and vmax > vmin:
            yy = -ah / 2 + ah * (v - vmin) / (vmax - vmin)
            ticks.append(g.add(Text(3.08, yy, f"{int(round(v))}", size=9, ha="left", z=4)))
    cb_label = g.add(Text(3.55, 0, "Обнаружено WAP в точке", size=9.5, rot=90.0, z=4))
    title = g.add(Text(0, ah / 2 + 0.24, ex.title0, size=11, z=4))
    xlabel = g.add(Text(0, -ah / 2 - 0.25, "LONGITUDE (UTM, м)", size=9.5, z=4))
    ylabel = g.add(Text(-aw / 2 - 0.25, 0, "LATITUDE (UTM, м)", size=9.5, rot=90.0, z=4))
    return {"group": g, "axes": axes, "grid": grid, "dots": dots, "cbar": cbar,
            "ticks": ticks, "cb_label": cb_label, "title": title, "xlabel": xlabel,
            "ylabel": ylabel, "xs": xs, "ys": ys, "vmin": vmin, "vmax": vmax,
            "cx": cx, "cy": cy}


def _fmt_meta(v) -> str:
    """!
    @brief Значение метаданного так, как его выводит DetailView (str()).
    @param v Значение из DetailController.meta_of().
    @return Строка.
    """
    return str(v)


def _plural(n: int, one: str, few: str, many: str) -> str:
    """!
    @brief Русское склонение слова после числа.
    @param n Число.
    @param one Форма для 1 (роутер).
    @param few Форма для 2–4 (роутера).
    @param many Форма для 5–20 (роутеров).
    @return Подходящая форма.
    """
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


# ----------------------------------------------------------------------------
# Сцена 1. Запуск
# ----------------------------------------------------------------------------

class LaunchScene(Scene):
    """!
    @brief Запуск: python3 main.py → main() → run_gui() → UjiDataLoader → UjiDataset.

    @details Показывает разбор аргументов (флага --cli нет, путь из config.CSV_PATH),
    поиск файла resolve() (текущая папка, затем папка программы, без учёта регистра),
    чтение pandas.read_csv, кусок настоящей таблицы с пояснениями для ребёнка и
    раздачу ролей столбцам в UjiColumns.detect().
    """
    chapter = CHAPTER
    title = "Запуск: python3 main.py"

    def _table_spec(self, exclude: Sequence[int] = ()) -> Tuple[
            List[str], List[List[str]], List[float], List[Optional[str]], Dict[int, int]]:
        """!
        @brief Кусок настоящей таблицы: первые 3 строки, несколько WAP и мета-столбцы.
        @details WAP-столбцы: первый, самый сильный сигнал каждой из трёх строк и
        последний; между несоседними — столбец «…». Если кусок не помещается в кадр,
        лишние WAP-столбцы убираются (сильнейший WAP последней строки остаётся — на него
        указывает пояснение). Мета-столбцы — те, которым UjiColumns даёт роль;
        остальные (USERID, PHONEID, TIMESTAMP) — общий «…».
        @param exclude Номера WAP, которые не показывать.
        @return (шапка, строки, ширины, роли, {номер WAP: номер столбца таблицы}).
        """
        ds = self.ex.train
        c = ds.cols
        nd = config.NOT_DETECTED
        n_show = min(3, len(ds))
        raw = ds.df[ds.wap_cols].iloc[:n_show].to_numpy()
        nw = len(ds.wap_cols)
        strongest = []
        for r in range(n_show):
            det = np.where(raw[r] != nd)[0]
            strongest.append(int(det[np.argmax(raw[r][det])]) if det.size else None)
        picks = sorted(({0, nw - 1} | {j for j in strongest if j is not None}) - set(exclude))
        header: List[str] = [""]
        roles: List[Optional[str]] = [None]
        cols: List[List[str]] = [[str(i) for i in range(n_show)]]
        wap_pos: Dict[int, int] = {}
        prev = None
        for j in picks:
            if prev is not None and j - prev > 1:
                header.append("…")
                roles.append("wap")
                cols.append(["…"] * n_show)
            wap_pos[j] = len(header)
            header.append(ds.wap_cols[j])
            roles.append("wap")
            cols.append([str(int(raw[r, j])) for r in range(n_show)])
            prev = j
        meta = [("lon", c.lon), ("lat", c.lat), ("floor", c.floor), ("bld", c.bld),
                ("space", c.space), ("relpos", c.relpos)]
        for role, name in meta:
            if name is None:
                continue
            vals = ds.df[name].iloc[:n_show].to_numpy()
            if role in ("lon", "lat"):
                txt = [f"{float(v):.2f}" for v in vals]
            else:
                txt = [str(int(v)) for v in vals]
            header.append(name)
            roles.append(role)
            cols.append(txt)
        used = set(ds.wap_cols) | {n for _r, n in meta if n is not None}
        if any(h not in used for h in ds.df.columns):
            header.append("…")
            roles.append(None)
            cols.append(["…"] * n_show)
        widths = []
        for k, hd in enumerate(header):
            wv = max(measure(s, 9.5, mono=True)[0] for s in cols[k])
            wh = measure(hd, 9.5, weight="bold")[0] if hd else 0.0
            widths.append(max(0.22, wv, wh) + 0.18)
        if sum(widths) > 15.2 and len(wap_pos) > 3:
            keep = {0, nw - 1, strongest[-1]}
            drop = [j for j in sorted(wap_pos) if j not in keep][:len(wap_pos) - 3]
            return self._table_spec(tuple(exclude) + tuple(drop))
        rows = [[cols[k][r] for k in range(len(header))] for r in range(n_show)]
        return header, rows, widths, roles, wap_pos

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены запуска.
        """
        ex = self.ex
        ds = ex.train
        n_rows, n_cols = ds.shape
        path = config.CSV_PATH
        Y, YE = 7.3, 6.99

        term = self.add(Box(1.42, Y, 2.3, 0.62, "$ python3 main.py", kind="plain",
                            fc="#1f2933", ec="#1f2933", color="#f5f7fa", mono=True,
                            weight="normal", size=11))
        b_main = self.add(Box(3.95, Y, 2.0, 0.62, "main()", sub="main.py", kind="plain",
                              size=11.5, sub_size=9))
        b_gui = self.add(Box(6.42, Y, 2.3, 0.62, "run_gui(path)", sub="main.py",
                             kind="plain", size=11.5, sub_size=9))
        b_load = self.add(Box(9.03, Y, 2.5, 0.62, "UjiDataLoader", sub="data.py · load()",
                              kind="lib", size=11.5, sub_size=9))
        b_csv = self.add(Box(11.72, Y, 2.3, 0.62, "pd.read_csv()", sub="pandas",
                             kind="data", size=11.5, sub_size=9))
        b_ds = self.add(Box(14.38, Y, 2.5, 0.62, "UjiDataset", sub="data.py", kind="lib",
                            size=11.5, sub_size=9))

        # --- 1. команда в терминале
        t = 0.3
        self.say(t, 4.2, "Всё начинается с команды в терминале: python3 main.py. Python "
                         "открывает файл main.py и вызывает в нём функцию main().")
        self.code(t, 8.6, "main.py · main()")
        term.show(t, 0.4)
        term.label.type_on(t + 0.3, 1.1)
        b_main.show(1.9, 0.5)
        term.lit(1.6, 2.4)
        b_main.lit(2.3, 8.4)

        # --- 2. аргументы и config.py
        t = 4.4
        self.say(t, 8.6, "main() разбирает аргументы. Флага --cli нет — значит, нужен не "
                         "консольный режим, а окно. Путь к таблице не задан — берём его из "
                         "config.py.")
        cfg = self.add(Box(3.95, 5.85, 4.6, 0.62, "config.py", sub=f"CSV_PATH = '{path}'",
                           kind="plain", size=11, sub_size=9.5))
        cfg.show(t + 0.2)
        args = self.add(Table(0.45, 4.7, [1.3, 4.25],
                              [["--cli", "не указан → False"],
                               ["--train", "не указан → config.CSV_PATH"]],
                              header=["аргумент", "что получилось"], row_h=0.44, size=10.5))
        args.show_rows(t + 0.7, step=0.35)
        _fly(self, [(3.95, 6.17), (3.95, YE)], f"'{path}'", t + 1.6, dur=0.9)
        branch, btexts, bw, _bh = _card(self, 6.55, 4.7, ["if args.cli:",
                                                         "    run_cli(args.train, args.val)",
                                                         "else:",
                                                         "    run_gui(args.train)"],
                                        size=10.5, pitch=0.42)
        bbar = _line_bar(branch, bw, pitch=0.42)
        bbar.set(0, h=0.42 * 2, y=-0.08 - 0.42 * 2)
        branch.show(t + 2.6, 0.5)
        bbar.show(t + 3.3, 0.4)
        bnote = self.add(Text(6.55 + bw + 0.25, 4.7 - 0.08 - 0.42 * 3, "← наш случай: окно",
                              size=10.5, ha="left", color="#7a4a00"))
        bnote.show(t + 3.5, 0.4)

        # --- 3. run_gui и загрузчик
        t = 8.8
        self.say(t, 12.6, f"run_gui() получает путь '{path}' и просит загрузчик "
                          "UjiDataLoader прочитать таблицу.")
        self.code(t, 12.6, "main.py · run_gui() → UjiDataLoader().load(path)")
        b_gui.show(t - 0.2, 0.5)
        _fly_arc(self, 3.95, 6.42, YE, "args.train", t + 0.1, dur=1.0)
        b_gui.lit(t + 1.1, 12.4)
        b_load.show(t + 1.4, 0.5)
        _fly_arc(self, 6.42, 9.03, YE, "load(path)", t + 1.8, dur=1.0)
        for a in (cfg, args, branch, bnote):
            a.hide(12.5, 0.4)

        # --- 4. resolve(): где лежит файл
        t = 12.8
        self.say(t, 17.4, "Загрузчик ищет файл, как библиотекарь книгу: сначала в текущей "
                          "папке, потом в папке программы — там, где лежит main.py.")
        self.say(17.5, 21.4, "Большие и маленькие буквы в имени не важны: TrainingData.csv "
                             "тоже подойдёт. Нашли — получаем настоящий путь real.")
        self.code(t, 21.4, "data.py · UjiDataLoader.resolve(path)")
        b_load.lit(t, 21.2)
        res = self.add(Group(0, 0))
        res.add(Rect(2.6, 6.2, 10.8, 3.95, fc=CARD_FC, ec=CARD_EC, lw=1.0, r=0.1, anchor="tl"))
        res.add(Text(2.85, 5.86, "resolve(path) — где лежит файл?", size=11.5, weight="bold",
                     ha="left"))
        r_lines = [
            res.add(Text(2.85, 5.3, f"1) текущая папка — os.getcwd() + {path}", size=11,
                         ha="left")),
            res.add(Text(2.85, 4.82, f"2) папка программы, где лежит main.py, + {path}",
                         size=11, ha="left")),
            res.add(Text(2.85, 4.22, "В каждой папке: такой файл есть? — берём. Нет — ищем в "
                                     "ней то же имя без учёта регистра", size=11, ha="left")),
            res.add(Text(2.85, 3.76, "(например, TrainingData.csv подойдёт вместо "
                                     "trainingData.csv)", size=10.5, ha="left", color=MUTED)),
        ]
        res.show(t + 0.2, 0.4)
        for k, tx in enumerate(r_lines):
            tx.show(t + 0.8 + 1.1 * k, 0.4)
        real = self.add(Token(8.0, 2.85, f"real = …/data/{ex.train_file}", size=11))
        real.show(18.3, 0.4)
        real.pulse(18.8)
        real.hide(20.2, 0.3)
        _fly_arc(self, 9.03, 11.72, YE, f"…/data/{ex.train_file}", 20.2, dur=1.0)
        res.hide(21.2, 0.4)

        # --- 5. pandas.read_csv: таблица
        t = 21.6
        header, rows, widths, roles, wap_pos = self._table_spec()
        tw = float(sum(widths))
        x0 = 8.0 - tw / 2
        ytop = 5.3
        rh = 0.42
        table = self.add(Table(x0, ytop, widths, rows, header=header, row_h=rh, size=9.5,
                               mono=True, align=["c"] * len(header)))
        table.show_rows(t + 0.4, step=0.3)
        b_csv.show(t - 1.4, 0.5)
        b_csv.lit(t, 25.4)
        dims = self.add(Text(x0 + tw, 5.95, f"DataFrame: {n_rows} строк × {n_cols} столбцов",
                             size=10.5, ha="right", color=MUTED))
        dims.show(t + 1.6, 0.4)
        self.say(t, 25.6, f"pandas.read_csv читает CSV в таблицу DataFrame: {n_rows} строк и "
                          f"{n_cols} столбцов. Вот её первые три строки.")
        self.code(t, 25.6, "data.py · UjiDataLoader.load() → pd.read_csv(real)")

        # --- 6. объяснение для ребёнка
        last = len(rows) - 1
        cx_idx = x0 + widths[0] / 2
        y_bot = ytop - rh * (len(rows) + 1)
        t = 25.8
        self.say(t, 30.0, "Таблица — это тетрадь замеров. Каждая строка — одно место: здесь "
                          "стоял человек с телефоном и записал, что слышно.")
        table.highlight_row(t + 0.2, last, color=MARK_FC)
        a_row = self.add(Text(x0, y_bot - 0.55, f"строка {last} — одно место замера:\nздесь "
                                                 "стоял человек с телефоном", size=10.5,
                              ha="left", color="#7a4a00"))
        ar_row = self.add(Arrow([(cx_idx, y_bot - 0.26), (cx_idx, y_bot - 0.02)], color=FLOW,
                                lw=1.8, head=0.13, z=7))
        a_row.show(t + 0.4, 0.4)
        ar_row.draw(t + 0.4, 0.4)
        a_row.hide(29.9, 0.3)
        ar_row.hide(29.9, 0.3)

        t = 30.2
        self.say(t, 34.4, f"Столбцы WAP001…WAP{len(ds.wap_cols):03d} — это {ex.n_wap} "
                          "роутеров Wi‑Fi в зданиях. В клетке — насколько громко телефон слышал "
                          "этот роутер.")
        wap_cols_idx = [k for k, r in enumerate(roles) if r == "wap"]
        xa = x0 + sum(widths[:wap_cols_idx[0]])
        xb = x0 + sum(widths[:wap_cols_idx[-1] + 1])
        bracket = self.add(Arrow([(xa + 0.04, ytop + 0.06), (xa + 0.04, ytop + 0.2),
                                  (xb - 0.04, ytop + 0.2), (xb - 0.04, ytop + 0.06)],
                                 color=FLOW, lw=1.8, head=0, z=7))
        b_txt = self.add(Text((xa + xb) / 2, ytop + 0.42, f"{ex.n_wap} столбцов WAP = "
                                                          f"{ex.n_wap} роутеров Wi‑Fi",
                              size=10.5, color="#7a4a00"))
        bracket.draw(t + 0.3, 0.6)
        b_txt.show(t + 0.6, 0.4)
        for k in wap_cols_idx:
            table.rect(-1, k).to(t + 0.4, 0.4, fc=MARK_FC)
        bracket.hide(34.3, 0.3)
        b_txt.hide(34.3, 0.3)
        for k in wap_cols_idx:
            table.rect(-1, k).to(34.3, 0.3, fc="#eef1f5")

        t = 34.6
        self.say(t, 39.4, "Громкость меряют в дБм, числа отрицательные: −45 громче, чем −90. "
                          "А 100 — особая метка: «этот роутер не слышно».")
        raw_last = ds.df[ds.wap_cols].iloc[last].to_numpy()
        det_cols = [k for j, k in wap_pos.items() if raw_last[j] != config.NOT_DETECTED]
        nd_cols = [k for j, k in wap_pos.items() if raw_last[j] == config.NOT_DETECTED]
        targets = []
        if det_cols:
            k = max(det_cols, key=lambda kk: int(rows[last][kk]))
            targets.append((k, f"{rows[last][k]} дБм — громкость:\nближе к 0 — громче"))
        if nd_cols:
            k = nd_cols[-1]
            targets.append((k, "100 — особая метка:\n«не слышно»"))
        targets.sort(key=lambda p: p[0])
        for i, (k, txt) in enumerate(targets):
            cxk = x0 + sum(widths[:k]) + widths[k] / 2
            table.rect(last, k).to(t + 0.3 + 0.9 * i, 0.3, fc="#ffc56b")
            if i == 0 and len(targets) > 1:
                ty, ha, tx = y_bot - 1.3, "right", cxk + 0.25
            else:
                ty, ha, tx = y_bot - 0.62, "left", cxk - 0.25
            note = self.add(Text(tx, ty, txt, size=10.5, ha=ha, color="#7a4a00"))
            arr = self.add(Arrow([(cxk, ty + 0.27), (cxk, y_bot - 0.02)], color=FLOW, lw=1.8,
                                 head=0.13, z=7))
            note.show(t + 0.4 + 0.9 * i, 0.4)
            arr.draw(t + 0.4 + 0.9 * i, 0.4)
            note.hide(39.3, 0.3)
            arr.hide(39.3, 0.3)
            table.rect(last, k).to(39.3, 0.3, fc=MARK_FC)
        for k in range(len(header)):
            table.rect(last, k).to(39.6, 0.3, fc="#ffffff")

        # --- 7. UjiDataset: reset_index и роли столбцов
        t = 39.6
        self.say(t, 43.8, "UjiDataset(df, path) сначала нумерует строки заново: 0, 1, 2… "
                          "Номер строки станет «паспортом» точки во всей программе.")
        self.code(t, 43.8, "data.py · UjiDataset.__init__(): df.reset_index(drop=True)")
        b_ds.show(t - 1.4, 0.5)
        _fly_arc(self, 11.72, 14.38, YE, f"df ({n_rows} × {n_cols})", t, dur=1.0)
        b_ds.lit(t + 1.1, 52.8)
        table.highlight_col(t + 1.4, 0, color=MARK_FC)
        for r in range(len(rows)):
            table.text(r, 0).pulse(t + 1.5 + 0.25 * r)
        ridx = self.add(Text(8.0, y_bot - 0.55, f"df.reset_index(drop=True) → строки 0, 1, 2, …, "
                                                f"{n_rows - 1}", size=10.5, mono=True))
        ridx.show(t + 1.6, 0.4)
        ridx.hide(43.7, 0.3)
        table.highlight_col(43.7, 0, color="#ffffff")
        table.rect(-1, 0).to(43.7, 0.3, fc="#eef1f5")

        t = 44.0
        self.say(t, 48.4, "UjiColumns.detect() раздаёт столбцам роли: все WAP… — сигналы, "
                          "LONGITUDE и LATITUDE — координаты x и y, FLOOR — этаж, BUILDINGID — "
                          "здание.")
        self.say(48.6, 53.0, "SPACEID (номер комнаты) и RELATIVEPOSITION (внутри или у двери) — "
                             "необязательные: если их нет, программа всё равно работает.")
        self.code(t, 53.0, "data.py · UjiColumns.detect(columns)")
        order = [("wap",), ("lon", "lat"), ("floor", "bld"), ("space", "relpos")]
        chip_y = ytop + 0.25
        for step, group in enumerate(order):
            tt = t + 0.4 + 1.1 * step if step < 3 else 48.9
            idx = [k for k, r in enumerate(roles) if r in group]
            for k in idx:
                table.rect(-1, k).to(tt, 0.4, fc=ROLE_FC[roles[k]])
            if group == ("wap",):
                chip = self.add(Box((xa + xb) / 2, chip_y, xb - xa - 0.06, 0.3,
                                    f"wap — {ex.n_wap} столбцов", kind="plain",
                                    fc=ROLE_FC["wap"], ec="#c58a2e", size=9.5, weight="normal",
                                    lw=1.0, r=0.06))
                chip.show(tt, 0.4)
                continue
            for k in idx:
                cxk = x0 + sum(widths[:k]) + widths[k] / 2
                chip = self.add(Box(cxk, chip_y, widths[k] - 0.06, 0.3, roles[k], kind="plain",
                                    fc=ROLE_FC[roles[k]], ec="#7d8b99", size=9.5,
                                    weight="normal", mono=True, lw=1.0, r=0.06))
                chip.show(tt, 0.4)
        c = ds.cols
        lines = ["UjiColumns(",
                 f"    wap    = ['{ds.wap_cols[0]}', …, '{ds.wap_cols[-1]}']   "
                 f"({len(ds.wap_cols)} шт.),",
                 f"    lon    = '{c.lon}',   lat = '{c.lat}',",
                 f"    floor  = '{c.floor}',   bld = '{c.bld}',",
                 f"    space  = {c.space!r},   relpos = {c.relpos!r})"]
        res_w = max(measure(s, 9.5, mono=True)[0] for s in lines) + 0.32
        rcard, rtexts, _w, _h = _card(self, 8.0 - res_w / 2, y_bot - 0.3, lines)
        rcard.show(t + 0.3, 0.4)
        line_t = [t + 0.4, t + 0.4, t + 1.5, t + 2.6, 48.9]
        for k, tx in enumerate(rtexts):
            tx.show(line_t[min(k, len(line_t) - 1)], 0.4)

        # --- 8. ds возвращается в run_gui
        t = 53.2
        self.say(t, 57.6, "Готовый набор данных ds возвращается в run_gui(). Из него "
                          "программа соберёт окно — об этом следующая сцена.")
        self.code(t, 57.6, "main.py · run_gui(): ds = UjiDataLoader().load(train_path)")
        _fly(self, [(14.38, YE), (14.38, 6.45), (6.42, 6.45), (6.42, YE)],
             f"ds: {n_rows} строк", t + 0.2, dur=2.0)
        b_gui.lit(t + 2.3, 57.4)
        self.duration = 58.2


# ----------------------------------------------------------------------------
# Сцена 2. Модель, окно и контроллер
# ----------------------------------------------------------------------------

class AssemblyScene(Scene):
    """!
    @brief run_gui(): ViewerModel(ds), MainView(ds.buildings()), MainController(model, view).

    @details Поля модели (зерно 42, лимит 300, здание 0, этаж 0, помещение None),
    макет главного окна, привязка событий к методам контроллера, FloorPointsPlotter и
    заполнение списков: _refresh_floor_list() → ds.floors_of(0) → set_floors();
    _refresh_space_list() → ds.spaces_of(0, 0) → set_spaces(["(все)", …]); затем redraw().
    """
    chapter = CHAPTER
    title = "Модель, окно и контроллер"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сборки главного окна.
        """
        ex = self.ex
        ds = ex.train
        n_rows = len(ds)
        floors = list(ex.floors_b0)
        spaces = list(ex.spaces0)
        b0, f0 = ex.b0, ex.f0
        lim = config.POINTS_PER_VIEW

        ui = _main_window(self, ex, 8.0, 6.625, 15.3, 2.35, filled=False)
        win = ui["win"]
        ph = win.add(Rect(0, -0.62, 15.0, 0.92, fc="#fafbfc", ec="#dde1e6", lw=0.8, r=0.04,
                          z=win.z + 0.2))
        ph_txt = win.label("полотно matplotlib (FigurePanel) — пока пустое", 0, -0.62,
                           size=10, ha="center", color=MUTED)
        win.p0["alpha"] = 0.0

        YB, YT = 4.5, 4.81
        CORR = 5.13
        DY = 1.2
        lift_l = self.add(Group(0.0, DY))
        lift_r = self.add(Group(0.0, DY))
        m_box = lift_l.add(Box(2.435, YB, 4.17, 0.62, "ViewerModel", sub="models.py", kind="model",
                               size=12, sub_size=9))
        c_box = self.add(Box(7.85, YB, 3.4, 0.62, "MainController", sub="main_controller.py",
                             kind="controller", size=12, sub_size=9))
        g_box = lift_r.add(Box(13.4, YB, 3.9, 0.62, "run_gui()", sub="main.py", kind="plain",
                               size=12, sub_size=9))
        p_box = self.add(Box(13.4, 1.62, 3.9, 0.62, "FloorPointsPlotter", sub="points.py",
                             kind="lib", size=12, sub_size=9))

        recipe = ["ds = UjiDataLoader().load(path)", "model = ViewerModel(ds)",
                  "view = MainView(ds.buildings())", "MainController(model, view)",
                  "view.mainloop()"]
        rcard, _rt, rw, _rh = _card(self, 11.45, 4.0, recipe, width=3.9)
        self.root.children.remove(rcard)
        lift_r.add(rcard)
        rbar = _line_bar(rcard, rw)

        mrows = [["ds", f"UjiDataset, {n_rows} строк"], ["rng", f"default_rng({config.RANDOM_SEED})"],
                 ["sample_mode", repr(config.SAMPLE_MODE)], ["points_per_view", str(lim)],
                 ["building", "0"], ["floor", "0"], ["space", "None"]]
        mtab = lift_l.add(Table(0.35, 4.0, [1.72, 2.45], mrows, row_h=0.34, size=9, mono=True,
                                align=["l", "l"]))
        brows = [["выбор «Здание»", "_on_building_change"],
                 ["выбор «Этаж»", "_on_floor_change"],
                 ["выбор «Помещение»", "redraw()"],
                 ["«Обновить»", "redraw()"],
                 ["«Heatmap класса»", "open_heatmap()"],
                 ["«Эталон класса»", "open_prototype()"],
                 ["«Исследование…»", "open_research()"],
                 ["pick_event (клик)", "_on_pick()"]]
        bw1 = max(measure(r[0], 9, mono=True)[0] for r in brows) + 0.2
        bw2 = max(measure(r[1], 9, mono=True)[0] for r in brows) + 0.2
        btab = self.add(Table(7.85 - (bw1 + bw2) / 2, 4.0, [bw1, bw2], brows,
                              header=["событие в окне", "метод контроллера"], row_h=0.31,
                              size=9, mono=True, align=["l", "l"]))

        # --- 1. run_gui
        t = 0.3
        self.say(t, 4.4, "Таблица прочитана — это ds, первая строка рецепта run_gui(). "
                         "Следующие строки собирают программу: память, окно и режиссёра.")
        self.code(t, 4.4, "main.py · run_gui()")
        g_box.show(t, 0.5)
        rcard.show(t + 0.4, 0.5)
        rbar.show(t + 1.0, 0.4)

        # --- 2. ViewerModel
        t = 4.6
        _bar_to(rbar, t, 1)
        self.say(t, 9.0, "ViewerModel — память окна. Она хранит данные ds и то, что выбрано "
                         f"сейчас: здание {b0}, этаж {f0}, помещение None — «все».")
        self.say(9.1, 13.4, f"Ещё в ней генератор случайных чисел с зерном {config.RANDOM_SEED} "
                            f"и лимит {lim} точек. Зерно — как номер лотерейного билета: "
                            "выпадет всегда одинаково.")
        self.code(t, 13.4, "models.py · ViewerModel.__init__(dataset)")
        m_box.show(t + 0.2, 0.5)
        _fly(self, [(13.4, YT + DY), (13.4, CORR + DY), (2.35, CORR + DY), (2.35, YT + DY)], "ds",
             t + 0.4, dur=1.5)
        m_box.lit(t + 2.0, 13.2)
        mtab.show_rows(t + 2.1, step=0.3)
        for r in (4, 5, 6):
            mtab.highlight_row(t + 2.3 + 0.3 * r, r, color=MARK_FC)
            mtab.highlight_row(9.0, r, color="#ffffff")
        for r in (1, 3):
            mtab.highlight_row(9.4 + 0.9 * (r // 2), r, color=MARK_FC)
            mtab.highlight_row(13.3, r, color="#ffffff")

        # --- 3. MainView
        lift_l.move(12.5, 1.0, y=0.0)
        lift_r.move(12.5, 1.0, y=0.0)
        t = 13.6
        _bar_to(rbar, t, 2)
        self.say(t, 18.0, "MainView строит окно: списки «Здание», «Этаж», «Помещение», поле "
                          f"«Точек: {lim}» и четыре кнопки. Зданий в данных "
                          f"{len(ex.buildings)}: {', '.join(str(b) for b in ex.buildings)}.")
        self.say(18.1, 21.6, f"Выбрано первое здание — {ex.buildings[0]}. Списки этажей и "
                             "помещений пока пустые, картинки ещё нет.")
        self.code(t, 21.6, "views/main_view.py · MainView.__init__(buildings)")
        win.show(t + 0.2, 0.6)
        bx, by = ui["bld_xy"]
        _fly(self, [(13.4, YT), (13.4, CORR), (bx, CORR), (bx, by - 0.2)],
             f"ds.buildings() = {fmt_vec(ex.buildings)}", t + 0.9, dur=1.6, tail=0.35)
        _dropdown(self, bx, by - 0.19, [str(b) for b in ex.buildings], t + 2.7, t + 4.6,
                  min_w=ui["bld_w"])
        ui["bld"].pulse(t + 4.7)

        # --- 4. MainController и FloorPointsPlotter
        t = 21.8
        _bar_to(rbar, t, 3)
        self.say(t, 26.2, "MainController — режиссёр: ему отдают модель и окно. Первым делом "
                          "он нанимает художника точек — FloorPointsPlotter.")
        self.code(t, 26.2, "main_controller.py · MainController.__init__(model, view)")
        c_box.show(t + 0.2, 0.5)
        _fly(self, [(11.45, YB), (9.55, YB)], "(model, view)", t + 0.5, dur=0.9)
        c_box.lit(t + 1.5, 59.0)
        p_box.show(t + 2.2, 0.5)
        _fly(self, [(9.55, 4.3), (10.95, 4.3), (10.95, 1.62), (11.45, 1.62)], "model.ds",
             t + 2.4, dur=1.2)

        # --- 5. привязка событий
        t = 26.4
        self.say(t, 30.6, "Потом он «вешает звонки»: выбрали здание — зазвонит "
                          "_on_building_change, нажали «Heatmap класса» — open_heatmap().")
        self.say(30.7, 34.4, "Щелчок по точке на картинке matplotlib пришлёт событие "
                             "pick_event — его примет _on_pick().")
        self.code(t, 34.4, "main_controller.py · view.bind_*(…), panel.connect('pick_event')")
        btab.show_rows(t + 0.2, step=0.42)
        widgets = [ui["bld"], ui["floor"], ui["space"], ui["refresh"], ui["heat"], ui["proto"],
                   ui["research"], ph]
        for r, wdg in enumerate(widgets):
            tt = t + 0.25 + 0.42 * (r + 1)
            wdg.pulse(tt, 0.6)
            btab.highlight_row(tt, r, color=MARK_FC)
            btab.highlight_row(tt + 0.7, r, color="#ffffff")
        ph_txt.pulse(t + 0.25 + 0.42 * 8, 0.6)
        btab.hide(34.4, 0.5)                   # звонки развешаны — таблица больше не нужна

        # --- 6. _refresh_floor_list
        t = 34.6
        fx, fy = ui["floor_xy"]
        self.say(t, 38.6, f"Теперь списки. Контроллер узнаёт у окна здание ({b0}) и спрашивает "
                          f"у данных, какие в нём этажи: ds.floors_of({b0}).")
        self.say(38.7, 42.6, f"Ответ — {fmt_vec(floors)}. Окно кладёт его в список «Этаж» и "
                             f"выбирает первый — этаж {floors[0]}.")
        self.code(t, 42.6, "main_controller.py · _refresh_floor_list() → view.set_floors()")
        _fly(self, [(bx, by - 0.32), (bx, CORR), (6.6, CORR), (6.6, YT)],
             f"view.building = {b0}", t + 0.2, dur=1.1, keep=0.15, tail=0.25)
        _fly(self, [(6.9, YT), (6.9, CORR + 0.05), (3.6, CORR + 0.05), (3.6, YT)],
             f"ds.floors_of({b0})", t + 1.6, dur=1.0, keep=0.15, tail=0.25)
        mtab.highlight_row(t + 2.6, 0, color=MARK_FC)
        mtab.highlight_row(t + 4.4, 0, color="#ffffff")
        _fly(self, [(3.1, YT), (3.1, CORR), (7.2, CORR), (7.2, YT)], fmt_vec(floors),
             t + 3.0, dur=1.0, keep=0.15, tail=0.25)
        _fly(self, [(7.5, YT), (7.5, CORR - 0.05), (fx, CORR - 0.05), (fx, fy - 0.2)],
             f"set_floors({fmt_vec(floors)})", t + 4.4, dur=1.2, keep=0.3, tail=0.35)
        _dropdown(self, fx, fy - 0.19, [str(f) for f in floors], t + 6.1, t + 7.8,
                  min_w=ui["floor_w"])
        ui["floor"].label.change(t + 6.3, f"{floors[0]}  ▾")

        # --- 7. _refresh_space_list
        t = 42.8
        sx, sy = ui["space_xy"]
        sp_items = [config.ALL] + [str(s) for s in spaces[:4]]
        if len(spaces) > 4:
            sp_items.append(f"… ещё {len(spaces) - 4}")
        sp_tok = fmt_vec(spaces, limit=2)
        self.say(t, 46.8, f"Так же с помещениями: ds.spaces_of({b0}, {floors[0]}) возвращает "
                          f"{len(spaces)} номеров SPACEID — комнат этого этажа.")
        self.say(46.9, 51.0, f"Контроллер ставит в начало пункт «{config.ALL}» — он и выбран. "
                             "Значит, показываем весь этаж, а не одну комнату.")
        self.code(t, 51.0, "main_controller.py · _refresh_space_list() → view.set_spaces()")
        _fly(self, [(fx, fy - 0.32), (fx, CORR), (6.6, CORR), (6.6, YT)],
             f"здание {b0}, этаж {floors[0]}", t + 0.2, dur=1.1, keep=0.15, tail=0.25)
        _fly(self, [(6.9, YT), (6.9, CORR + 0.05), (3.6, CORR + 0.05), (3.6, YT)],
             f"ds.spaces_of({b0}, {floors[0]})", t + 1.6, dur=1.0, keep=0.15, tail=0.25)
        mtab.highlight_row(t + 2.6, 0, color=MARK_FC)
        mtab.highlight_row(t + 4.4, 0, color="#ffffff")
        _fly(self, [(3.1, YT), (3.1, CORR), (7.2, CORR), (7.2, YT)],
             f"{sp_tok} ({len(spaces)})", t + 3.0, dur=1.0, keep=0.15, tail=0.25)
        _fly(self, [(7.5, YT), (7.5, CORR - 0.05), (sx, CORR - 0.05), (sx, sy - 0.2)],
             f"set_spaces(['{config.ALL}', " + ", ".join(f"'{s}'" for s in spaces[:1]) + ", …])",
             t + 4.4, dur=1.2, keep=0.3, tail=0.35)
        _dropdown(self, sx, sy - 0.19, sp_items, t + 6.1, t + 7.9, min_w=ui["space_w"])
        ui["space"].label.change(t + 6.3, f"{config.ALL}  ▾")

        # --- 8. redraw() и mainloop()
        t = 51.2
        self.say(t, 55.4, "Списки заполнены настоящими значениями. Последняя строка "
                          "конструктора — redraw(): пора рисовать точки.")
        self.say(55.5, 59.2, "А run_gui() запускает view.mainloop(): окно открыто и ждёт "
                             "щелчков. Как рисуются точки — дальше.")
        self.code(t, 59.2, "main_controller.py · MainController.__init__() → self.redraw()")
        rd = self.add(Token(7.85, CORR, "self.redraw()", size=11))
        rd.show(t + 0.4, 0.4)
        rd.pulse(t + 1.0)
        ph.pulse(t + 1.4, 0.8)
        rd.hide(55.2, 0.3)
        _bar_to(rbar, 55.6, 4)
        win.frame.glow(56.2, 0.4)
        win.frame.unglow(57.8, 0.5)
        self.duration = 60.0


# ----------------------------------------------------------------------------
# Сцена 3. redraw(): выбор точек
# ----------------------------------------------------------------------------

class SelectScene(Scene):
    """!
    @brief MainController.redraw(): sync_selection, floor_subset, room_subset, sample_points.

    @details Маска (BUILDINGID == 0) & (FLOOR == 0) на настоящих строках таблицы,
    номера строк этажа floor_idx, пустой room_idx и «лотерея» rng.choice с зерном 42,
    которая вытягивает 300 номеров shown.
    """
    chapter = CHAPTER
    title = "redraw(): какие точки показать"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация выбора точек.
        """
        ex = self.ex
        ds = ex.train
        fidx = np.asarray(ex.floor_idx)
        n_floor = int(fidx.size)
        lim = int(ex.points_limit)
        b0, f0 = ex.b0, ex.f0
        Y, YE = 7.3, 6.99

        v_box = self.add(Box(1.85, Y, 3.0, 0.62, "MainView", sub="main_view.py", kind="view",
                             size=11.5, sub_size=9))
        c_box = self.add(Box(5.6, Y, 3.2, 0.62, "MainController", sub="redraw()",
                             kind="controller", size=11.5, sub_size=9))
        m_box = self.add(Box(9.6, Y, 3.2, 0.62, "ViewerModel", sub="models.py", kind="model",
                             size=11.5, sub_size=9))
        d_box = self.add(Box(13.6, Y, 3.4, 0.62, "UjiDataset", sub="data.py", kind="lib",
                             size=11.5, sub_size=9))
        lst = ["def redraw(self):",
               "    self.sync_selection()",
               "    m, v = self.model, self.view",
               "    floor_idx = m.floor_subset()",
               "    total = floor_idx.size",
               "    room_idx = m.room_subset()",
               "    shown = m.sample_points(",
               "        floor_idx, v.points_limit,",
               "        room_idx)",
               "    self.plotter.draw(…)"]
        pitch = 0.37
        card, ltexts, cw, _ch = _card(self, 0.35, 6.45, lst, pitch=pitch, width=4.15)
        bar = _line_bar(card, cw, pitch)

        # --- 0. вступление
        t = 0.3
        for k, b in enumerate((v_box, c_box, m_box, d_box)):
            b.show(t + 0.15 * k, 0.5)
        card.show(t + 0.6, 0.5)
        self.say(t, 4.4, f"redraw() — рецепт перерисовки карты. Пройдём по его строчкам и "
                         f"посмотрим, как из {len(ds)} строк остаётся {lim} точек.")
        self.code(t, 4.4, "main_controller.py · MainController.redraw()")
        bar.show(1.2, 0.4)

        # --- 1. sync_selection
        t = 4.6
        _bar_to(bar, t, 1, pitch=pitch)
        self.say(t, 8.8, "sync_selection(): контроллер переписывает выбор из окна в модель. "
                         f"Пункт «{config.ALL}» превращается в None — «комната не выбрана».")
        self.code(t, 8.8, "main_controller.py · sync_selection() → ViewerModel.select()")
        _fly_arc(self, 1.85, 5.6, YE, f"{b0}, {f0}, «{config.ALL}»", t + 0.2, dur=1.1)
        c_box.lit(t + 1.3, 9.0)
        _fly_arc(self, 5.6, 9.6, YE, f"select({b0}, {f0}, None)", t + 1.7, dur=1.1)
        m_box.lit(t + 2.8, 8.6)
        state = self.add(Text(9.6, 6.22, f"building = {b0} · floor = {f0} · space = None",
                              size=10, mono=True, color="#2e8540"))
        state.type_on(t + 3.0, 1.0)
        _bar_to(bar, 8.0, 2, pitch=pitch)

        # --- 2. floor_subset → floor_indices
        t = 9.0
        _bar_to(bar, t, 3, pitch=pitch)
        self.say(t, 13.4, f"floor_subset() просит у данных номера строк здания {b0}, этажа {f0}. "
                          "UjiDataset задаёт каждой строке таблицы два вопроса.")
        self.say(13.5, 17.5, f"Здание {b0}? Этаж {f0}? Ответы — «да» или «нет». Строку берём, "
                             "только если оба ответа «да» — это знак & («и»).")
        self.say(17.6, 21.8, f"Так по всей тетради набирается {n_floor} номеров строк — это "
                             f"floor_idx: {fmt_vec(fidx, limit=3)}.")
        self.code(t, 21.8, "data.py · UjiDataset.floor_indices() → _class_mask()")
        _fly_arc(self, 5.6, 9.6, YE, "floor_subset()", t + 0.1, dur=1.0)
        _fly_arc(self, 9.6, 13.6, YE, f"floor_indices({b0}, {f0})", t + 1.3, dur=1.0)
        d_box.lit(t + 2.4, 21.6)
        formula = self.add(Text(5.0, 5.86, f"({ds.cols.bld} == {b0}) & ({ds.cols.floor} == {f0})",
                                size=10.5, mono=True, ha="left"))
        formula.show(t + 2.6, 0.4)
        n_show = 12
        r0 = max(0, min(int(fidx[0]) - 1, int(fidx[min(1, n_floor - 1)]) - (n_show - 2)))
        r0 = min(r0, max(0, len(ds) - n_show))
        rows_i = list(range(r0, min(len(ds), r0 + n_show)))
        bvals = ds.column_values(np.array(rows_i), ds.cols.bld)
        fvals = ds.column_values(np.array(rows_i), ds.cols.floor)
        mrows = [[str(r), str(int(bv)), str(int(fv)), "", "", ""]
                 for r, bv, fv in zip(rows_i, bvals, fvals)]
        mw = [0.85, 1.25, 0.8, 1.15, 1.05, 0.75]
        mtab = self.add(Table(5.0, 5.55, mw, mrows,
                              header=["строка", ds.cols.bld, ds.cols.floor, f"здание {b0}?",
                                      f"этаж {f0}?", "оба?"], row_h=0.3, size=9.5, mono=True))
        mtab.show_rows(t + 2.8, step=0.1)
        chosen_rows = []
        for i, (r, bv, fv) in enumerate(zip(rows_i, bvals, fvals)):
            qb, qf = int(bv) == b0, int(fv) == f0
            for col, ok, t0 in ((3, qb, 13.6), (4, qf, 14.9), (5, qb and qf, 16.2)):
                tt = t0 + 0.08 * i
                mtab.set_text(tt, i, col, "да" if ok else "нет", 0.25)
                mtab.rect(i, col).to(tt, 0.25, fc=YES_FC if ok else NO_FC)
            if qb and qf:
                chosen_rows.append((i, r))
                for col in range(3):
                    mtab.rect(i, col).to(17.4, 0.3, fc=MARK_FC)
        right = 5.0 + mtab.width
        vx = right + 0.2
        lx = vx + 0.25
        lst_lab = self.add(Text(lx, 5.2, "floor_idx — номера строк этажа:", size=10.5,
                                ha="left"))
        lst_lab.show(17.6, 0.4)
        acc = self.add(Text(lx, 4.75, "[", size=10.5, mono=True, ha="left"))
        acc.show(17.8, 0.3)
        tt = 18.0
        shown_nums = []
        for i, r in chosen_rows[:3]:
            cxy = mtab.cell_center(i, 0)
            mtab.text(i, 0).pulse(tt - 0.3)
            _fly(self, [(right + 0.1, cxy[1]), (vx, cxy[1]), (vx, 4.75), (lx - 0.02, 4.75)],
                 str(r), tt, dur=0.9, size=9.5, keep=0.2, lw=1.6)
            shown_nums.append(r)
            acc.change(tt + 1.05, "[" + ", ".join(str(v) for v in shown_nums) + ", …", 0.2)
            tt += 1.0
        more = self.add(Text(lx, 4.25, f"…и так по всем {len(ds)} строкам", size=10,
                             ha="left", color=MUTED))
        more.show(tt + 0.1, 0.4)
        res = self.add(Token(13.25, 3.45, f"floor_idx: {n_floor} номеров\n{fmt_vec(fidx, limit=4)}",
                             size=10.5))
        res.show(tt + 0.6, 0.5)
        res.pulse(tt + 1.2)

        # --- 3. возврат floor_idx и total
        t = 22.0
        self.say(t, 26.0, f"Номера возвращаются в модель и к контроллеру. total = {n_floor} — "
                          "столько точек на этаже; это число попадёт в строку информации.")
        self.code(t, 26.0, "models.py · ViewerModel.floor_subset()")
        res.hide(t, 0.3)
        _fly_arc(self, 13.6, 9.6, YE, f"floor_idx ({n_floor})", t + 0.1, dur=1.0)
        _fly_arc(self, 9.6, 5.6, YE, f"floor_idx ({n_floor})", t + 1.3, dur=1.0)
        _bar_to(bar, t + 2.4, 4, pitch=pitch)
        ltexts[4].change(t + 2.8, f"    total = floor_idx.size → {n_floor}")
        for a in [formula, mtab, lst_lab, acc, more]:
            a.hide(25.8, 0.4)

        # --- 4. room_subset
        t = 26.2
        _bar_to(bar, t, 5, pitch=pitch)
        self.say(t, 30.0, "room_subset(): комната не выбрана (None), поэтому список точек "
                          "комнаты пустой — room_idx = [].")
        self.code(t, 30.0, "models.py · ViewerModel.room_subset()")
        _fly_arc(self, 5.6, 9.6, YE, "room_subset()", t + 0.2, dur=1.0)
        _fly_arc(self, 9.6, 5.6, YE, "room_idx = []", t + 1.5, dur=1.0)
        ltexts[5].change(t + 2.7, "    room_idx = m.room_subset() → []")

        # --- 5. sample_points: лотерея
        t = 30.2
        _bar_to(bar, t, 6, 3, pitch=pitch)
        lottery = n_floor > lim
        self.say(t, 34.4, f"sample_points(): точек на этаже {n_floor}, а показать надо {lim}. "
                          + ("Больше лимита — значит, устраиваем лотерею." if lottery else
                             "Лимит не превышен — показываем все."))
        self.code(t, 44.6, "models.py · ViewerModel.sample_points()")
        _fly_arc(self, 5.6, 9.6, YE, f"sample_points(floor_idx, {lim}, [])", t + 0.2, dur=1.1)
        m_box.lit(t + 1.3, 44.4)
        px0, py0, pw, ph = 5.0, 1.4, 6.0, 3.95
        cols_n = max(1, int(math.ceil(math.sqrt(n_floor * pw / ph))))
        rows_n = int(math.ceil(n_floor / cols_n))
        sp = min(pw / cols_n, ph / rows_n)
        k = np.arange(n_floor)
        gx = px0 + (k % cols_n + 0.5) * sp + (pw - cols_n * sp) / 2
        gy = py0 + ph - (k // cols_n + 0.5) * sp
        dsize = float(min(40.0, (0.62 * sp * 57.6) ** 2))
        pos_in_floor = np.searchsorted(fidx, np.asarray(ex.shown))
        chosen = np.zeros(n_floor, dtype=bool)
        chosen[pos_in_floor] = True
        pool = self.add(Dots(gx, gy, colors=["#cfd4db" if not ch else "#e9b26a" for ch in chosen],
                             size=dsize, base="#9aa3ad", lw=0.0, seed=3, z=3.0))
        pool.pop_in(t + 1.4, 1.6)
        pool_lab = self.add(Text(px0, 5.75, f"floor_idx: {n_floor} точек этажа "
                                            "(по порядку номеров строк)", size=10.5, ha="left"))
        pool_lab.show(t + 1.4, 0.4)
        dec = self.add(Text(13.4, 5.72, f"{n_floor} > {lim}?  " + ("да → лотерея" if lottery
                                                                    else "нет → все точки"),
                            size=11, weight="bold", color="#7a4a00"))
        dec.show(t + 3.0, 0.4)
        t = 34.6
        self.say(t, 39.6, f"Генератор с зерном {config.RANDOM_SEED} вытягивает {lim} разных "
                          "номеров — как шары из лототрона. replace=False: один номер дважды не "
                          "выпадет.")
        rc, _rct, rcw, _rch = _card(self, 11.45, 5.3, ["rng.choice(floor_idx,",
                                                       f"           size={lim},",
                                                       "           replace=False)"],
                                    width=4.1)
        rc.show(t + 0.1, 0.4)
        pick = self.add(Dots(gx[chosen], gy[chosen], colors=[PICK_FC] * int(chosen.sum()),
                             size=dsize * 1.7, lw=0.0, seed=42, z=3.2))
        pick.pop_in(t + 0.8, 3.4)
        pool.colorize(t + 0.8, 3.0)
        t = 39.8
        self.say(t, 44.6, f"Получилось shown — {ex.shown.size} номеров строк в случайном "
                          "порядке. При каждом запуске программы первая выборка одинаковая — "
                          f"спасибо зерну {config.RANDOM_SEED}.")
        shown_tok = self.add(Token(13.5, 3.3, f"shown = {fmt_vec(ex.shown, limit=3)}\n"
                                              f"{ex.shown.size} номеров", size=10.5))
        shown_tok.show(t + 0.2, 0.5)
        shown_tok.pulse(t + 0.8)

        # --- 6. np.union1d (если бы была комната)
        t = 44.8
        self.say(t, 49.0, "Если бы выбрали комнату, её точки добавились бы обязательно: "
                          "np.union1d(shown, room_idx). Сейчас добавлять нечего.")
        self.code(t, 49.0, "models.py · sample_points(): if room_idx.size: np.union1d(…)")
        ux, uy, uw, uh = 11.45, 2.55, 4.15, 1.2
        dash = self.add(Arrow([(ux, uy), (ux + uw, uy), (ux + uw, uy - uh), (ux, uy - uh),
                               (ux, uy)], color=MUTED, lw=1.2, head=0, dashed=True, z=2))
        u1 = self.add(Text(ux + 0.15, uy - 0.27, "если выбрана комната:", size=10, ha="left",
                           color=MUTED))
        u2 = self.add(Text(ux + 0.15, uy - 0.62, "np.union1d(shown, room_idx)", size=9.5,
                           mono=True, ha="left"))
        u3 = self.add(Text(ux + 0.15, uy - 0.95, "сейчас room_idx = [] → без изменений",
                           size=9.5, ha="left", color=MUTED))
        dash.draw(t + 0.2, 0.6)
        for i, tx in enumerate((u1, u2, u3)):
            tx.show(t + 0.4 + 0.6 * i, 0.4)

        # --- 7. shown → контроллер
        t = 49.2
        self.say(t, 53.4, f"{ex.shown.size} номеров возвращаются к контроллеру. Теперь их нужно "
                          "нарисовать — этим займётся художник FloorPointsPlotter.")
        self.code(t, 53.4, "main_controller.py · redraw() → self.plotter.draw(…)")
        _fly_arc(self, 9.6, 5.6, YE, f"shown ({ex.shown.size})", t + 0.2, dur=1.1)
        _bar_to(bar, t + 1.4, 9, pitch=pitch)
        c_box.lit(t + 1.4, 53.2)
        self.duration = 54.0


# ----------------------------------------------------------------------------
# Сцена 4. Цвет точек
# ----------------------------------------------------------------------------

class ColorScene(Scene):
    """!
    @brief FloorPointsPlotter.draw(): координаты, detected_counts и раскраска viridis.

    @details PointsScene от контроллера, fig.clear(), ds.coords(shown) (настоящие
    LONGITUDE/LATITUDE), окно сырых RSSI точки P → маска != 100 → сумма = число
    обнаруженных WAP → цвет по viridis; ax.scatter, бирки sc._df_idx, цветовая шкала,
    заголовок. Затем контроллер: set_info(), draw_idle(), notify_redrawn() — и итог:
    настоящая карта точек в главном окне.
    """
    chapter = CHAPTER
    title = "Как точки становятся цветными"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация раскраски точек.
        """
        ex = self.ex
        ds = ex.train
        n_show = int(ex.shown.size)
        p_pos, p_row, p_count = int(ex.p_pos), int(ex.p_row), int(ex.p_count)
        nw = int(ex.n_wap)
        Y, YE = 7.3, 6.99

        c_box = self.add(Box(1.95, Y, 3.2, 0.62, "MainController", sub="redraw()",
                             kind="controller", size=11.5, sub_size=9))
        p_box = self.add(Box(5.85, Y, 3.9, 0.62, "FloorPointsPlotter", sub="points.py · draw()",
                             kind="lib", size=11.5, sub_size=9))
        d_box = self.add(Box(9.85, Y, 3.2, 0.62, "UjiDataset", sub="data.py", kind="lib",
                             size=11.5, sub_size=9))
        r_box = self.add(Box(13.6, Y, 3.9, 0.62, "RssiMath", sub="math_core.py", kind="math",
                             size=11.5, sub_size=9))
        boxes = (c_box, p_box, d_box, r_box)
        mp = _floor_map(self, ex, 12.0, 3.85)
        g = mp["group"]
        dots = mp["dots"]
        for part in ([mp["axes"]] + mp["grid"]):
            part.show(7.5, 0.5)
        for part in mp["cbar"] + mp["ticks"] + [mp["cb_label"], mp["title"], mp["xlabel"],
                                                mp["ylabel"]]:
            part.p0["alpha"] = 0.0
        dots.p0["alpha"] = 0.0

        # --- 1. заказ PointsScene
        t = 0.3
        for k, b in enumerate(boxes):
            b.show(t + 0.15 * k, 0.5)
        self.say(t, 4.6, "Рисует художник FloorPointsPlotter. Контроллер отдаёт ему полотно fig "
                         "и «заказ» PointsScene: что именно рисовать.")
        self.say(4.7, 9.4, f"В заказе: {n_show} номеров строк, пустой список комнаты и заголовок "
                           f"«{ex.title0}». Сначала художник стирает старый рисунок — fig.clear().")
        self.code(t, 9.4, "points.py · FloorPointsPlotter.draw(fig, scene)")
        _fly_arc(self, 1.95, 5.85, YE, "draw(fig, PointsScene(…))", t + 0.9, dur=1.2)
        p_box.lit(t + 2.1, 45.0)
        order = ["PointsScene(",
                 f"  shown = {fmt_vec(ex.shown, limit=3)}  ({n_show}),",
                 "  room = []  (пусто),",
                 f"  title = '{ex.title0}',",
                 f"  room_label = 'SpaceID {config.ALL}')"]
        ocard, otexts, _ow, _oh = _card(self, 0.45, 6.4, order)
        ocard.show(t + 2.3, 0.4)
        for k, tx in enumerate(otexts):
            tx.show(t + 2.4 + 0.35 * k, 0.3)
        clear = self.add(Text(12.0, 3.85, "fig.clear()\nax = fig.add_subplot(111)", size=11,
                              mono=True, color=MUTED))
        clear.show(5.0, 0.4)
        clear.hide(7.0, 0.4)

        # --- 2. координаты
        t = 9.6
        self.say(t, 14.0, "ds.coords(shown) отдаёт для каждой строки два числа: LONGITUDE и "
                          "LATITUDE. Это адрес места на карте в метрах — x и y.")
        self.say(14.1, 18.0, f"По этим адресам ставим {n_show} серых точек. Пока все одного "
                             "цвета — сколько роутеров слышно, ещё не посчитали.")
        self.code(t, 18.0, "data.py · UjiDataset.coords(idx) → (LONGITUDE, LATITUDE)")
        _fly_arc(self, 5.85, 9.85, YE, "coords(shown)", t + 0.1, dur=1.0)
        _fly_arc(self, 9.85, 5.85, YE, f"x, y: по {n_show} чисел", t + 1.3, dur=1.0)
        crow = [[str(int(ex.shown[i])), f"{float(ex.shown_x[i]):.2f}", f"{float(ex.shown_y[i]):.2f}"]
                for i in range(3)] + [["…", "…", "…"]]
        ctab = self.add(Table(0.45, 4.3, [1.0, 1.95, 2.1], crow,
                              header=["строка", "LONGITUDE → x", "LATITUDE → y"], row_h=0.36,
                              size=9.5, mono=True))
        ctab.show_rows(t + 2.4, step=0.3)
        xs, ys = mp["xs"], mp["ys"]
        rings = []
        for i in range(3):
            dx, dy = g.p0["x"] + xs[i], g.p0["y"] + ys[i]
            sx, sy = ctab.row_center(i)
            sx += ctab.width / 2
            arr = self.add(Arrow([(sx + 0.05, sy), (dx - 0.12, dy)], color=FLOW, lw=1.4,
                                 head=0.12, dashed=True, z=7))
            arr.draw(t + 3.6 + 0.3 * i, 0.6)
            arr.hide(t + 7.6, 0.4)
            ring = self.add(Dot(dx, dy, 0.1, fc="#9aa3ad", ec=FLOW, lw=1.6, z=6))
            ring.show(t + 4.0 + 0.3 * i, 0.3)
            ring.hide(t + 5.8, 0.3)            # на этих местах сейчас появятся сами точки
            rings.append(ring)
        dots.show(t + 5.9, 0.2)
        dots.pop_in(t + 5.9, 1.8)
        for a in (ocard, ctab):
            a.hide(18.0, 0.4)

        # --- 3. число обнаруженных WAP у точки P
        t = 18.2
        self.say(t, 22.6, f"Теперь цвет. Берём строку точки и про каждое из {nw} чисел "
                          "спрашиваем: это не 100? Если не 100 — роутер слышно.")
        self.say(22.7, 27.0, f"Считаем все «да» по {nw} столбцам: у точки P их {p_count}. "
                             f"Телефон в этом месте слышал {p_count} "
                             f"{_plural(p_count, 'роутер', 'роутера', 'роутеров')}.")
        self.say(27.1, 31.4, f"detected_counts делает это для всех {n_show} строк сразу и "
                             f"отдаёт {n_show} чисел — counts. Одно из них — наша точка P.")
        self.code(t, 31.4, "math_core.py · RssiMath.detected_counts(rssi, 100)")
        _fly_arc(self, 9.85, 5.85, YE, f"df.loc[shown, wap_cols]: {n_show} × {nw}", t + 0.1,
                 dur=1.1)
        _fly_arc(self, 5.85, 13.6, YE, "detected_counts(rssi, 100)", t + 1.4, dur=1.3)
        r_box.lit(t + 2.8, 31.2)
        pdx, pdy = g.p0["x"] + xs[p_pos], g.p0["y"] + ys[p_pos]
        p_ring = self.add(Dot(pdx, pdy, 0.13, fc="none", ec=FLOW, lw=2.2, z=6))
        p_ring.show(t + 0.4, 0.3)
        p_ring.pulse(t + 0.8)
        p_lab = self.add(Text(pdx + 0.2, pdy + 0.24, "P", size=12, weight="bold", color=FLOW,
                              ha="left"))
        p_lab.show(t + 0.4, 0.3)
        plab = self.add(Text(0.45, 6.0, f"точка P: строка {p_row}, № {p_pos} в shown",
                             size=10.5, weight="bold", ha="left"))
        plab.show(t + 0.5, 0.4)
        win = list(ex.p_win)
        raw = [int(ex.p_raw[j]) for j in win]
        nd = config.NOT_DETECTED
        head = [""] + [ds.wap_cols[j] for j in win] + ["…"]
        wrows = [["RSSI"] + [str(v) for v in raw] + ["…"],
                 ["≠ 100?"] + [""] * len(win) + ["…"]]
        wtab = self.add(Table(0.45, 5.7, [0.95] + [0.86] * len(win) + [0.4], wrows,
                              header=head, row_h=0.4, size=9, mono=True))
        wtab.show_rows(t + 0.9, step=0.3)
        for k, v in enumerate(raw):
            tt = t + 2.4 + 0.25 * k
            ok = v != nd
            wtab.set_text(tt, 1, k + 1, "да" if ok else "нет", 0.2)
            wtab.rect(1, k + 1).to(tt, 0.2, fc=YES_FC if ok else NO_FC)
            wtab.rect(0, k + 1).to(tt, 0.2, fc=YES_FC if ok else "#ffffff")
        s_lab = self.add(Text(0.45, 4.15, f"сумма «да» по всем {nw} WAP:", size=11, ha="left"))
        s_lab.show(t + 4.7, 0.4)
        s_val = self.add(Text(4.25, 4.15, "0", size=16, weight="bold", ha="left",
                              color="#bf3a30"))
        s_val.show(t + 4.9, 0.3)
        steps = sorted({max(1, int(round(p_count * q))) for q in (0.2, 0.45, 0.7, 0.9)} |
                       {p_count})
        for i, v in enumerate(steps):
            s_val.set(t + 5.2 + 0.25 * i, text=str(v))
        s_val.pulse(t + 5.3 + 0.25 * len(steps))
        cvec = self.add(Text(0.45, 3.45, f"counts = {fmt_vec(ex.shown_counts, limit=6)}",
                             size=10.5, mono=True, ha="left"))
        cnote = self.add(Text(0.45, 3.0, f"counts[{p_pos}] = {p_count} — это точка P "
                                         f"(всего {n_show} чисел)", size=10, ha="left",
                              color=MUTED))
        _fly_arc(self, 13.6, 5.85, YE, f"counts = {fmt_vec(ex.shown_counts, limit=4)}", 27.3,
                 dur=1.3)
        cvec.show(28.6, 0.4)
        cnote.show(29.2, 0.4)

        # --- 4. цвет по viridis
        t = 31.6
        self.say(t, 36.0, "Число превращается в цвет по палитре viridis: мало роутеров — "
                          "тёмно-фиолетовый, много — жёлтый.")
        self.say(36.1, 40.4, "Всё это делает одна строчка ax.scatter(…). picker=True значит: по "
                             "точкам можно щёлкать.")
        self.code(t, 40.4, "points.py · ax.scatter(x, y, c=counts, cmap='viridis', …)")
        vmin, vmax = mp["vmin"], mp["vmax"]
        bx0, bx1, by = 0.6, 7.4, 2.05
        nseg = 34
        grad = []
        for k in range(nseg):
            u = (k + 0.5) / nseg
            grad.append(self.add(Rect(bx0 + (bx1 - bx0) * k / nseg, by, (bx1 - bx0) / nseg + 0.004,
                                      0.32, fc=cmap_color(u), ec="none", r=0.0, anchor="ll",
                                      z=2.1)))
        for k, rr in enumerate(grad):
            rr.show(t + 0.2 + 0.02 * k, 0.3)
        lo = self.add(Text(bx0, by - 0.22, f"{int(vmin)} — мало", size=9.5, ha="left"))
        hi = self.add(Text(bx1, by - 0.22, f"много — {int(vmax)}", size=9.5, ha="right"))
        lo.show(t + 0.6, 0.3)
        hi.show(t + 0.8, 0.3)
        u_p = 0.0 if vmax == vmin else (p_count - vmin) / (vmax - vmin)
        mx = bx0 + (bx1 - bx0) * u_p
        mark = self.add(Poly(mx, by + 0.36, [(0, 0), (-0.12, 0.2), (0.12, 0.2)], fc=INK, ec=INK,
                             z=4))
        mlab = self.add(Text(mx, by + 0.74, f"P: {p_count}", size=10.5, weight="bold"))
        mark.show(t + 1.4, 0.3)
        mlab.show(t + 1.4, 0.3)
        sw = self.add(Dot(min(max(mx + 0.75, 1.2), 7.0), by + 0.66, 0.13,
                          fc=cmap_color(u_p), ec=INK, lw=0.8, z=4))
        sw.show(t + 1.8, 0.3)
        p_ring.to(t + 2.4, 0.6, fc=cmap_color(u_p))
        dots.colorize(t + 2.4, 1.8)
        for k, part in enumerate(mp["cbar"]):
            part.show(t + 2.6 + 0.02 * k, 0.3)
        for part in mp["ticks"] + [mp["cb_label"]]:
            part.show(t + 3.6, 0.4)
        sc_line = self.add(Text(0.45, 1.45, "ax.scatter(x, y, c=counts, cmap=\"viridis\", s=28, "
                                            "picker=True)", size=9.5, mono=True, ha="left"))
        sc_line.type_on(36.3, 1.6)

        # --- 5. бирки _df_idx, заголовок, подписи
        t = 40.6
        self.say(t, 45.0, "Каждая точка получает бирку с номером своей строки: sc._df_idx = shown. "
                          "По бирке потом узнаем, по какой точке щёлкнули.")
        self.code(t, 45.0, "points.py · sc._df_idx = shown; colorbar; ax.set_title(title)")
        far = [int(np.argmin(xs)), int(np.argmax(xs))]
        tags_i = [i for i in far if i != p_pos][:2] + [p_pos]
        for k, i in enumerate(tags_i):
            tx = g.p0["x"] + xs[i]
            ty = g.p0["y"] + ys[i]
            lbl = str(int(ex.shown[i]))
            tw = measure(lbl, 9, mono=True)[0] + 0.34
            if i == p_pos:                     # у P справа сверху уже стоит буква «P»
                ox, oy = tx - tw / 2 - 0.22, ty
                if ox - tw / 2 < g.p0["x"] - 2.5:
                    ox, oy = tx + tw / 2 + 0.22, ty - 0.3
            else:
                ox = min(max(tx, g.p0["x"] - 2.5 + tw / 2 + 0.05),
                         g.p0["x"] + 2.5 - tw / 2 - 0.05)
                oy = ty + 0.33 if ty + 0.33 < g.p0["y"] + 1.85 else ty - 0.33
            tag = self.add(Token(ox, oy, lbl, size=9, z=9))
            tag.show(t + 0.4 + 0.5 * k, 0.3)
            tag.hide(44.8, 0.3)
        p_ring.hide(44.8, 0.3)
        p_lab.hide(44.8, 0.3)
        for k, part in enumerate((mp["title"], mp["xlabel"], mp["ylabel"])):
            part.show(t + 2.2 + 0.4 * k, 0.4)

        # --- 6. контроллер: info, draw_idle, окно
        t = 45.2
        self.say(t, 49.6, "Художник закончил. Контроллер пишет строку информации и просит окно "
                          "перерисоваться — draw_idle().")
        self.code(t, 49.6, "main_controller.py · redraw(): view.set_info(…), panel.draw_idle()")
        _fly_arc(self, 5.85, 1.95, YE, "ax готов", t + 0.1, dur=1.0)
        left = [plab, wtab, s_lab, s_val, cvec, cnote, lo, hi, mark, mlab, sw, sc_line] + grad
        for a in left:
            a.hide(t + 0.6, 0.5)
        for b in boxes:
            b.hide(t + 1.2, 0.5)
        ui = _main_window(self, ex, 8.0, 4.5, 15.3, 6.6, filled=True)
        ui["win"].show(t + 1.6, 0.6)
        ui["info"].type_on(t + 2.4, 1.6)
        g.move(t + 1.6, 1.2, x=7.65, y=3.85)

        t = 49.8
        self.say(t, 54.0, "Напоследок модель объявляет событие «redrawn». Пока его никто не "
                          "слушает — позже на него подпишется окно heatmap.")
        self.code(t, 54.0, "models.py · ViewerModel.notify_redrawn() → emit('redrawn')")
        ev = self.add(Box(2.55, 2.15, 3.85, 0.72, "emit('redrawn')", sub="подписчиков пока нет",
                          kind="event", size=11.5, sub_size=9.5, mono=True, sub_mono=False,
                          z=6))
        ev.show(t + 0.3, 0.4)
        ev.pulse(t + 0.9)
        ev.hide(53.8, 0.4)

        t = 54.2
        self.say(t, 58.4, f"Вот что человек видит после запуска: {n_show} цветных точек этажа "
                          f"{ex.f0} здания {ex.b0}. Жёлтые — там, где слышно много роутеров.")
        self.duration = 59.0


# ----------------------------------------------------------------------------
# Сцена 5. Клик по точке
# ----------------------------------------------------------------------------

class PickScene(Scene):
    """!
    @brief Клик по точке P: pick_event → _on_pick → picked_row → show_detail →
    DetailController.open → DetailView и fill() с RssiMath.detected_order().

    @details Номер строки находится по бирке sc._df_idx[event.ind[0]]; окно «Запись #(номер)»
    получает метаданные meta_of(), число обнаруженных WAP и таблицу WAP/RSSI,
    отсортированную по убыванию RSSI (сначала выбрасываются все 100).
    """
    chapter = CHAPTER
    title = "Клик по точке"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация клика по точке.
        """
        ex = self.ex
        ds = ex.train
        nd = config.NOT_DETECTED
        p_pos, p_row, p_count = int(ex.p_pos), int(ex.p_row), int(ex.p_count)
        nw = int(ex.n_wap)
        Y, YE = 7.3, 6.99

        # --- 0. окно с картой, щелчок по P
        ui = _main_window(self, ex, 8.0, 4.5, 15.3, 6.6, filled=True)
        mp = _floor_map(self, ex, 7.65, 3.85)
        g = mp["group"]
        pdx, pdy = g.p0["x"] + mp["xs"][p_pos], g.p0["y"] + mp["ys"][p_pos]
        t = 0.3
        self.say(t, 4.4, "Человек щёлкает по точке P. matplotlib замечает щелчок по точкам "
                         "scatter и создаёт событие pick_event.")
        self.code(t, 4.4, "mvc.py · FigurePanel.connect('pick_event', _on_pick)")
        cur = self.add(Cursor(3.2, 2.4))
        cur.show(t, 0.3)
        cur.go(t + 0.3, 1.3, pdx, pdy)
        cur.click(t + 1.8)
        ring = self.add(Dot(pdx, pdy, 0.14, fc="none", ec=FLOW, lw=2.4, z=6))
        ring.show(t + 1.8, 0.2)
        ring.pulse(t + 2.0)
        ev_tok = self.add(Token(pdx, pdy + 0.55, f"pick_event: ind = [{p_pos}]", size=10))
        ev_tok.label.allow_overlap = True
        ev_tok.show(t + 2.2, 0.3)
        for a in (ui["win"], g, cur, ring, ev_tok):
            a.hide(4.4, 0.6)

        # --- 1. _on_pick → picked_row
        v_box = self.add(Box(1.65, Y, 2.6, 0.62, "MainView", sub="FigurePanel", kind="view",
                             size=11.5, sub_size=9))
        c_box = self.add(Box(4.7, Y, 2.9, 0.62, "MainController", sub="_on_pick()",
                             kind="controller", size=11.5, sub_size=9))
        p_box = self.add(Box(7.85, Y, 3.0, 0.62, "FloorPointsPlotter", sub="picked_row()",
                             kind="lib", size=11.5, sub_size=9))
        dc_box = self.add(Box(11.0, Y, 2.9, 0.62, "DetailController", sub="open()",
                              kind="controller", size=11.5, sub_size=9))
        d_box = self.add(Box(14.25, Y, 2.6, 0.62, "UjiDataset", sub="data.py", kind="lib",
                             size=11.5, sub_size=9))
        t = 4.6
        for k, b in enumerate((v_box, c_box, p_box, dc_box, d_box)):
            b.show(t + 0.2 + 0.15 * k, 0.5)
        self.say(t, 8.8, "Событие приходит к контроллеру в _on_pick(). Тот спрашивает "
                         "художника: какой строке таблицы принадлежит эта точка?")
        self.code(t, 8.8, "main_controller.py · MainController._on_pick(event)")
        _fly_arc(self, 1.65, 4.7, YE, "pick_event", t + 1.0, dur=1.0)
        c_box.lit(t + 2.1, 8.6)
        _fly_arc(self, 4.7, 7.85, YE, "picked_row(event)", t + 2.4, dur=1.0)
        p_box.lit(t + 3.5, 13.0)

        # --- 2. бирки _df_idx
        t = 8.9
        self.say(t, 13.2, f"В событии лежит только место точки в списке: ind[0] = {p_pos}. "
                          f"А бирки хранят номера строк: _df_idx[{p_pos}] = {p_row}.")
        self.code(t, 13.2, "points.py · FloorPointsPlotter.picked_row(event)")
        shown = [int(v) for v in ex.shown]
        s0 = max(0, min(p_pos - 2, len(shown) - 7))
        s1 = min(len(shown), s0 + 7)
        strip = self.add(Group(0, 0))
        x = 0.5
        cells = {}
        borders = []
        if s0 > 0:
            strip.add(Text(x + 0.2, 5.55, "…", size=11, mono=True))
            x += 0.45
        for i in range(s0, s1):
            cells[i] = strip.add(Rect(x, 5.8, 1.0, 0.5, fc="#ffffff", ec="#9aa1aa", lw=1.0,
                                      r=0.0, anchor="tl"))
            strip.add(Text(x + 0.5, 5.55, str(shown[i]), size=10, mono=True))
            strip.add(Text(x + 0.5, 5.98, str(i), size=9, mono=True, color=MUTED))
            borders.append(x)
            if i == p_pos:
                p_cell_x = x + 0.5
            x += 1.0
        borders.append(x)
        if s1 < len(shown):
            strip.add(Text(x + 0.2, 5.55, "…", size=11, mono=True))
            x += 0.45
        strip.add(Text(x + 0.35, 5.72, "sc._df_idx = shown", size=10.5, mono=True, ha="left"))
        strip.add(Text(x + 0.35, 5.36, "над клеткой — место в списке, в клетке — номер строки",
                       size=9.5, ha="left", color=MUTED))
        strip.show(t + 0.2, 0.5)
        _fly(self, [(7.85, YE), (7.85, 6.6), (p_cell_x, 6.6), (p_cell_x, 6.18)],
             f"ind[0] = {p_pos}", t + 0.8, dur=1.0, size=9.5, tail=0.15)
        cells[p_pos].to(t + 2.0, 0.3, fc="#ffc56b")
        # обратный путь поднимается по границе клеток, а не сквозь числа
        up_x = min(borders, key=lambda bx: abs(bx - 4.7))
        _fly(self, [(p_cell_x, 5.3), (p_cell_x, 4.9), (up_x, 4.9), (up_x, YE)],
             f"row = {p_row}", t + 2.6, dur=1.3, tail=0.35)
        c_box.lit(t + 4.0, 17.2)
        strip.hide(17.0, 0.4)

        # --- 3. show_detail → DetailController.open
        t = 13.4
        self.say(t, 17.4, f"Контроллер вызывает show_detail({p_row}), а тот — "
                          f"DetailController.open(ds, {p_row}, окно): открываем карточку точки.")
        self.code(t, 17.4, "main_controller.py · show_detail(df_idx) → DetailController.open()")
        _fly_arc(self, 4.7, 11.0, YE, f"open(ds, {p_row}, master)", t + 0.3, dur=1.4)
        dc_box.lit(t + 1.8, 34.6)

        t = 17.6
        self.say(t, 21.8, f"DetailController.open() берёт из таблицы всю строку {p_row}: "
                          f"{nw} громкостей роутеров и данные о месте.")
        self.say(21.9, 26.0, f"Считает услышанные роутеры — всё, что не 100: их {p_count}. И "
                             "собирает подписи для шапки окна — meta_of().")
        self.code(t, 26.0, "detail_controller.py · DetailController.open(ds, df_idx, master)")
        _fly_arc(self, 11.0, 14.25, YE, f"ds.row({p_row})", t + 0.2, dur=1.0)
        _fly_arc(self, 14.25, 11.0, YE, f"строка: {len(ds.df.columns)} значений", t + 1.4,
                 dur=1.0)
        a, b = int(ex.p_win[0]), int(ex.p_win[-1]) + 1
        win_vals = [int(ex.p_raw[j]) for j in ex.p_win]
        olines = [f"row   = ds.row({p_row})",
                  "vals  = row[ds.wap_cols].to_numpy(dtype=np.int64)",
                  f"        {ds.wap_cols[a]}…{ds.wap_cols[b - 1]}: {fmt_vec(win_vals)}",
                  f"n_det = int((vals != 100).sum())  →  {p_count}",
                  f"meta  = meta_of(ds, row)  →  {len(ex.p_meta)} пар «поле: значение»"]
        ocard, otexts, _ow, _oh = _card(self, 0.4, 6.45, olines, size=9.5)
        ocard.show(t + 2.4, 0.4)
        for k, tx in enumerate(otexts):
            tx.show(t + 2.6 + (0.6 * k if k < 3 else 4.6 + 0.9 * (k - 3)), 0.4)

        # --- 4. окно DetailView
        t = 26.2
        space_txt = ""
        if ex.p_space is not None:
            space_txt = f", комната {ex.p_space}"
        rel_txt = ""
        if ex.p_relpos is not None:
            rel_txt = ", " + {1: "«внутри»", 2: "«у двери»"}.get(int(ex.p_relpos),
                                                                f"позиция {ex.p_relpos}")
        self.say(t, 30.6, f"Открывается окно «Запись #{p_row}»: где стоял человек — координаты, "
                          f"этаж, здание{space_txt}{rel_txt}.")
        self.say(30.7, 34.6, f"Ниже — «Обнаружено WAP: {p_count} из {nw}» и флажок «только "
                             "обнаруженные». Он включён: в таблицу попадут только услышанные.")
        self.code(t, 34.6, "views/detail_view.py · DetailView.__init__()")
        wx0, wx1, wy0, wy1 = 9.3, 15.65, 1.25, 6.55
        dwin = self.add(Window((wx0 + wx1) / 2, (wy0 + wy1) / 2, wx1 - wx0, wy1 - wy0,
                               f"Запись #{p_row} — RSSI по {nw} WAP", size=10))
        dwin.p0["alpha"] = 0.0
        _fly(self, [(11.0, YE), (11.0, 6.75), (12.475, 6.75), (12.475, wy1)],
             "DetailView(…)", t, dur=0.8)
        dwin.show(t + 0.6, 0.5)
        meta = [(k, _fmt_meta(v)) for k, v in ex.p_meta]
        ncol = 2
        nrow = int(math.ceil(len(meta) / ncol))
        names0 = [meta[i][0] + ":" for i in range(0, len(meta), 2)]
        vals0 = [meta[i][1] for i in range(0, len(meta), 2)]
        names1 = [meta[i][0] + ":" for i in range(1, len(meta), 2)]
        vals1 = [meta[i][1] for i in range(1, len(meta), 2)]
        w_n0 = max(measure(s, 9, weight="bold")[0] for s in names0)
        w_v0 = max(measure(s, 9)[0] for s in vals0)
        w_n1 = max([measure(s, 9, weight="bold")[0] for s in names1] or [0.0])
        cx0 = wx0 + 0.18
        cx1 = cx0 + w_n0 + 0.12
        cx2 = cx1 + w_v0 + 0.3
        cx3 = cx2 + w_n1 + 0.12
        meta_y0 = wy1 - Window.BAR - 0.27
        for i, (k, v) in enumerate(meta):
            rr, cc = i // 2, i % 2
            yy = meta_y0 - 0.29 * rr
            tn = self.add(Text(cx0 if cc == 0 else cx2, yy, k + ":", size=9, weight="bold",
                               ha="left", z=3))
            tv = self.add(Text(cx1 if cc == 0 else cx3, yy, v, size=9, ha="left", z=3))
            tn.show(t + 1.2 + 0.25 * rr, 0.3)
            tv.show(t + 1.2 + 0.25 * rr, 0.3)
        cnt_y = meta_y0 - 0.29 * nrow - 0.12
        cnt = self.add(Text(cx0, cnt_y, f"Обнаружено WAP: {p_count} из {nw}", size=9.5,
                            ha="left", z=3))
        cnt.show(t + 2.6, 0.4)
        cnt.pulse(t + 3.0)
        chk_lbl = "только обнаруженные"
        chk_x = wx1 - 0.2 - measure(chk_lbl, 9.5)[0]
        chk_box = self.add(Rect(chk_x - 0.2, cnt_y, 0.22, 0.22, fc="#ffffff", ec="#6b7480",
                                lw=1.0, r=0.03, z=3))
        chk_mark = self.add(Text(chk_x - 0.2, cnt_y, "✓", size=10, weight="bold",
                                 color="#2f6db3", z=3.5))
        chk_txt = self.add(Text(chk_x, cnt_y, chk_lbl, size=9.5, ha="left", z=3))
        for k, a_ in enumerate((chk_box, chk_txt, chk_mark)):
            a_.show(t + 3.0 + 0.2 * k, 0.3)
        k_rows = min(8, p_count)
        ttop = cnt_y - 0.3
        trow_h = min(0.3, (ttop - wy0 - 0.15) / (k_rows + 1))
        dtab = self.add(Table(wx0 + 0.18, ttop, [3.1, 2.8], [["", ""] for _ in range(k_rows)],
                              header=["WAP", "RSSI, дБм"], row_h=trow_h, size=9.5, mono=True,
                              align=["l", "c"], z=3))
        dtab.show_rows(t + 3.4, step=0.08)
        for a_ in (ocard,):
            a_.hide(34.6, 0.4)

        # --- 5. fill(): detected_order
        t = 34.8
        self.say(t, 39.0, "fill() зовёт калькулятор RssiMath.detected_order(). Шаг 1: выбросить "
                          "все 100 — эти роутеры телефон не слышал.")
        self.say(39.1, 43.4, f"{_plural(p_count, 'Остаётся', 'Остаются', 'Остаются')} {p_count} "
                             f"{_plural(p_count, 'услышанный роутер', 'услышанных роутера', 'услышанных роутеров')}"
                             " — пока по порядку номеров: np.where(values != 100).")
        loud, quiet = ex.p_items[0][1], ex.p_items[-1][1]
        self.say(43.5, 48.0, f"Шаг 2: выстроить их по громкости — argsort(-values). {loud} громче, "
                             f"чем {quiet}, поэтому идёт раньше. Самый громкий — первый.")
        self.say(48.1, 52.4, "Каждый WAP с громкостью становится строкой таблицы в окне: сверху "
                             "самый громкий роутер.")
        self.code(t, 52.4, "detail_controller.py · fill() → RssiMath.detected_order(vals, 100, False)")
        rm_box = self.add(Box(2.85, 6.1, 4.9, 0.62, "RssiMath.detected_order()",
                              sub="math_core.py", kind="math", size=11.5, sub_size=9))
        rm_box.show(t + 0.2, 0.4)
        _fly(self, [(11.0, YE), (11.0, 6.75), (4.6, 6.75), (4.6, 6.41)],
             "detected_order(vals, 100, False)", t + 0.4, dur=1.4)
        rm_box.lit(t + 1.9, 52.2)
        # окно из 8 соседних WAP: сырые значения; все 100 выбрасываются
        win = list(ex.p_win)
        wvals = [int(ex.p_raw[j]) for j in win]
        wy, wpitch, wx_start = 5.1, 1.0, 0.95
        wchips = []
        for k, (j, v) in enumerate(zip(win, wvals)):
            gch = self.add(Group(wx_start + wpitch * k, wy, z=5))
            fc = cmap_color(v, vmin=-104, vmax=0) if v != nd else "#e6e6e6"
            rect = gch.add(Rect(0, 0, 0.82, 0.42, fc=fc, ec="#7a828c", lw=0.8, r=0.05, z=5))
            texts = [gch.add(Text(0, 0, str(v), size=9.5, mono=True,
                                  color="#ffffff" if v != nd and v < -60 else INK, z=5.5)),
                     gch.add(Text(0, 0.36, ds.wap_cols[j], size=9, mono=True, color=MUTED,
                                  z=5.5))]
            gch.show(t + 1.9 + 0.12 * k, 0.3)
            wchips.append((j, v, gch, rect, texts))
        for j, v, gch, rect, _tx in wchips:
            if v == nd:
                rect.to(t + 3.2, 0.3, fc=NO_FC)
                gch.to(t + 3.9, 0.6, alpha=0.0, y=wy - 0.15)
        # все услышанные: блок «до» (по номеру WAP) и блок «после» (по громкости)
        det = [int(j) for j in np.where(ex.p_raw != nd)[0]]
        order = [int(j) for j in ex.p_det]
        n = len(det)
        per_row = max(16, int(math.ceil(n / 2)))
        pitch = min(0.6, 8.4 / per_row)
        cwid = pitch - 0.08
        ch_h, row_p = 0.38, 0.72
        a_top, b_top = 4.05, 2.27

        def slot(k: int, top: float) -> Tuple[float, float]:
            """!
            @brief Центр места номер k в блоке фишек.
            @param k Место.
            @param top y первого ряда блока.
            @return (x, y).
            """
            return 0.5 + pitch * (k % per_row) + cwid / 2, top - row_p * (k // per_row)

        def chip(x: float, y: float, j: int, z: float = 5.0) -> Tuple[Group, List[Text]]:
            """!
            @brief Фишка WAP: номер над ней, RSSI внутри, цвет — по громкости.
            @param x Центр.
            @param y Центр.
            @param j Номер столбца WAP (с 0).
            @param z Порядок наложения.
            @return (группа, её надписи).
            """
            v = int(ex.p_raw[j])
            name = ds.wap_cols[j]
            num = name[3:] if name.upper().startswith("WAP") else name
            gch = self.add(Group(x, y, z=z))
            gch.add(Rect(0, 0, cwid, ch_h, fc=cmap_color(v, vmin=-104, vmax=0), ec="#7a828c",
                         lw=0.7, r=0.04, z=z))
            texts = [gch.add(Text(0, 0, str(v), size=9, mono=True,
                                  color="#ffffff" if v < -60 else INK, z=z + 0.5)),
                     gch.add(Text(0, 0.33, num, size=9, mono=True, color=MUTED, z=z + 0.5))]
            return gch, texts

        a_lab = self.add(Text(0.5, 4.66, f"np.where(vals != {nd}): {n} — по номеру WAP  "
                                         "(над фишкой — номер WAP, в фишке — RSSI, дБм)",
                              size=9.5, ha="left", color=MUTED))
        a_lab.show(40.5, 0.4)
        from_win = {j: (gch, texts) for j, v, gch, _r, texts in wchips if v != nd}
        a_chips: Dict[int, Group] = {}
        for k, j in enumerate(det):
            sx, sy = slot(k, a_top)
            gch, _tx = chip(sx, sy, j)
            if j in from_win:                  # фишка из окна съезжает на своё место
                wg, wtexts = from_win[j]
                for tx_ in wtexts:
                    tx_.allow_overlap = True
                wtexts[1].hide(39.9, 0.3)      # длинное имя WAP… уступает место номеру
                wg.move(39.4, 1.0, x=sx, y=sy)
                wg.hide(40.3, 0.4)
                gch.show(40.3, 0.4)
            else:
                gch.show(39.7 + 1.8 * k / max(1, n), 0.3)
            a_chips[j] = gch
        b_lab = self.add(Text(0.5, 2.86, "argsort(-values): по убыванию RSSI — громче → тише",
                              size=10, ha="left", color="#7a4a00", weight="bold"))
        b_lab.show(43.7, 0.4)
        # первые фишки летят медленно (видно, кто громче), остальные — быстрой очередью
        n_slow = min(4, n)
        st = min(0.1, 1.7 / max(1, n - n_slow))
        b_chips: List[Group] = []
        for rank, j in enumerate(order):
            ax_, ay_ = slot(det.index(j), a_top)
            bx_, by_ = slot(rank, b_top)
            ts = (44.0 + 0.45 * rank if rank < n_slow
                  else 44.0 + 0.45 * n_slow + st * (rank - n_slow))
            cp, ctexts = chip(ax_, ay_, j, z=6.0)
            for tx_ in ctexts:
                tx_.allow_overlap = True       # в полёте фишка проходит над соседями
            cp.show(ts, 0.1)
            cp.move(ts, 0.9 if rank < n_slow else 0.75, x=bx_, y=by_)
            a_chips[j].to(ts, 0.3, alpha=0.35)
            b_chips.append(cp)
        # блок «до» сделал своё дело: остаётся только отсортированный ряд
        for gch in a_chips.values():
            gch.hide(48.1, 0.5)
        a_lab.hide(48.1, 0.5)
        # первые строки — в таблицу окна
        for rank in range(k_rows):
            j = order[rank]
            sx, sy = slot(rank, b_top)
            rx, ry = dtab.row_center(rank)
            tt = 48.4 + 0.42 * rank
            b_chips[rank].pulse(tt - 0.1, 0.5)
            tok = self.add(Token(sx, sy, f"{ds.wap_cols[j]}  {int(ex.p_raw[j])}", size=9, z=9))
            tok.label.allow_overlap = True
            tok.show(tt, 0.2)
            tok.along(tt + 0.1, 0.8, [(sx, sy), (rx, ry)])
            tok.hide(tt + 0.9, 0.2)
            dtab.set_text(tt + 0.85, rank, 0, ds.wap_cols[j], 0.25)
            dtab.set_text(tt + 0.85, rank, 1, str(int(ex.p_raw[j])), 0.25)

        t = 52.6
        self.say(t, 57.0, "Так щелчок по точке проходит по цепочке: окно → контроллер → художник "
                          "→ данные → калькулятор → новое окно.")
        for k, b in enumerate((v_box, c_box, p_box, dc_box, d_box)):
            b.lit(t + 0.3 + 0.5 * k, t + 1.1 + 0.5 * k)
        rm_box.lit(t + 2.8, t + 3.6)
        dwin.pulse(t + 3.4, 0.8)
        self.duration = 57.6


## @brief Сцены модуля по порядку.
SCENES = [LaunchScene, AssemblyScene, SelectScene, ColorScene, PickScene]
