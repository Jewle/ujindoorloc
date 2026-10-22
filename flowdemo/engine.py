# -*- coding: utf-8 -*-
"""!
@file engine.py
@brief Движок анимированной презентации: сцена, акторы, твины, плеер с пультом.

@details
Как устроено:
- Кадр — это matplotlib-оси во весь холст с координатами 0..16 по x и
  0..9 по y («условные единицы», начало — левый нижний угол). Холст всегда
  держит пропорцию 16:9, поэтому раскладка не зависит от размера окна, а
  шрифты и толщины линий масштабируются вместе с окном (множитель k).
- Актор — видимый объект (прямоугольник, надпись, стрелка, таблица…).
  У актора есть свойства (x, y, alpha, scale, цвет, текст…) и список
  твинов: «с момента t0 до t1 плавно поменять свойство от a до b».
  Значение свойства в момент t вычисляется заново из твинов, поэтому кадр —
  чистая функция времени: перемотка назад и вперёд работает без накопления
  ошибок, а скорость воспроизведения можно менять на лету.
- Group — актор-контейнер: координаты детей отсчитываются от точки группы,
  прозрачность и масштаб группы умножаются на детские.
- Scene — одна сцена: шапка (часть, заголовок, «где в коде»), подпись внизу
  для зрителя и акторы, которые сцена создаёт в build(). Длительность сцены
  определяется последним твином, если не задана явно.
- Player — окно Tk с холстом и пультом: пуск/пауза, стоп, перемотка
  ползунком и кнопками, переход между сценами, скорость 0.25x…3x, клавиши.
- render_png() и check() рисуют кадры без окна: для проверки наложений
  текста, выхода за край кадра и ошибок в формулах.

Правила для авторов сцен (их проверяет check()):
- контент сцены — в полосе y от 1.15 до 7.85; выше — шапка, ниже — подпись;
- кириллица только вне $…$; формулы — mathtext matplotlib;
- никаких эмодзи: шрифт DejaVu их не содержит.
"""

import math
import textwrap
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
from matplotlib import colors as mcolors
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

# ----------------------------------------------------------------------------
# Константы и оформление
# ----------------------------------------------------------------------------

## @brief Ширина кадра в условных единицах.
W = 16.0
## @brief Высота кадра в условных единицах.
H = 9.0
## @brief Ширина фигуры (дюймы), при которой размеры шрифтов номинальные.
BASE_FIG_W = 12.8
## @brief Пунктов в одной условной единице при номинальном размере.
PT_PER_UNIT = BASE_FIG_W * 72.0 / W

## @brief Верхняя граница области контента (выше — шапка сцены).
CONTENT_TOP = 7.85
## @brief Нижняя граница области контента (ниже — подпись для зрителя).
CONTENT_BOTTOM = 1.15

## @brief Цвета по ролям: (заливка, обводка).
## @details view — окна (View), controller — контроллеры, model — модели,
## lib — библиотеки (data, points, heatmap, prototype, research…),
## math — math_core, data — файлы и таблицы, token — «посылка» с данными,
## event — события модели, code — плашка «где в коде», plain — нейтральный.
PALETTE: Dict[str, Tuple[str, str]] = {
    "view": ("#dcebfa", "#2f6db3"),
    "controller": ("#fde6cc", "#c86812"),
    "model": ("#d9f0d9", "#2e8540"),
    "lib": ("#ece2f7", "#7448ad"),
    "math": ("#fadcdc", "#bf3a30"),
    "data": ("#eceff3", "#5f6b7a"),
    "token": ("#fff4c2", "#b0820a"),
    "event": ("#d8f3f1", "#13877c"),
    "code": ("#f3f4f6", "#b9c0ca"),
    "plain": ("#ffffff", "#7a828c"),
}

## @brief Подписи ролей для легенды.
ROLE_NAMES = {
    "view": "окно (View)",
    "controller": "контроллер",
    "model": "модель",
    "lib": "библиотека",
    "math": "math_core",
    "data": "данные",
}

## @brief Цвет основного текста.
INK = "#1f2933"
## @brief Цвет второстепенного текста.
MUTED = "#6b7480"
## @brief Цвет подсветки (кольцо вокруг актора).
HILITE = "#ff9f1c"
## @brief Цвет «не обнаружен» (как в heatmap программы).
BAD_GRAY = "#e6e6e6"


def setup_matplotlib() -> None:
    """!
    @brief Настраивает шрифты matplotlib для презентации.
    @details DejaVu Sans и DejaVu Sans Mono входят в состав matplotlib и
    содержат кириллицу, стрелки и греческие буквы. Формулы рисуются тем же
    шрифтом (mathtext.fontset = dejavusans), поэтому смесь текста и формул
    выглядит однородно на любой ОС. Вызывать до создания фигур.
    """
    rc = matplotlib.rcParams
    rc["font.family"] = "DejaVu Sans"
    rc["mathtext.fontset"] = "dejavusans"
    rc["axes.unicode_minus"] = True


# ----------------------------------------------------------------------------
# Сглаживание движения (easing)
# ----------------------------------------------------------------------------

def _ease_inout(u: float) -> float:
    """!
    @brief Кубическое плавное начало и окончание.
    @param u Доля пройденного времени 0..1.
    @return Доля пути 0..1.
    """
    return 4.0 * u * u * u if u < 0.5 else 1.0 - (-2.0 * u + 2.0) ** 3 / 2.0


def _ease_out(u: float) -> float:
    """!
    @brief Быстрый старт, плавная остановка.
    @param u Доля времени 0..1.
    @return Доля пути 0..1.
    """
    return 1.0 - (1.0 - u) ** 3


def _ease_in(u: float) -> float:
    """!
    @brief Плавный старт, быстрый конец.
    @param u Доля времени 0..1.
    @return Доля пути 0..1.
    """
    return u * u * u


def _ease_back(u: float) -> float:
    """!
    @brief Выезд с лёгким перелётом и возвратом («пружинка»).
    @param u Доля времени 0..1.
    @return Доля пути (немного больше 1 в середине движения).
    """
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * (u - 1.0) ** 3 + c1 * (u - 1.0) ** 2


## @brief Функции сглаживания по имени.
EASINGS: Dict[str, Callable[[float], float]] = {
    "linear": lambda u: u,
    "inout": _ease_inout,
    "out": _ease_out,
    "in": _ease_in,
    "back": _ease_back,
}

## @brief Свойства, значения которых — цвета (приводятся к RGBA).
COLOR_PROPS = {"fc", "ec", "color", "hlc"}


def rgba(c) -> Tuple[float, float, float, float]:
    """!
    @brief Любой цвет matplotlib -> кортеж RGBA.
    @param c Имя цвета, шестнадцатеричная строка, кортеж или 'none'.
    @return (r, g, b, a) в 0..1.
    """
    return tuple(float(v) for v in mcolors.to_rgba(c))


def with_alpha(c: Tuple[float, float, float, float], a: float) -> Tuple[float, float, float, float]:
    """!
    @brief Умножает прозрачность цвета на a.
    @param c RGBA.
    @param a Множитель 0..1.
    @return Новый RGBA.
    """
    return (c[0], c[1], c[2], max(0.0, min(1.0, c[3] * a)))


def mix(c1, c2, u: float) -> Tuple[float, float, float, float]:
    """!
    @brief Линейное смешение двух цветов.
    @param c1 Цвет при u = 0.
    @param c2 Цвет при u = 1.
    @param u Доля 0..1.
    @return RGBA.
    """
    a, b = rgba(c1), rgba(c2)
    return tuple(a[i] + (b[i] - a[i]) * u for i in range(4))


def cmap_color(value: float, cmap: str = "viridis", vmin: float = 0.0,
               vmax: float = 1.0, bad: str = BAD_GRAY) -> Tuple[float, float, float, float]:
    """!
    @brief Цвет значения в палитре (как imshow в программе).
    @param value Число; NaN или None — «плохое» значение.
    @param cmap Имя палитры matplotlib.
    @param vmin Значение, которому соответствует начало палитры.
    @param vmax Значение, которому соответствует конец палитры.
    @param bad Цвет для NaN/None.
    @return RGBA.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return rgba(bad)
    u = 0.0 if vmax == vmin else (float(value) - vmin) / (vmax - vmin)
    return tuple(float(v) for v in matplotlib.colormaps[cmap](min(1.0, max(0.0, u))))


def ink_on(fc) -> str:
    """!
    @brief Цвет текста, читаемый на заливке fc (белый на тёмном, тёмный на светлом).
    @param fc Цвет заливки.
    @return Белый цвет или INK.
    """
    r, g, b, _ = rgba(fc)
    return "#ffffff" if 0.299 * r + 0.587 * g + 0.114 * b < 0.55 else INK


def _norm_value(prop: str, v):
    """!
    @brief Приводит значение свойства к внутреннему виду (цвета -> RGBA).
    @param prop Имя свойства.
    @param v Значение.
    @return Значение для хранения в твинах.
    """
    if prop in COLOR_PROPS and v is not None:
        return rgba(v)
    return v


def _lerp(a, b, e: float):
    """!
    @brief Интерполяция значения свойства.
    @details Числа и кортежи (цвета) интерполируются линейно; прочие
    значения (строки) меняются скачком в конце твина.
    @param a Начальное значение.
    @param b Конечное значение.
    @param e Доля 0..1 (после сглаживания).
    @return Промежуточное значение.
    """
    if isinstance(b, (int, float)) and isinstance(a, (int, float)):
        return a + (b - a) * e
    if isinstance(b, tuple) and isinstance(a, tuple) and len(a) == len(b):
        return tuple(x + (y - x) * e for x, y in zip(a, b))
    return b if e >= 1.0 else a


# ----------------------------------------------------------------------------
# Измерение текста
# ----------------------------------------------------------------------------

_MEASURER = None


def measure(s: str, size: float = 12, mono: bool = False,
            weight: str = "normal") -> Tuple[float, float]:
    """!
    @brief Размер надписи в условных единицах при номинальном масштабе.
    @details Многострочный текст меряется построчно: ширина — по самой
    длинной строке, высота — число строк x межстрочный интервал. Строка с
    парой символов $ меряется как формула mathtext.
    @param s Текст.
    @param size Кегль, пт.
    @param mono Моноширинный шрифт.
    @param weight 'normal' или 'bold'.
    @return (ширина, высота) в единицах кадра.
    """
    global _MEASURER
    if _MEASURER is None:
        from matplotlib.backends.backend_agg import RendererAgg
        _MEASURER = RendererAgg(10, 10, 72)
    fp = FontProperties(family="DejaVu Sans Mono" if mono else "DejaVu Sans",
                        size=size, weight=weight)
    lines = str(s).split("\n") if s else [""]
    wmax, htot = 0.0, 0.0
    for line in lines:
        ismath = line.count("$") >= 2 and line.count("$") % 2 == 0
        w, h, _d = _MEASURER.get_text_width_height_descent(line or " ", fp, ismath)
        wmax = max(wmax, float(w))
        htot += max(float(h), size * 1.0) * (1.25 if len(lines) > 1 else 1.0)
    return wmax / PT_PER_UNIT, htot / PT_PER_UNIT


def fmt_vec(values: Sequence, fmt: str = "{:g}", limit: int = 8, sep: str = ", ") -> str:
    """!
    @brief Короткая запись вектора: «[100, 100, -78, …]».
    @param values Значения.
    @param fmt Формат одного числа.
    @param limit Сколько чисел показать; остальные — многоточием.
    @param sep Разделитель.
    @return Строка.
    """
    vals = list(values)
    body = sep.join(fmt.format(v) for v in vals[:limit])
    if len(vals) > limit:
        body += sep + "…"
    return "[" + body + "]"


def fit_xy(x: np.ndarray, y: np.ndarray, x0: float, y0: float, w: float, h: float,
           equal: bool = True, pad: float = 0.06) -> Tuple[np.ndarray, np.ndarray]:
    """!
    @brief Переводит координаты данных в прямоугольник кадра.
    @param x Координаты x данных.
    @param y Координаты y данных.
    @param x0 Левый край прямоугольника.
    @param y0 Нижний край.
    @param w Ширина.
    @param h Высота.
    @param equal Сохранять пропорции (как ax.set_aspect('equal') в программе).
    @param pad Поля внутри прямоугольника, доля.
    @return (x, y) в единицах кадра.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    dx = max(xmax - xmin, 1e-9)
    dy = max(ymax - ymin, 1e-9)
    iw, ih = w * (1 - 2 * pad), h * (1 - 2 * pad)
    sx, sy = iw / dx, ih / dy
    if equal:
        sx = sy = min(sx, sy)
    cx, cy = x0 + w / 2, y0 + h / 2
    return cx + (x - (xmin + xmax) / 2) * sx, cy + (y - (ymin + ymax) / 2) * sy


# ----------------------------------------------------------------------------
# Твины и контекст отрисовки
# ----------------------------------------------------------------------------

class Tween:
    """!
    @brief Одно изменение свойства во времени.
    @details Если a равно None, начальным значением служит значение свойства
    перед этим твином (итог предыдущих твинов). Если задана fn, значение —
    fn(доля), это нужно для движения по траектории.
    """
    __slots__ = ("t0", "t1", "a", "b", "ease", "fn", "step")

    def __init__(self, t0: float, t1: float, a, b, ease: Callable[[float], float],
                 fn: Optional[Callable[[float], float]] = None, step: bool = False):
        """!
        @brief Создаёт твин.
        @param t0 Начало, с от начала сцены.
        @param t1 Конец, с.
        @param a Начальное значение (None — текущее).
        @param b Конечное значение.
        @param ease Функция сглаживания.
        @param fn Функция значения от доли пути (вместо интерполяции a..b).
        @param step True — мгновенная смена в момент t0.
        """
        self.t0, self.t1, self.a, self.b = t0, t1, a, b
        self.ease, self.fn, self.step = ease, fn, step

    def value(self, t: float, prev):
        """!
        @brief Значение свойства в момент t (вызывается только при t >= t0).
        @param t Время, с.
        @param prev Значение до этого твина.
        @return Значение.
        """
        if self.step or self.t1 <= self.t0:
            return self.b
        u = (t - self.t0) / (self.t1 - self.t0)
        e = self.ease(1.0 if u >= 1.0 else u)
        if self.fn is not None:
            return self.fn(e)
        return _lerp(prev if self.a is None else self.a, self.b, e)


class Ctx:
    """!
    @brief Контекст отрисовки, который группа передаёт детям.
    """
    __slots__ = ("k", "a", "ox", "oy", "s")

    def __init__(self, k: float = 1.0, a: float = 1.0, ox: float = 0.0,
                 oy: float = 0.0, s: float = 1.0):
        """!
        @brief Создаёт контекст.
        @param k Масштаб шрифтов и линий (ширина окна / номинальная).
        @param a Накопленная прозрачность родителей.
        @param ox Начало координат родителя по x (единицы кадра).
        @param oy Начало координат родителя по y.
        @param s Накопленный масштаб родителей.
        """
        self.k, self.a, self.ox, self.oy, self.s = k, a, ox, oy, s

    def pos(self, x: float, y: float) -> Tuple[float, float]:
        """!
        @brief Перевод локальных координат в координаты кадра.
        @param x Локальный x.
        @param y Локальный y.
        @return (X, Y).
        """
        return self.ox + self.s * x, self.oy + self.s * y


def bump(u: float) -> float:
    """!
    @brief «Вздох» 0 -> 1 -> 0 для пульсации.
    @param u Доля 0..1.
    @return sin(pi u) при 0 < u < 1, иначе 0.
    """
    return math.sin(math.pi * u) if 0.0 < u < 1.0 else 0.0


# ----------------------------------------------------------------------------
# Базовый актор и группа
# ----------------------------------------------------------------------------

class Actor:
    """!
    @brief Базовый видимый объект сцены с анимируемыми свойствами.

    @details Общие свойства: x, y (позиция в координатах родителя), alpha
    (0 — невидим), scale (масштаб), pulse (0..1, «вздох» увеличения). Методы
    анимации возвращают self, поэтому их можно сцеплять:
    @code
    box.show(1.0).pulse(2.0).move(3.0, 0.8, x=10).hide(6.0)
    @endcode
    """
    ## @brief Значения свойств по умолчанию (наследники дополняют).
    DEFAULTS = {"x": 0.0, "y": 0.0, "alpha": 1.0, "scale": 1.0, "pulse": 0.0}

    def __init__(self, z: float = 2.0, **props):
        """!
        @brief Создаёт актора.
        @param z Порядок наложения (больше — выше).
        @param props Начальные значения свойств.
        """
        ## @brief Порядок наложения.
        self.z = z
        ## @brief Начальные значения свойств.
        self.p0: Dict[str, object] = {}
        for cls in reversed(type(self).__mro__):
            self.p0.update(getattr(cls, "DEFAULTS", {}))
        for k, v in props.items():
            self.p0[k] = _norm_value(k, v)
        ## @brief Твины по имени свойства (отсортированы по началу).
        self.tweens: Dict[str, List[Tween]] = {}
        ## @brief Созданные artist-объекты matplotlib.
        self.artists: list = []
        self._end = 0.0
        ## @brief Разрешить этой надписи перекрываться с другими (для check()).
        self.allow_overlap = False
        ## @brief Подпись состояния в последнем кадре (для послойной отрисовки).
        self._sig = None
        ## @brief Подпись состояния, «запечённая» в фон (для послойной отрисовки).
        self._bg_sig = None
        self._keys: Optional[List[str]] = None

    # ----------------------------- состояние -----------------------------
    def signature(self, t: float, ctx: Ctx) -> tuple:
        """!
        @brief Полное состояние актора в момент t: значения всех свойств и контекст.
        @details Если подпись не изменилась, кадр актора тот же самый. По
        этому признаку LayeredRenderer оставляет неподвижных акторов в
        готовом фоне и перерисовывает только движущихся.
        @param t Время, с.
        @param ctx Контекст родителя.
        @return Кортеж.
        """
        if self._keys is None:
            self._keys = sorted(set(self.p0) | set(self.tweens))
        return (ctx.k, ctx.a, ctx.ox, ctx.oy, ctx.s) + tuple(self.val(p, t) for p in self._keys)

    # ----------------------------- твины ---------------------------------
    def _add(self, prop: str, tw: Tween) -> None:
        """!
        @brief Добавляет твин свойства (с сохранением порядка по t0).
        @param prop Имя свойства.
        @param tw Твин.
        """
        lst = self.tweens.setdefault(prop, [])
        lst.append(tw)
        lst.sort(key=lambda w: w.t0)
        self._end = max(self._end, tw.t1)

    def val(self, prop: str, t: float):
        """!
        @brief Значение свойства в момент t.
        @param prop Имя свойства.
        @param t Время от начала сцены, с.
        @return Значение.
        """
        v = self.p0.get(prop)
        for tw in self.tweens.get(prop, ()):
            if t < tw.t0:
                break
            v = tw.value(t, v)
        return v

    def end(self) -> float:
        """!
        @brief Момент окончания последнего твина.
        @return Время, с.
        """
        return self._end

    def set(self, t: float, **vals) -> "Actor":
        """!
        @brief Мгновенно меняет свойства в момент t.
        @param t Время, с.
        @param vals Новые значения (например text='…', fc='white').
        @return self.
        """
        for k, v in vals.items():
            self._add(k, Tween(t, t, None, _norm_value(k, v), EASINGS["linear"], step=True))
        return self

    def to(self, t: float, dur: float = 0.6, ease: str = "inout", **vals) -> "Actor":
        """!
        @brief Плавно меняет свойства от текущих значений к заданным.
        @param t Начало, с.
        @param dur Длительность, с.
        @param ease Сглаживание: 'inout', 'out', 'in', 'back', 'linear'.
        @param vals Целевые значения.
        @return self.
        """
        for k, v in vals.items():
            self._add(k, Tween(t, t + dur, None, _norm_value(k, v), EASINGS[ease]))
        return self

    def show(self, t: float, dur: float = 0.5) -> "Actor":
        """!
        @brief Плавное появление.
        @details Если до этого прозрачность не анимировалась, актор считается
        невидимым с начала сцены до момента t.
        @param t Начало, с.
        @param dur Длительность, с.
        @return self.
        """
        if "alpha" not in self.tweens:
            self.p0["alpha"] = 0.0
        return self.to(t, dur, "out", alpha=1.0)

    def hide(self, t: float, dur: float = 0.5) -> "Actor":
        """!
        @brief Плавное исчезновение.
        @param t Начало, с.
        @param dur Длительность, с.
        @return self.
        """
        return self.to(t, dur, "inout", alpha=0.0)

    def move(self, t: float, dur: float = 0.8, x: Optional[float] = None,
             y: Optional[float] = None, ease: str = "inout") -> "Actor":
        """!
        @brief Плавное перемещение.
        @param t Начало, с.
        @param dur Длительность, с.
        @param x Новый x (None — не менять).
        @param y Новый y (None — не менять).
        @param ease Сглаживание.
        @return self.
        """
        vals = {}
        if x is not None:
            vals["x"] = float(x)
        if y is not None:
            vals["y"] = float(y)
        return self.to(t, dur, ease, **vals)

    def along(self, t: float, dur: float, pts: Sequence[Tuple[float, float]],
              ease: str = "inout") -> "Actor":
        """!
        @brief Движение по ломаной (например, по стрелке: arrow.points()).
        @param t Начало, с.
        @param dur Длительность, с.
        @param pts Точки пути в координатах родителя актора.
        @param ease Сглаживание.
        @return self.
        """
        p = np.asarray(pts, dtype=float)
        seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        cum = np.r_[0.0, np.cumsum(seg)]
        total = cum[-1] if cum[-1] > 0 else 1.0

        def coord(i: int) -> Callable[[float], float]:
            def f(e: float) -> float:
                return float(np.interp(e * total, cum, p[:, i]))
            return f

        self._add("x", Tween(t, t + dur, None, float(p[-1, 0]), EASINGS[ease], fn=coord(0)))
        self._add("y", Tween(t, t + dur, None, float(p[-1, 1]), EASINGS[ease], fn=coord(1)))
        return self

    def pulse(self, t: float, dur: float = 0.7) -> "Actor":
        """!
        @brief Короткое «дыхание»: актор чуть увеличивается и возвращается.
        @param t Начало, с.
        @param dur Длительность, с.
        @return self.
        """
        self._add("pulse", Tween(t, t + dur, 0.0, 1.0, EASINGS["linear"]))
        return self

    def sizef(self, t: float, ctx: Ctx, amount: float = 0.12) -> float:
        """!
        @brief Итоговый масштаб актора с учётом родителя и пульсации.
        @param t Время, с.
        @param ctx Контекст.
        @param amount Сила пульсации.
        @return Множитель размера.
        """
        return ctx.s * float(self.val("scale", t)) * (1.0 + amount * bump(float(self.val("pulse", t))))

    def eff_alpha(self, t: float, ctx: Ctx) -> float:
        """!
        @brief Итоговая прозрачность с учётом родителей.
        @param t Время, с.
        @param ctx Контекст.
        @return 0..1.
        """
        return max(0.0, min(1.0, float(self.val("alpha", t)) * ctx.a))

    # ----------------------------- отрисовка -----------------------------
    def mount(self, ax) -> None:
        """!
        @brief Создаёт artist-объекты на осях (переопределяется).
        @param ax Оси кадра.
        """

    def unmount(self) -> None:
        """!
        @brief Удаляет artist-объекты с осей.
        """
        for a in self.artists:
            try:
                a.remove()
            except (ValueError, NotImplementedError, AttributeError):
                pass
        self.artists = []

    def _hide_all(self) -> None:
        """!
        @brief Делает все artist-объекты невидимыми (экономит отрисовку).
        """
        for a in self.artists:
            a.set_visible(False)

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Переносит значения свойств в момент t на artist-объекты.
        @param t Время, с.
        @param ctx Контекст родителя.
        """

    def walk(self):
        """!
        @brief Обход актора и всех вложенных.
        @return Итератор акторов.
        """
        yield self

    def qa(self, renderer) -> List[str]:
        """!
        @brief Самопроверка раскладки в текущем кадре (для check()).
        @param renderer Рендерер matplotlib.
        @return Список замечаний.
        """
        return []


class Group(Actor):
    """!
    @brief Контейнер акторов: общая точка отсчёта, прозрачность и масштаб.
    """

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 2.0, **props):
        """!
        @brief Создаёт группу.
        @param x Начало координат детей по x (в координатах родителя).
        @param y Начало координат детей по y.
        @param z Базовый порядок наложения (детям не передаётся).
        @param props Прочие свойства (alpha, scale…).
        """
        super().__init__(z=z, x=x, y=y, **props)
        ## @brief Дети группы.
        self.children: List[Actor] = []

    def add(self, actor: Actor) -> Actor:
        """!
        @brief Добавляет ребёнка.
        @param actor Актор.
        @return Тот же актор (для присваивания в одну строку).
        """
        self.children.append(actor)
        return actor

    def end(self) -> float:
        """!
        @brief Окончание последнего твина группы и всех детей.
        @return Время, с.
        """
        return max([self._end] + [c.end() for c in self.children])

    def mount(self, ax) -> None:
        """!
        @brief Создаёт artist-объекты всех детей.
        @param ax Оси.
        """
        for c in self.children:
            c.mount(ax)

    def unmount(self) -> None:
        """!
        @brief Удаляет artist-объекты всех детей.
        """
        for c in self.children:
            c.unmount()

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Рисует детей в своей системе координат.
        @param t Время, с.
        @param ctx Контекст родителя.
        """
        sub = self.child_ctx(t, ctx)
        for c in self.children:
            if not isinstance(c, Group):
                c._sig = c.signature(t, sub)
            c.render(t, sub)

    def child_ctx(self, t: float, ctx: Ctx) -> Ctx:
        """!
        @brief Контекст, который группа передаёт детям в момент t.
        @param t Время, с.
        @param ctx Контекст родителя.
        @return Контекст детей.
        """
        x, y = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        return Ctx(ctx.k, self.eff_alpha(t, ctx), x, y, self.sizef(t, ctx, 0.08))

    def collect(self, t: float, ctx: Ctx, out: Dict[int, tuple]) -> None:
        """!
        @brief Подписи состояний всех листовых акторов в момент t без отрисовки.
        @param t Время, с.
        @param ctx Контекст родителя.
        @param out Словарь id(актор) -> подпись (дополняется).
        """
        sub = self.child_ctx(t, ctx)
        for c in self.children:
            if isinstance(c, Group):
                c.collect(t, sub, out)
            else:
                out[id(c)] = c.signature(t, sub)

    def walk(self):
        """!
        @brief Обход группы и всех вложенных акторов.
        @return Итератор.
        """
        yield self
        for c in self.children:
            yield from c.walk()

    def qa(self, renderer) -> List[str]:
        """!
        @brief Самопроверка детей.
        @param renderer Рендерер.
        @return Замечания.
        """
        out = []
        for c in self.children:
            out.extend(c.qa(renderer))
        return out


# ----------------------------------------------------------------------------
# Простые акторы
# ----------------------------------------------------------------------------

class Rect(Actor):
    """!
    @brief Прямоугольник со скруглёнными углами и кольцом подсветки.
    @details Свойства: x, y, w, h, fc, ec, lw, r (радиус скругления),
    hl (0..1 — сила оранжевой подсветки вокруг). anchor задаёт, к чему
    относятся x, y: 'center' — центр, 'bottom' — середина нижнего края
    (удобно для столбиков), 'll' — левый нижний угол, 'tl' — левый верхний.
    """
    DEFAULTS = {"w": 1.0, "h": 0.6, "fc": rgba("#ffffff"), "ec": rgba("#7a828c"),
                "lw": 1.2, "r": 0.12, "hl": 0.0, "hlc": rgba(HILITE)}

    def __init__(self, x: float, y: float, w: float, h: float, fc="#ffffff", ec="#7a828c",
                 lw: float = 1.2, r: float = 0.12, anchor: str = "center", z: float = 2.0,
                 **props):
        """!
        @brief Создаёт прямоугольник.
        @param x Позиция (смысл — см. anchor).
        @param y Позиция.
        @param w Ширина.
        @param h Высота.
        @param fc Заливка ('none' — без заливки).
        @param ec Обводка ('none' — без обводки).
        @param lw Толщина обводки, пт.
        @param r Радиус скругления, единицы.
        @param anchor 'center' | 'bottom' | 'll' | 'tl'.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, w=w, h=h, fc=fc, ec=ec, lw=lw, r=r, **props)
        ## @brief Точка привязки.
        self.anchor = anchor
        self._patch = None
        self._ring = None
        self._last_round = None

    def mount(self, ax) -> None:
        """!
        @brief Создаёт патч и кольцо подсветки.
        @param ax Оси.
        """
        self._patch = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.1",
                                     zorder=self.z, mutation_aspect=1)
        self._ring = FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.1",
                                    zorder=self.z - 0.01, fill=False)
        ax.add_patch(self._ring)
        ax.add_patch(self._patch)
        self.artists = [self._ring, self._patch]
        self._last_round = None

    def bounds(self, t: float, ctx: Ctx) -> Tuple[float, float, float, float]:
        """!
        @brief Габариты в координатах кадра.
        @param t Время.
        @param ctx Контекст.
        @return (x0, y0, w, h).
        """
        s = self.sizef(t, ctx)
        w, h = float(self.val("w", t)) * s, float(self.val("h", t)) * s
        X, Y = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        if self.anchor == "bottom":
            return X - w / 2, Y, w, h
        if self.anchor == "ll":
            return X, Y, w, h
        if self.anchor == "tl":
            return X, Y - h, w, h
        return X - w / 2, Y - h / 2, w, h

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет патч.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        x0, y0, w, h = self.bounds(t, ctx)
        if a < 0.003 or w <= 1e-4 or h <= 1e-4:
            self._hide_all()
            return
        s = self.sizef(t, ctx)
        rr = max(0.0, min(float(self.val("r", t)) * s, w / 2, h / 2))
        p = self._patch
        p.set_visible(True)
        p.set_bounds(x0, y0, w, h)
        key = round(rr, 3)
        if key != self._last_round:
            style = "round,pad=0,rounding_size=%.4f" % rr if rr > 1e-3 else "square,pad=0"
            p.set_boxstyle(style)
            self._ring.set_boxstyle(style if rr > 1e-3 else "square,pad=0")
            self._last_round = key
        p.set_facecolor(with_alpha(self.val("fc", t), a))
        p.set_edgecolor(with_alpha(self.val("ec", t), a))
        p.set_linewidth(float(self.val("lw", t)) * ctx.k * max(0.5, ctx.s))
        hl = float(self.val("hl", t))
        if hl > 0.01:
            g = 0.09
            self._ring.set_visible(True)
            self._ring.set_bounds(x0 - g, y0 - g, w + 2 * g, h + 2 * g)
            self._ring.set_edgecolor(with_alpha(self.val("hlc", t), a * hl))
            self._ring.set_linewidth(3.2 * ctx.k)
        else:
            self._ring.set_visible(False)

    def glow(self, t: float, dur: float = 0.35) -> "Rect":
        """!
        @brief Включает подсветку.
        @param t Начало.
        @param dur Длительность включения.
        @return self.
        """
        return self.to(t, dur, "out", hl=1.0)

    def unglow(self, t: float, dur: float = 0.35) -> "Rect":
        """!
        @brief Выключает подсветку.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        return self.to(t, dur, "inout", hl=0.0)


class Text(Actor):
    """!
    @brief Надпись (обычный текст или с формулами $…$).
    @details Свойства: x, y, text, size (кегль, пт), color, reveal (0..1 —
    «печатная машинка»: показывается доля символов; для строк с формулами
    reveal работает как проявление). Межстрочный интервал задаётся ls.
    """
    DEFAULTS = {"text": "", "size": 14.0, "color": rgba(INK), "reveal": 1.0, "rot": 0.0}

    def __init__(self, x: float, y: float, text: str, size: float = 14.0, color=INK,
                 ha: str = "center", va: str = "center", weight: str = "normal",
                 mono: bool = False, ls: float = 1.25, style: str = "normal",
                 z: float = 4.0, **props):
        """!
        @brief Создаёт надпись.
        @param x Позиция.
        @param y Позиция.
        @param text Текст; формулы — в $…$, кириллица только вне $…$.
        @param size Кегль, пт (при номинальном размере окна).
        @param color Цвет.
        @param ha Выравнивание по горизонтали: 'left' | 'center' | 'right'.
        @param va Выравнивание по вертикали: 'top' | 'center' | 'bottom' | 'baseline'.
        @param weight 'normal' | 'bold'.
        @param mono Моноширинный шрифт (для кода и чисел-векторов).
        @param ls Межстрочный интервал.
        @param style 'normal' | 'italic'.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, text=text, size=size, color=color, **props)
        self.ha, self.va, self.weight, self.mono = ha, va, weight, mono
        self.ls, self.style = ls, style
        self._t = None

    def mount(self, ax) -> None:
        """!
        @brief Создаёт объект Text.
        @param ax Оси.
        """
        self._t = ax.text(0, 0, "", ha=self.ha, va=self.va, zorder=self.z,
                          fontweight=self.weight, fontstyle=self.style,
                          family="DejaVu Sans Mono" if self.mono else "DejaVu Sans",
                          linespacing=self.ls, clip_on=False)
        self.artists = [self._t]

    def current_text(self, t: float) -> str:
        """!
        @brief Видимый текст в момент t (с учётом reveal).
        @param t Время.
        @return Строка.
        """
        s = str(self.val("text", t))
        rv = float(self.val("reveal", t))
        if rv < 1.0 and s.count("$") < 2:
            s = s[:int(round(len(s) * max(0.0, rv)))]
        return s

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет надпись.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        s = self.current_text(t)
        if "$" in s and s.count("$") >= 2:
            rv = float(self.val("reveal", t))
            a *= max(0.0, min(1.0, rv))
        if a < 0.003 or not s:
            self._t.set_visible(False)
            return
        X, Y = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        tx = self._t
        tx.set_visible(True)
        tx.set_position((X, Y))
        tx.set_text(s)
        tx.set_fontsize(max(0.5, float(self.val("size", t)) * ctx.k * self.sizef(t, ctx)))
        tx.set_color(with_alpha(self.val("color", t), a))
        tx.set_rotation(float(self.val("rot", t)))

    def type_on(self, t: float, dur: Optional[float] = None) -> "Text":
        """!
        @brief Появление «печатной машинкой».
        @param t Начало.
        @param dur Длительность (по умолчанию — по длине текста).
        @return self.
        """
        s = str(self.p0.get("text", ""))
        if dur is None:
            dur = min(2.5, 0.25 + 0.03 * len(s))
        if "reveal" not in self.tweens:
            self.p0["reveal"] = 0.0
        if "alpha" not in self.tweens:
            self.p0["alpha"] = 0.0
            self.set(t, alpha=1.0)
        return self.to(t, dur, "linear", reveal=1.0)

    def change(self, t: float, text: str, dur: float = 0.4) -> "Text":
        """!
        @brief Смена текста с коротким «мерцанием» (гаснет, меняется, проявляется).
        @param t Начало.
        @param text Новый текст.
        @param dur Длительность всего перехода.
        @return self.
        """
        a = float(self.val("alpha", t))
        self.to(t, dur / 2, "inout", alpha=0.0)
        self.set(t + dur / 2, text=text)
        return self.to(t + dur / 2, dur / 2, "out", alpha=a if a > 0 else 1.0)


class Dot(Actor):
    """!
    @brief Круг (точка, кольцо, «волна» от клика).
    @details Свойства: x, y, r, fc, ec, lw.
    """
    DEFAULTS = {"r": 0.1, "fc": rgba("#4c72b0"), "ec": rgba("none"), "lw": 1.0}

    def __init__(self, x: float, y: float, r: float = 0.1, fc="#4c72b0", ec="none",
                 lw: float = 1.0, z: float = 3.0, **props):
        """!
        @brief Создаёт круг.
        @param x Центр.
        @param y Центр.
        @param r Радиус, единицы.
        @param fc Заливка.
        @param ec Обводка.
        @param lw Толщина обводки, пт.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, r=r, fc=fc, ec=ec, lw=lw, **props)
        self._c = None

    def mount(self, ax) -> None:
        """!
        @brief Создаёт круг на осях.
        @param ax Оси.
        """
        self._c = Circle((0, 0), 0.1, zorder=self.z)
        ax.add_patch(self._c)
        self.artists = [self._c]

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет круг.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        r = float(self.val("r", t)) * self.sizef(t, ctx, 0.3)
        if a < 0.003 or r <= 1e-4:
            self._c.set_visible(False)
            return
        c = self._c
        c.set_visible(True)
        c.center = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        c.set_radius(r)
        c.set_facecolor(with_alpha(self.val("fc", t), a))
        c.set_edgecolor(with_alpha(self.val("ec", t), a))
        c.set_linewidth(float(self.val("lw", t)) * ctx.k)


class Poly(Actor):
    """!
    @brief Многоугольник по точкам (в координатах относительно x, y).
    """
    DEFAULTS = {"fc": rgba("#ffffff"), "ec": rgba(INK), "lw": 1.0}

    def __init__(self, x: float, y: float, pts: Sequence[Tuple[float, float]], fc="#ffffff",
                 ec=INK, lw: float = 1.0, z: float = 3.0, **props):
        """!
        @brief Создаёт многоугольник.
        @param x Точка привязки.
        @param y Точка привязки.
        @param pts Вершины относительно (x, y).
        @param fc Заливка.
        @param ec Обводка.
        @param lw Толщина обводки.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, fc=fc, ec=ec, lw=lw, **props)
        ## @brief Вершины относительно точки привязки.
        self.pts = np.asarray(pts, dtype=float)
        self._p = None

    def mount(self, ax) -> None:
        """!
        @brief Создаёт Polygon.
        @param ax Оси.
        """
        self._p = Polygon(self.pts, closed=True, zorder=self.z)
        ax.add_patch(self._p)
        self.artists = [self._p]

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет многоугольник.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        if a < 0.003:
            self._p.set_visible(False)
            return
        s = self.sizef(t, ctx)
        X, Y = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        self._p.set_visible(True)
        self._p.set_xy(np.c_[X + self.pts[:, 0] * s, Y + self.pts[:, 1] * s])
        self._p.set_facecolor(with_alpha(self.val("fc", t), a))
        self._p.set_edgecolor(with_alpha(self.val("ec", t), a))
        self._p.set_linewidth(float(self.val("lw", t)) * ctx.k)


class Arrow(Actor):
    """!
    @brief Стрелка (или линия без наконечника), которая умеет «прорисовываться».
    @details Путь — ломаная по точкам pts или, для двух точек и curve != 0,
    дуга (квадратичная кривая Безье; curve > 0 — изгиб влево по ходу).
    Свойства: grow (0..1 — нарисованная доля пути), color, lw, alpha.
    Подпись label ставится у середины пути сбоку (label_off > 0 — слева по
    ходу) и проявляется, когда стрелка нарисована наполовину.
    """
    DEFAULTS = {"grow": 1.0, "color": rgba("#5f6b7a"), "lw": 2.0}

    def __init__(self, pts: Sequence[Tuple[float, float]], color="#5f6b7a", lw: float = 2.0,
                 curve: float = 0.0, head: float = 0.2, label: Optional[str] = None,
                 label_size: float = 11.0, label_off: float = 0.22, label_at: float = 0.5,
                 label_color=None, dashed: bool = False, z: float = 1.5, **props):
        """!
        @brief Создаёт стрелку.
        @param pts Точки пути (две и более).
        @param color Цвет.
        @param lw Толщина, пт.
        @param curve Изгиб дуги для двух точек (доля длины).
        @param head Длина наконечника, единицы (0 — просто линия).
        @param label Подпись или None.
        @param label_size Кегль подписи.
        @param label_off Смещение подписи от линии, единицы.
        @param label_at Положение подписи вдоль пути, доля 0..1.
        @param label_color Цвет подписи (по умолчанию — цвет стрелки).
        @param dashed Пунктир.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, color=color, lw=lw, **props)
        p = np.asarray(pts, dtype=float)
        if len(p) == 2 and curve:
            a, b = p
            d = b - a
            n = np.array([-d[1], d[0]])
            c = (a + b) / 2 + n * curve
            u = np.linspace(0, 1, 40)[:, None]
            p = (1 - u) ** 2 * a + 2 * (1 - u) * u * c + u ** 2 * b
        ## @brief Точки пути (локальные координаты).
        self.path = p
        self.head, self.dashed = head, dashed
        self.label, self.label_size, self.label_off = label, label_size, label_off
        self.label_at = label_at
        self.label_color = rgba(label_color) if label_color is not None else None
        self._line = self._head = self._lab = None
        seg = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
        self._cum = np.r_[0.0, np.cumsum(seg)]

    def points(self) -> List[Tuple[float, float]]:
        """!
        @brief Точки пути (для движения «посылки» вдоль стрелки).
        @return Список (x, y).
        """
        return [tuple(v) for v in self.path]

    def point_at(self, u: float) -> Tuple[float, float]:
        """!
        @brief Точка на пути на доле длины u.
        @param u 0..1.
        @return (x, y) в локальных координатах.
        """
        L = self._cum[-1]
        return (float(np.interp(u * L, self._cum, self.path[:, 0])),
                float(np.interp(u * L, self._cum, self.path[:, 1])))

    def draw(self, t: float, dur: float = 0.7, ease: str = "inout") -> "Arrow":
        """!
        @brief Прорисовка стрелки от начала к концу.
        @param t Начало.
        @param dur Длительность.
        @param ease Сглаживание.
        @return self.
        """
        if "grow" not in self.tweens:
            self.p0["grow"] = 0.0
        return self.to(t, dur, ease, grow=1.0)

    def mount(self, ax) -> None:
        """!
        @brief Создаёт линию, наконечник и подпись.
        @param ax Оси.
        """
        self._line = Line2D([], [], zorder=self.z, solid_capstyle="round",
                            linestyle=(0, (4, 3)) if self.dashed else "-")
        ax.add_line(self._line)
        self._head = Polygon(np.zeros((3, 2)), closed=True, zorder=self.z + 0.01)
        ax.add_patch(self._head)
        self.artists = [self._line, self._head]
        if self.label:
            self._lab = ax.text(0, 0, self.label, ha="center", va="center",
                                zorder=self.z + 2, clip_on=False)
            self.artists.append(self._lab)

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет видимую часть пути.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        g = float(self.val("grow", t))
        if a < 0.003 or g <= 0.002:
            self._hide_all()
            return
        s = ctx.s
        P = np.c_[ctx.ox + s * self.path[:, 0], ctx.oy + s * self.path[:, 1]]
        cum = self._cum * s
        L = cum[-1]
        Lg = g * L
        hl = min(self.head * s * max(0.7, ctx.k ** 0.0), Lg * 0.9) if self.head > 0 else 0.0
        col = self.val("color", t)
        # видимая часть пути
        def cut(length):
            k = int(np.searchsorted(cum, length, side="right"))
            k = max(1, min(k, len(P) - 1))
            seg = cum[k] - cum[k - 1]
            u = 0.0 if seg <= 0 else (length - cum[k - 1]) / seg
            end = P[k - 1] + (P[k] - P[k - 1]) * u
            return np.vstack([P[:k], end]), (P[k] - P[k - 1])
        pts, d = cut(Lg)
        tip = pts[-1]
        line_pts, _ = cut(max(0.0, Lg - hl * 0.7)) if hl > 0 else (pts, d)
        self._line.set_visible(True)
        self._line.set_data(line_pts[:, 0], line_pts[:, 1])
        self._line.set_color(with_alpha(col, a))
        self._line.set_linewidth(float(self.val("lw", t)) * ctx.k)
        if hl > 0:
            n = np.hypot(*d)
            d = d / n if n > 0 else np.array([1.0, 0.0])
            perp = np.array([-d[1], d[0]])
            back = tip - d * hl
            hw = hl * 0.5
            self._head.set_visible(True)
            self._head.set_xy(np.vstack([tip, back + perp * hw, back - perp * hw]))
            self._head.set_facecolor(with_alpha(col, a))
            self._head.set_edgecolor("none")
        else:
            self._head.set_visible(False)
        if self._lab is not None:
            la = a * max(0.0, min(1.0, (g - 0.45) / 0.3))
            if la < 0.003:
                self._lab.set_visible(False)
            else:
                Lm = self.label_at * L
                k = max(1, min(int(np.searchsorted(cum, Lm, side="right")), len(P) - 1))
                seg = cum[k] - cum[k - 1]
                u = 0.0 if seg <= 0 else (Lm - cum[k - 1]) / seg
                m = P[k - 1] + (P[k] - P[k - 1]) * u
                dd = P[k] - P[k - 1]
                n = np.hypot(*dd)
                dd = dd / n if n > 0 else np.array([1.0, 0.0])
                off = np.array([-dd[1], dd[0]]) * self.label_off * s
                self._lab.set_visible(True)
                self._lab.set_position((m[0] + off[0], m[1] + off[1]))
                self._lab.set_fontsize(self.label_size * ctx.k * s)
                lc = self.label_color if self.label_color is not None else col
                self._lab.set_color(with_alpha(lc, la))


class Img(Actor):
    """!
    @brief Картинка-массив (например, настоящая тепловая карта класса).
    @details Свойства: x, y (центр), w, h, alpha. Массив — RGBA (строки
    сверху вниз, как imshow с origin='upper').
    """
    DEFAULTS = {"w": 4.0, "h": 3.0}

    def __init__(self, arr: np.ndarray, x: float, y: float, w: float, h: float,
                 z: float = 1.8, **props):
        """!
        @brief Создаёт картинку.
        @param arr Массив RGBA (n x m x 4) или RGB.
        @param x Центр.
        @param y Центр.
        @param w Ширина.
        @param h Высота.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, x=x, y=y, w=w, h=h, **props)
        ## @brief Массив пикселей.
        self.arr = arr
        self._im = None

    def mount(self, ax) -> None:
        """!
        @brief Создаёт AxesImage.
        @param ax Оси.
        """
        self._im = ax.imshow(self.arr, extent=(0, 1, 0, 1), interpolation="nearest",
                             aspect="auto", zorder=self.z, origin="upper")
        self.artists = [self._im]

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет положение и прозрачность.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        if a < 0.003:
            self._im.set_visible(False)
            return
        s = self.sizef(t, ctx)
        w, h = float(self.val("w", t)) * s, float(self.val("h", t)) * s
        X, Y = ctx.pos(float(self.val("x", t)), float(self.val("y", t)))
        self._im.set_visible(True)
        self._im.set_extent((X - w / 2, X + w / 2, Y - h / 2, Y + h / 2))
        self._im.set_alpha(a)


class Dots(Actor):
    """!
    @brief Облако точек (как scatter на карте этажа) с анимацией появления.
    @details Свойства: pop (0..1 — точки «выпрыгивают» по очереди в
    случайном порядке), tint (0..1 — переход от серого base к своим
    цветам), alpha, scale. Координаты точек — в единицах кадра
    (см. fit_xy()).
    """
    DEFAULTS = {"pop": 1.0, "tint": 1.0}

    def __init__(self, xs: Sequence[float], ys: Sequence[float], colors=None,
                 values: Optional[Sequence[float]] = None, cmap: str = "viridis",
                 vmin: Optional[float] = None, vmax: Optional[float] = None,
                 size: float = 28.0, base="#b8bec8", ec="#000000", lw: float = 0.3,
                 seed: int = 0, z: float = 3.0, **props):
        """!
        @brief Создаёт облако.
        @param xs Координаты x (кадр).
        @param ys Координаты y (кадр).
        @param colors Цвета точек (список) или None.
        @param values Значения для окраски по палитре (вместо colors).
        @param cmap Палитра для values.
        @param vmin Нижняя граница палитры (по умолчанию min(values)).
        @param vmax Верхняя граница палитры.
        @param size Площадь маркера, пт² (как s у scatter).
        @param base Цвет до окраски (tint = 0).
        @param ec Цвет обводки.
        @param lw Толщина обводки.
        @param seed Зерно порядка появления.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(z=z, **props)
        self.xs = np.asarray(xs, dtype=float)
        self.ys = np.asarray(ys, dtype=float)
        n = self.xs.size
        if values is not None:
            v = np.asarray(values, dtype=float)
            lo = float(np.min(v)) if vmin is None else vmin
            hi = float(np.max(v)) if vmax is None else vmax
            u = np.zeros_like(v) if hi == lo else (v - lo) / (hi - lo)
            self.cols = matplotlib.colormaps[cmap](np.clip(u, 0, 1))
        elif colors is not None:
            self.cols = np.array([rgba(c) for c in colors])
        else:
            self.cols = np.tile(rgba("#4c72b0"), (n, 1))
        self.base = np.array(rgba(base))
        self.size, self.ec, self.lw = size, rgba(ec), lw
        rng = np.random.default_rng(seed)
        self._rank = np.empty(n)
        self._rank[rng.permutation(n)] = np.arange(n) / max(1, n)
        self._sc = None

    def mount(self, ax) -> None:
        """!
        @brief Создаёт scatter.
        @param ax Оси.
        """
        self._sc = ax.scatter(self.xs, self.ys, s=self.size, zorder=self.z)
        self.artists = [self._sc]

    def render(self, t: float, ctx: Ctx) -> None:
        """!
        @brief Обновляет размеры, цвета и позиции точек.
        @param t Время.
        @param ctx Контекст.
        """
        a = self.eff_alpha(t, ctx)
        if a < 0.003 or self.xs.size == 0:
            self._sc.set_visible(False)
            return
        pop = float(self.val("pop", t))
        tint = float(self.val("tint", t))
        s = self.sizef(t, ctx)
        local = np.clip((pop - self._rank * 0.8) / 0.2, 0.0, 1.0)
        grow = np.array([_ease_back(u) if u > 0 else 0.0 for u in local]) if pop < 1 else np.ones_like(local)
        X = ctx.ox + ctx.s * self.xs
        Y = ctx.oy + ctx.s * self.ys
        fc = self.base[None, :] * (1 - tint) + self.cols * tint
        fc = fc.copy()
        fc[:, 3] = a * np.minimum(1.0, local * 2)
        ec = np.tile(self.ec, (len(fc), 1))
        ec[:, 3] = fc[:, 3]
        sc = self._sc
        sc.set_visible(True)
        sc.set_offsets(np.c_[X, Y])
        sc.set_sizes(self.size * (ctx.k * s) ** 2 * np.maximum(grow, 0.0))
        sc.set_facecolors(fc)
        sc.set_edgecolors(ec)
        sc.set_linewidths(self.lw * ctx.k)

    def pop_in(self, t: float, dur: float = 1.5) -> "Dots":
        """!
        @brief Точки появляются по одной в случайном порядке.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        if "pop" not in self.tweens:
            self.p0["pop"] = 0.0
        return self.to(t, dur, "linear", pop=1.0)

    def colorize(self, t: float, dur: float = 1.0) -> "Dots":
        """!
        @brief Переход от серого к своим цветам.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        if "tint" not in self.tweens:
            self.p0["tint"] = 0.0
        return self.to(t, dur, "inout", tint=1.0)


# ----------------------------------------------------------------------------
# Составные акторы
# ----------------------------------------------------------------------------

class Box(Group):
    """!
    @brief Плашка: прямоугольник с заголовком и необязательной подписью снизу.
    @details Цвета берутся по роли kind из PALETTE (view, controller,
    model, lib, math, data, token, event, code, plain). Доступ к частям:
    box.rect (Rect), box.label (Text), box.sub (Text или None).
    Координаты x, y — центр плашки.
    """

    def __init__(self, x: float, y: float, w: float, h: float, title: str = "",
                 sub: Optional[str] = None, kind: str = "lib", size: float = 13.0,
                 sub_size: float = 9.5, fc=None, ec=None, lw: float = 1.6, r: float = 0.14,
                 weight: str = "bold", mono: bool = False, sub_mono: bool = True,
                 color=None, z: float = 2.0, **props):
        """!
        @brief Создаёт плашку.
        @param x Центр.
        @param y Центр.
        @param w Ширина.
        @param h Высота.
        @param title Заголовок.
        @param sub Подпись под заголовком (например, имя файла) или None.
        @param kind Роль (цвета из PALETTE).
        @param size Кегль заголовка.
        @param sub_size Кегль подписи.
        @param fc Заливка (вместо цвета роли).
        @param ec Обводка (вместо цвета роли).
        @param lw Толщина обводки.
        @param r Скругление.
        @param weight Насыщенность заголовка.
        @param mono Заголовок моноширинным шрифтом.
        @param sub_mono Подпись моноширинным шрифтом.
        @param color Цвет заголовка (по умолчанию — тёмный).
        @param z Порядок наложения.
        @param props Прочие свойства группы (alpha, scale…).
        """
        super().__init__(x=x, y=y, z=z, **props)
        pf, pe = PALETTE.get(kind, PALETTE["plain"])
        ## @brief Прямоугольник.
        self.rect = self.add(Rect(0, 0, w, h, fc=fc or pf, ec=ec or pe, lw=lw, r=r, z=z))
        ty = 0.0
        if sub:
            ty = h * 0.16
        ## @brief Заголовок.
        self.label = self.add(Text(0, ty, title, size=size, weight=weight, mono=mono,
                                   color=color or INK, z=z + 0.5))
        ## @brief Подпись или None.
        self.sub = None
        if sub:
            self.sub = self.add(Text(0, -h * 0.24, sub, size=sub_size, mono=sub_mono,
                                     color=MUTED, z=z + 0.5))
        self._w, self._h = w, h

    def glow(self, t: float, dur: float = 0.35) -> "Box":
        """!
        @brief Включает оранжевую подсветку плашки.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        self.rect.glow(t, dur)
        return self

    def unglow(self, t: float, dur: float = 0.35) -> "Box":
        """!
        @brief Выключает подсветку.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        self.rect.unglow(t, dur)
        return self

    def lit(self, t0: float, t1: float) -> "Box":
        """!
        @brief Подсветка на отрезке времени [t0, t1].
        @param t0 Включить.
        @param t1 Выключить.
        @return self.
        """
        self.rect.glow(t0)
        self.rect.unglow(t1)
        return self

    def qa(self, renderer) -> List[str]:
        """!
        @brief Проверяет, что заголовок и подпись помещаются в плашку.
        @param renderer Рендерер.
        @return Замечания.
        """
        out = []
        p = self.rect._patch
        if p is None or not p.get_visible():
            return out
        rb = p.get_window_extent(renderer)
        for tx in (self.label, self.sub):
            if tx is None or tx._t is None or not tx._t.get_visible():
                continue
            if mcolors.to_rgba(tx._t.get_color())[3] < 0.4:
                continue
            tb = tx._t.get_window_extent(renderer)
            if tb.width > rb.width - 2 or tb.height > rb.height + 1:
                out.append("текст не помещается в плашку: «%s»" % tx._t.get_text()[:50])
        return out


class Token(Box):
    """!
    @brief «Посылка» с данными: жёлтая плашка с моноширинным текстом.
    @details Ширина и высота подбираются по тексту автоматически (если не
    заданы). Обычно летает по стрелкам: token.show(t).along(t, 1.2, arrow.points()).
    """

    def __init__(self, x: float, y: float, text: str, size: float = 11.0, kind: str = "token",
                 w: Optional[float] = None, h: Optional[float] = None, mono: bool = True,
                 weight: str = "normal", z: float = 6.0, **props):
        """!
        @brief Создаёт посылку.
        @param x Центр.
        @param y Центр.
        @param text Содержимое (может быть многострочным).
        @param size Кегль.
        @param kind Роль (цвета).
        @param w Ширина (None — по тексту).
        @param h Высота (None — по тексту).
        @param mono Моноширинный шрифт.
        @param weight Насыщенность.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        tw, th = measure(text, size, mono=mono, weight=weight)
        w = w if w is not None else tw + 0.34
        h = h if h is not None else max(0.38, th + 0.2)
        super().__init__(x, y, w, h, text, kind=kind, size=size, weight=weight, mono=mono,
                         lw=1.3, r=0.1, z=z, **props)


class Button(Box):
    """!
    @brief Кнопка окна-макета; press() показывает нажатие.
    """

    def __init__(self, x: float, y: float, text: str, w: Optional[float] = None,
                 h: float = 0.36, size: float = 10.0, z: float = 3.0, **props):
        """!
        @brief Создаёт кнопку.
        @param x Центр.
        @param y Центр.
        @param text Надпись.
        @param w Ширина (None — по тексту).
        @param h Высота.
        @param size Кегль.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        tw, _ = measure(text, size)
        w = w if w is not None else tw + 0.32
        super().__init__(x, y, w, h, text, kind="plain", size=size, weight="normal",
                         fc="#f7f7f8", ec="#a9afb7", lw=1.0, r=0.07, z=z, **props)

    def press(self, t: float) -> "Button":
        """!
        @brief Анимация нажатия: кнопка «проседает» и мигает голубым.
        @param t Момент нажатия.
        @return self.
        """
        self.to(t, 0.09, "out", scale=0.9)
        self.to(t + 0.1, 0.2, "out", scale=1.0)
        self.rect.to(t, 0.08, "out", fc="#bcd7ff")
        self.rect.to(t + 0.35, 0.4, "inout", fc="#f7f7f8")
        return self


class Window(Group):
    """!
    @brief Макет окна программы: рамка, полоса заголовка с тремя кружками
    (как в macOS) и заголовок. Внутрь добавляются кнопки, списки, надписи и
    картинки в координатах относительно центра окна.
    """
    ## @brief Высота полосы заголовка.
    BAR = 0.42

    def __init__(self, x: float, y: float, w: float, h: float, title: str = "",
                 size: float = 10.0, z: float = 1.0, **props):
        """!
        @brief Создаёт окно.
        @param x Центр.
        @param y Центр.
        @param w Ширина.
        @param h Высота.
        @param title Заголовок окна.
        @param size Кегль заголовка.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(x=x, y=y, z=z, **props)
        self.w, self.h = w, h
        ## @brief Рамка окна.
        self.frame = self.add(Rect(0, 0, w, h, fc="#ffffff", ec="#9aa1aa", lw=1.2, r=0.12, z=z))
        self.add(Rect(0, h / 2 - self.BAR / 2, w, self.BAR, fc="#ececee", ec="#9aa1aa",
                      lw=1.0, r=0.12, z=z + 0.01))
        for i, c in enumerate(("#ff5f57", "#febc2e", "#28c840")):
            self.add(Dot(-w / 2 + 0.22 + i * 0.2, h / 2 - self.BAR / 2, 0.06, fc=c, z=z + 0.05))
        ## @brief Заголовок окна.
        self.title = self.add(Text(0, h / 2 - self.BAR / 2, title, size=size, color="#3b4250",
                                   z=z + 0.1))

    def top(self) -> float:
        """!
        @brief Локальная координата y верхнего края области под заголовком.
        @return y.
        """
        return self.h / 2 - self.BAR

    def body(self) -> Tuple[float, float, float, float]:
        """!
        @brief Рабочая область окна в локальных координатах.
        @return (x0, y0, x1, y1).
        """
        return (-self.w / 2 + 0.1, -self.h / 2 + 0.1, self.w / 2 - 0.1, self.top() - 0.06)

    def button(self, text: str, rx: float, ry: float, w: Optional[float] = None,
               h: float = 0.36, size: float = 10.0) -> Button:
        """!
        @brief Добавляет кнопку.
        @param text Надпись.
        @param rx Центр относительно центра окна.
        @param ry Центр относительно центра окна.
        @param w Ширина (None — по тексту).
        @param h Высота.
        @param size Кегль.
        @return Кнопка.
        """
        return self.add(Button(rx, ry, text, w=w, h=h, size=size, z=self.z + 0.3))

    def combo(self, value: str, rx: float, ry: float, w: float = 1.0, h: float = 0.36,
              size: float = 10.0) -> Box:
        """!
        @brief Добавляет выпадающий список (значение и треугольник ▾).
        @param value Текущее значение.
        @param rx Центр.
        @param ry Центр.
        @param w Ширина.
        @param h Высота.
        @param size Кегль.
        @return Плашка; текст значения — box.label.
        """
        b = self.add(Box(rx, ry, w, h, value + "  ▾", kind="plain", size=size,
                         weight="normal", fc="#ffffff", ec="#a9afb7", lw=1.0, r=0.06,
                         z=self.z + 0.3))
        return b

    def label(self, text: str, rx: float, ry: float, size: float = 10.0, ha: str = "left",
              color=INK, mono: bool = False) -> Text:
        """!
        @brief Добавляет надпись.
        @param text Текст.
        @param rx Позиция.
        @param ry Позиция.
        @param size Кегль.
        @param ha Выравнивание.
        @param color Цвет.
        @param mono Моноширинный.
        @return Надпись.
        """
        return self.add(Text(rx, ry, text, size=size, ha=ha, color=color, mono=mono,
                             z=self.z + 0.3))


class Cursor(Group):
    """!
    @brief Курсор мыши с «волной» при клике. x, y — кончик стрелки.
    """

    def __init__(self, x: float, y: float, z: float = 20.0, **props):
        """!
        @brief Создаёт курсор.
        @param x Кончик.
        @param y Кончик.
        @param z Порядок наложения (поверх всего).
        @param props Прочие свойства.
        """
        super().__init__(x=x, y=y, z=z, **props)
        ## @brief Волна клика.
        self.ripple = self.add(Dot(0, 0, 0.05, fc="none", ec=HILITE, lw=2.4, z=z, alpha=0.0))
        pts = [(0, 0), (0, -0.46), (0.11, -0.35), (0.19, -0.53), (0.26, -0.5),
               (0.18, -0.32), (0.33, -0.32)]
        ## @brief Стрелка курсора.
        self.arrow = self.add(Poly(0, 0, pts, fc="#ffffff", ec="#111111", lw=1.2, z=z + 0.1))

    def click(self, t: float) -> "Cursor":
        """!
        @brief Клик: курсор «нажимает», от кончика расходится кольцо.
        @param t Момент клика.
        @return self.
        """
        self.ripple.set(t, alpha=1.0, r=0.05)
        self.ripple.to(t, 0.5, "out", r=0.45, alpha=0.0)
        self.arrow.to(t, 0.08, "out", scale=0.85)
        self.arrow.to(t + 0.1, 0.15, "out", scale=1.0)
        return self

    def go(self, t: float, dur: float, x: float, y: float) -> "Cursor":
        """!
        @brief Плавно ведёт курсор в точку.
        @param t Начало.
        @param dur Длительность.
        @param x Цель.
        @param y Цель.
        @return self.
        """
        return self.move(t, dur, x=x, y=y, ease="inout")


class Table(Group):
    """!
    @brief Таблица с ячейками-прямоугольниками.
    @details (x, y) — левый верхний угол. Ячейка (r, c): table.rect(r, c),
    table.text(r, c); r = -1 — шапка (если задана). Методы подсветки и
    поочерёдного появления строк — ниже.
    """

    def __init__(self, x: float, y: float, cols: Sequence[float], rows: Sequence[Sequence[str]],
                 header: Optional[Sequence[str]] = None, row_h: float = 0.4, size: float = 10.5,
                 mono: bool = True, align: Optional[Sequence[str]] = None, fc="#ffffff",
                 head_fc="#eef1f5", ec="#c3c9d1", z: float = 2.0, **props):
        """!
        @brief Создаёт таблицу.
        @param x Левый край.
        @param y Верхний край.
        @param cols Ширины столбцов.
        @param rows Строки (списки строк).
        @param header Заголовки столбцов или None.
        @param row_h Высота строки.
        @param size Кегль.
        @param mono Моноширинный шрифт ячеек.
        @param align Выравнивание по столбцам: 'l' | 'c' | 'r'.
        @param fc Заливка ячеек.
        @param head_fc Заливка шапки.
        @param ec Цвет сетки.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(x=x, y=y, z=z, **props)
        self.cols = list(cols)
        self.row_h = row_h
        self.align = list(align) if align else ["c"] * len(self.cols)
        self._cells: Dict[Tuple[int, int], Tuple[Rect, Text]] = {}
        x_left = np.r_[0.0, np.cumsum(self.cols)]
        start = 0
        if header is not None:
            for c, s in enumerate(header):
                self._cell(-1, c, s, x_left[c], 0.0, head_fc, ec, size, False, "bold", z)
            start = 1
        for r, row in enumerate(rows):
            for c, s in enumerate(row):
                self._cell(r, c, s, x_left[c], -(r + start) * row_h, fc, ec, size, mono,
                           "normal", z)
        self.n_rows = len(rows)
        ## @brief Полная ширина таблицы.
        self.width = float(x_left[-1])
        ## @brief Полная высота таблицы.
        self.height = (len(rows) + start) * row_h

    def _cell(self, r: int, c: int, s: str, x0: float, ytop: float, fc, ec, size: float,
              mono: bool, weight: str, z: float) -> None:
        """!
        @brief Создаёт одну ячейку.
        @param r Строка (-1 — шапка).
        @param c Столбец.
        @param s Текст.
        @param x0 Левый край.
        @param ytop Верхний край.
        @param fc Заливка.
        @param ec Обводка.
        @param size Кегль.
        @param mono Моноширинный.
        @param weight Насыщенность.
        @param z Порядок наложения.
        """
        w = self.cols[c]
        rect = self.add(Rect(x0, ytop, w, self.row_h, fc=fc, ec=ec, lw=0.8, r=0.0,
                             anchor="tl", z=z))
        al = self.align[c]
        tx = x0 + (0.1 if al == "l" else w - 0.1 if al == "r" else w / 2)
        ha = {"l": "left", "r": "right"}.get(al, "center")
        text = self.add(Text(tx, ytop - self.row_h / 2, s, size=size, mono=mono, ha=ha,
                             weight=weight, z=z + 0.5))
        self._cells[(r, c)] = (rect, text)

    def rect(self, r: int, c: int) -> Rect:
        """!
        @brief Прямоугольник ячейки.
        @param r Строка (-1 — шапка).
        @param c Столбец.
        @return Rect.
        """
        return self._cells[(r, c)][0]

    def text(self, r: int, c: int) -> Text:
        """!
        @brief Надпись ячейки.
        @param r Строка (-1 — шапка).
        @param c Столбец.
        @return Text.
        """
        return self._cells[(r, c)][1]

    def row_center(self, r: int) -> Tuple[float, float]:
        """!
        @brief Центр строки в координатах родителя таблицы.
        @param r Строка.
        @return (x, y).
        """
        start = 1 if (-1, 0) in self._cells else 0
        return (float(self.p0["x"]) + self.width / 2,
                float(self.p0["y"]) - (r + start + 0.5) * self.row_h)

    def cell_center(self, r: int, c: int) -> Tuple[float, float]:
        """!
        @brief Центр ячейки в координатах родителя таблицы.
        @param r Строка.
        @param c Столбец.
        @return (x, y).
        """
        start = 1 if (-1, 0) in self._cells else 0
        x_left = float(np.sum(self.cols[:c]))
        return (float(self.p0["x"]) + x_left + self.cols[c] / 2,
                float(self.p0["y"]) - (r + start + 0.5) * self.row_h)

    def highlight_row(self, t: float, r: int, color="#ffe8a3", dur: float = 0.3) -> "Table":
        """!
        @brief Плавно перекрашивает строку.
        @param t Начало.
        @param r Строка.
        @param color Цвет.
        @param dur Длительность.
        @return self.
        """
        for c in range(len(self.cols)):
            if (r, c) in self._cells:
                self.rect(r, c).to(t, dur, "inout", fc=color)
        return self

    def highlight_col(self, t: float, c: int, color="#ffe8a3", dur: float = 0.3,
                      with_header: bool = True) -> "Table":
        """!
        @brief Плавно перекрашивает столбец.
        @param t Начало.
        @param c Столбец.
        @param color Цвет.
        @param dur Длительность.
        @param with_header Красить и шапку.
        @return self.
        """
        for (r, cc), (rect, _) in self._cells.items():
            if cc == c and (r >= 0 or with_header):
                rect.to(t, dur, "inout", fc=color)
        return self

    def show_rows(self, t: float, step: float = 0.12, dur: float = 0.35) -> "Table":
        """!
        @brief Шапка появляется в момент t, строки — по очереди с шагом step.
        @param t Начало.
        @param step Пауза между строками.
        @param dur Длительность появления строки.
        @return self.
        """
        for (r, c), (rect, text) in self._cells.items():
            tt = t if r < 0 else t + (r + 1) * step
            rect.show(tt, dur)
            text.show(tt, dur)
        return self

    def set_text(self, t: float, r: int, c: int, s: str, dur: float = 0.3) -> "Table":
        """!
        @brief Меняет текст ячейки с мерцанием.
        @param t Начало.
        @param r Строка.
        @param c Столбец.
        @param s Новый текст.
        @param dur Длительность.
        @return self.
        """
        self.text(r, c).change(t, s, dur)
        return self


class HeatGrid(Group):
    """!
    @brief Сетка цветных ячеек (кусок тепловой карты или матрицы чисел).
    @details (x, y) — левый верхний угол. values — 2D-массив; NaN рисуется
    серым (как «не обнаружен» в heatmap). Ячейки умеют менять цвет,
    подписи и переставляться строками/столбцами — так видно, как
    сортировка меняет картинку. Номера row/col в методах — исходные номера
    строк и столбцов массива, независимо от текущей перестановки.
    """

    def __init__(self, x: float, y: float, values: np.ndarray, cw: float = 0.55,
                 ch: float = 0.42, cmap: str = "viridis", vmin: float = -104.0,
                 vmax: float = 0.0, labels=None, fmt: str = "{:.0f}", size: float = 9.0,
                 ec="#ffffff", lw: float = 1.0, bad=BAD_GRAY, z: float = 2.0, **props):
        """!
        @brief Создаёт сетку.
        @param x Левый край.
        @param y Верхний край.
        @param values Значения (n x m), NaN — серый.
        @param cw Ширина ячейки.
        @param ch Высота ячейки.
        @param cmap Палитра.
        @param vmin Нижняя граница палитры.
        @param vmax Верхняя граница палитры.
        @param labels None — без подписей; True — подписать значения по fmt;
               2D-массив строк — свои подписи.
        @param fmt Формат подписи числа.
        @param size Кегль подписей.
        @param ec Цвет линий сетки.
        @param lw Толщина линий.
        @param bad Цвет NaN.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(x=x, y=y, z=z, **props)
        v = np.asarray(values, dtype=float)
        self.n, self.m = v.shape
        self.cw, self.ch = cw, ch
        self.cmap, self.vmin, self.vmax, self.bad = cmap, vmin, vmax, bad
        self.fmt = fmt
        self._rect: Dict[Tuple[int, int], Rect] = {}
        self._text: Dict[Tuple[int, int], Text] = {}
        ## @brief Текущая позиция (строка на экране) каждой исходной строки.
        self.row_pos = np.arange(self.n)
        ## @brief Текущая позиция каждого исходного столбца.
        self.col_pos = np.arange(self.m)
        for i in range(self.n):
            for j in range(self.m):
                fc = self.color_of(v[i, j])
                self._rect[(i, j)] = self.add(Rect(j * cw, -i * ch, cw, ch, fc=fc, ec=ec, lw=lw,
                                                   r=0.0, anchor="tl", z=z))
                lab = None
                if labels is True:
                    lab = "" if math.isnan(v[i, j]) else fmt.format(v[i, j])
                elif labels is not None:
                    lab = str(labels[i][j])
                if lab is not None:
                    self._text[(i, j)] = self.add(Text(j * cw + cw / 2, -i * ch - ch / 2, lab,
                                                       size=size, mono=True, color=ink_on(fc),
                                                       z=z + 0.5))

    def color_of(self, value: float):
        """!
        @brief Цвет значения в палитре сетки.
        @param value Число или NaN.
        @return RGBA.
        """
        return cmap_color(value, self.cmap, self.vmin, self.vmax, self.bad)

    def cell(self, r: int, c: int) -> Rect:
        """!
        @brief Прямоугольник ячейки.
        @param r Исходная строка.
        @param c Исходный столбец.
        @return Rect.
        """
        return self._rect[(r, c)]

    def label(self, r: int, c: int) -> Optional[Text]:
        """!
        @brief Подпись ячейки (если есть).
        @param r Исходная строка.
        @param c Исходный столбец.
        @return Text или None.
        """
        return self._text.get((r, c))

    def cell_center(self, r: int, c: int) -> Tuple[float, float]:
        """!
        @brief Центр ячейки в координатах родителя сетки (по текущей перестановке).
        @param r Исходная строка.
        @param c Исходный столбец.
        @return (x, y).
        """
        return (float(self.p0["x"]) + (self.col_pos[c] + 0.5) * self.cw,
                float(self.p0["y"]) - (self.row_pos[r] + 0.5) * self.ch)

    def set_values(self, t: float, values: np.ndarray, dur: float = 0.6,
                   labels=None) -> "HeatGrid":
        """!
        @brief Плавно перекрашивает все ячейки под новые значения.
        @param t Начало.
        @param values Новые значения (n x m), NaN — серый.
        @param dur Длительность.
        @param labels None — подписи не трогать; True — подписать по fmt;
               2D-массив строк — свои подписи.
        @return self.
        """
        v = np.asarray(values, dtype=float)
        for (i, j), rect in self._rect.items():
            fc = self.color_of(v[i, j])
            rect.to(t, dur, "inout", fc=fc)
            tx = self._text.get((i, j))
            if tx is not None:
                tx.to(t, dur, "inout", color=ink_on(fc))
                if labels is True:
                    tx.change(t, "" if math.isnan(v[i, j]) else self.fmt.format(v[i, j]), dur)
                elif labels is not None:
                    tx.change(t, str(labels[i][j]), dur)
        return self

    def reorder_rows(self, t: float, order: Sequence[int], dur: float = 1.0) -> "HeatGrid":
        """!
        @brief Переставляет строки: order — исходные номера сверху вниз.
        @param t Начало.
        @param order Новый порядок (перестановка 0..n-1).
        @param dur Длительность.
        @return self.
        """
        for pos, i in enumerate(order):
            self.row_pos[i] = pos
            for j in range(self.m):
                self._rect[(i, j)].move(t, dur, y=-pos * self.ch)
                if (i, j) in self._text:
                    self._text[(i, j)].move(t, dur, y=-pos * self.ch - self.ch / 2)
        return self

    def reorder_cols(self, t: float, order: Sequence[int], dur: float = 1.0) -> "HeatGrid":
        """!
        @brief Переставляет столбцы: order — исходные номера слева направо.
        @param t Начало.
        @param order Новый порядок.
        @param dur Длительность.
        @return self.
        """
        for pos, j in enumerate(order):
            self.col_pos[j] = pos
            for i in range(self.n):
                self._rect[(i, j)].move(t, dur, x=pos * self.cw)
                if (i, j) in self._text:
                    self._text[(i, j)].move(t, dur, x=pos * self.cw + self.cw / 2)
        return self

    def show_cells(self, t: float, dur: float = 0.8, by: str = "row") -> "HeatGrid":
        """!
        @brief Ячейки проявляются волной (по строкам или столбцам).
        @param t Начало.
        @param dur Длительность всей волны.
        @param by 'row' — сверху вниз, 'col' — слева направо.
        @return self.
        """
        n = self.n if by == "row" else self.m
        for (i, j), rect in self._rect.items():
            k = i if by == "row" else j
            tt = t + dur * 0.7 * k / max(1, n - 1)
            rect.show(tt, dur * 0.3 + 0.05)
            if (i, j) in self._text:
                self._text[(i, j)].show(tt, dur * 0.3 + 0.05)
        return self


class Bars(Group):
    """!
    @brief Столбиковая диаграмма. (x, y) — левый нижний угол области графика.
    @details bar(i) — Rect столбика (anchor 'bottom'); grow() — рост от нуля;
    morph() — плавная смена значений.
    """

    def __init__(self, x: float, y: float, w: float, h: float, values: Sequence[float],
                 vmax: Optional[float] = None, color="#4c72b0", colors=None, gap: float = 0.15,
                 ec="none", baseline: bool = True, z: float = 2.0, **props):
        """!
        @brief Создаёт диаграмму.
        @param x Левый край.
        @param y Нижний край (ось).
        @param w Ширина области.
        @param h Высота, соответствующая vmax.
        @param values Значения (неотрицательные).
        @param vmax Максимум шкалы (по умолчанию — максимум значений).
        @param color Цвет столбиков.
        @param colors Цвета по столбикам (вместо color).
        @param gap Доля промежутка между столбиками.
        @param ec Обводка.
        @param baseline Рисовать ось.
        @param z Порядок наложения.
        @param props Прочие свойства.
        """
        super().__init__(x=x, y=y, z=z, **props)
        v = [float(a) for a in values]
        self.n = len(v)
        self.vmax = float(vmax) if vmax is not None else (max(v) if v and max(v) > 0 else 1.0)
        self.w, self.h = w, h
        self.bw = w / max(1, self.n)
        self._bars: List[Rect] = []
        for i, val in enumerate(v):
            c = colors[i] if colors is not None else color
            self._bars.append(self.add(Rect((i + 0.5) * self.bw, 0, self.bw * (1 - gap),
                                            self.height_of(val), fc=c, ec=ec, lw=0.6, r=0.0,
                                            anchor="bottom", z=z)))
        if baseline:
            self.add(Arrow([(0, 0), (w, 0)], color="#7a828c", lw=1.0, head=0, z=z + 0.1))

    def height_of(self, v: float) -> float:
        """!
        @brief Высота столбика для значения.
        @param v Значение.
        @return Высота, единицы.
        """
        return max(0.0, float(v)) / self.vmax * self.h

    def bar(self, i: int) -> Rect:
        """!
        @brief Столбик № i.
        @param i Номер.
        @return Rect.
        """
        return self._bars[i]

    def bar_top(self, i: int) -> Tuple[float, float]:
        """!
        @brief Середина верхнего края столбика (по начальному значению), в
        координатах родителя диаграммы.
        @param i Номер.
        @return (x, y).
        """
        b = self._bars[i]
        return (float(self.p0["x"]) + (i + 0.5) * self.bw, float(self.p0["y"]) + float(b.p0["h"]))

    def grow(self, t: float, dur: float = 0.9, stagger: float = 0.0) -> "Bars":
        """!
        @brief Столбики вырастают от нуля.
        @param t Начало.
        @param dur Длительность роста одного столбика.
        @param stagger Сдвиг старта соседних столбиков, с.
        @return self.
        """
        for i, b in enumerate(self._bars):
            target = float(b.p0["h"])
            if "h" not in b.tweens:
                b.p0["h"] = 0.0
            b.to(t + i * stagger, dur, "out", h=target)
        return self

    def morph(self, t: float, values: Sequence[float], dur: float = 0.8) -> "Bars":
        """!
        @brief Плавно меняет высоты столбиков.
        @param t Начало.
        @param values Новые значения.
        @param dur Длительность.
        @return self.
        """
        for b, v in zip(self._bars, values):
            b.to(t, dur, "inout", h=self.height_of(v))
        return self


# ----------------------------------------------------------------------------
# Сцена
# ----------------------------------------------------------------------------

class Scene:
    """!
    @brief Одна сцена презентации.

    @details Наследник задаёт chapter и title и переопределяет build(), где
    создаёт акторов через self.add(...) и расписывает их анимацию. Внизу
    кадра — подписи self.say(...) простым языком, вверху справа — плашка
    self.code(...) «где это в коде». Длительность сцены — момент окончания
    последней анимации плюс пауза, если build() не задал self.duration.
    Пример:
    @code
    class Hello(Scene):
        chapter = "Пример"
        title = "Привет"
        def build(self):
            b = self.add(Box(8, 4.5, 3, 1, "ViewerModel", sub="models.py", kind="model"))
            b.show(0.5).pulse(1.5)
            self.say(0.5, 3.0, "Это модель: она помнит, что выбрал пользователь.")
    @endcode
    """
    ## @brief Название части (показывается мелко над заголовком).
    chapter = ""
    ## @brief Заголовок сцены.
    title = ""
    ## @brief Длительность плавного перехода между сценами, с.
    FADE = 0.35

    def __init__(self, ex, index: int = 0, count: int = 1):
        """!
        @brief Создаёт сцену и сразу строит её анимацию.
        @param ex Примеры данных (samples.Examples).
        @param index Номер сцены (с 0).
        @param count Всего сцен.
        """
        ## @brief Примеры данных.
        self.ex = ex
        ## @brief Номер сцены.
        self.index = index
        ## @brief Всего сцен.
        self.count = count
        ## @brief Корневая группа.
        self.root = Group()
        ## @brief Длительность, с (None — посчитать автоматически).
        self.duration: Optional[float] = None
        ## @brief Плавный вход в начале сцены.
        self.fade_in = index > 0
        ## @brief Плавный выход в конце сцены.
        self.fade_out = index < count - 1
        self._captions: List[Tuple[float, float]] = []
        self._header()
        self.build()
        if self.duration is None:
            self.duration = round(self.root.end() + 1.2, 2)

    # ----------------------------- для авторов ---------------------------
    def build(self) -> None:
        """!
        @brief Создаёт акторов и расписывает анимацию (переопределяется).
        """

    def add(self, actor: Actor) -> Actor:
        """!
        @brief Добавляет актора в сцену.
        @param actor Актор.
        @return Тот же актор.
        """
        return self.root.add(actor)

    def say(self, t0: float, t1: float, text: str, size: float = 15.0) -> Text:
        """!
        @brief Подпись для зрителя внизу кадра на отрезке [t0, t1].
        @details Текст переносится по словам (не больше двух строк при
        обычной длине). Подписи не должны перекрываться по времени.
        @param t0 Появление.
        @param t1 Исчезновение.
        @param text Текст простым языком.
        @param size Кегль.
        @return Надпись.
        """
        lines = textwrap.wrap(text, width=int(96 * 15.0 / size))
        tx = self.add(Text(W / 2, 0.58, "\n".join(lines), size=size, color="#16324f", z=30))
        tx.show(t0, 0.35)
        tx.hide(max(t0 + 0.4, t1 - 0.3), 0.3)
        self._captions.append((t0, t1))
        return tx

    def code(self, t0: float, t1: float, where: str) -> Box:
        """!
        @brief Плашка «где в коде» в правом верхнем углу на отрезке [t0, t1].
        @details Если плашка налезла бы на заголовок сцены, кегль уменьшается
        (до 9), а при необходимости убирается приставка «где в коде:».
        @param t0 Появление.
        @param t1 Исчезновение.
        @param where Например 'heatmap.py · ClassHeatmapBuilder.build()'.
        @return Плашка.
        """
        room = W - 0.3 - (0.35 + measure(self.title, 19, weight="bold")[0] + 0.25)
        variants = [("где в коде:  " + where, sz) for sz in (10.5, 9.5, 9.0)]
        variants += [(where, sz) for sz in (10.5, 9.5, 9.0)]
        text, size = variants[-1]
        for cand, sz in variants:              # не налезать на заголовок сцены
            if measure(cand, sz, mono=True)[0] + 0.4 <= room:
                text, size = cand, sz
                break
        w = measure(text, size, mono=True)[0] + 0.4
        chip = self.add(Box(W - 0.3 - w / 2, 8.45, w, 0.44, text, kind="code", size=size,
                            weight="normal", mono=True, lw=1.0, r=0.1, z=25))
        chip.show(t0, 0.3)
        chip.hide(max(t0 + 0.35, t1 - 0.3), 0.3)
        return chip

    def legend(self, x: float, y: float, kinds: Sequence[str] = ("view", "controller", "model",
                                                                  "lib", "math", "data"),
               t: float = 0.0, size: float = 10.0) -> Group:
        """!
        @brief Легенда цветов ролей (строка маленьких плашек).
        @param x Левый край.
        @param y Центр по высоте.
        @param kinds Роли.
        @param t Момент появления.
        @param size Кегль.
        @return Группа легенды.
        """
        g = self.add(Group(x=x, y=y, z=20))
        cx = 0.0
        for k in kinds:
            name = ROLE_NAMES.get(k, k)
            tw, _ = measure(name, size)
            g.add(Rect(cx + 0.18, 0, 0.32, 0.26, fc=PALETTE[k][0], ec=PALETTE[k][1], lw=1.2,
                       r=0.05, z=20))
            g.add(Text(cx + 0.42, 0, name, size=size, ha="left", color=MUTED, z=20))
            cx += 0.5 + tw + 0.35
        g.show(t, 0.5)
        return g

    # ----------------------------- служебное ------------------------------
    def _header(self) -> None:
        """!
        @brief Шапка: название части, заголовок, тонкая линия, фон подписи.
        """
        chap = self.chapter
        if self.count > 1:
            chap = f"{chap}   ·   сцена {self.index + 1} из {self.count}" if chap else \
                f"сцена {self.index + 1} из {self.count}"
        self.add(Text(0.35, 8.74, chap, size=10.5, ha="left", color=MUTED, z=25))
        self.add(Text(0.35, 8.36, self.title, size=19, ha="left", weight="bold", z=25))
        self.add(Arrow([(0.3, 8.0), (W - 0.3, 8.0)], color="#d9dde3", lw=1.0, head=0, z=1))
        self.add(Rect(W / 2, 0.58, W - 0.5, 0.92, fc="#f4f7fb", ec="none", r=0.18, z=0.5))

    def alpha_at(self, t: float) -> float:
        """!
        @brief Прозрачность всей сцены (плавные переходы на краях).
        @param t Время сцены.
        @return 0..1.
        """
        a = 1.0
        if self.fade_in:
            a = min(a, t / self.FADE)
        if self.fade_out:
            a = min(a, (self.duration - t) / self.FADE)
        return max(0.0, min(1.0, a))

    def mount(self, ax) -> None:
        """!
        @brief Создаёт artist-объекты сцены.
        @param ax Оси.
        """
        self.root.mount(ax)

    def unmount(self) -> None:
        """!
        @brief Удаляет artist-объекты сцены.
        """
        self.root.unmount()

    def render(self, t: float, k: float) -> None:
        """!
        @brief Приводит кадр к моменту t.
        @param t Время сцены, с.
        @param k Масштаб шрифтов.
        """
        self.root.render(t, Ctx(k, self.alpha_at(t), 0.0, 0.0, 1.0))

    def signatures(self, t: float, k: float) -> Dict[int, tuple]:
        """!
        @brief Подписи состояний всех листовых акторов в момент t (без отрисовки).
        @param t Время сцены, с.
        @param k Масштаб шрифтов.
        @return Словарь id(актор) -> подпись.
        """
        out: Dict[int, tuple] = {}
        self.root.collect(t, Ctx(k, self.alpha_at(t), 0.0, 0.0, 1.0), out)
        return out


# ----------------------------------------------------------------------------
# Холст и список сцен
# ----------------------------------------------------------------------------

class Stage:
    """!
    @brief Холст презентации: фигура, оси 16 x 9 и смонтированная сцена.
    """

    def __init__(self, fig):
        """!
        @brief Готовит оси во всю фигуру.
        @param fig Фигура matplotlib.
        """
        self.fig = fig
        fig.patch.set_facecolor("#ffffff")
        self.ax = fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.set_axis_off()
        self.ax.set_autoscale_on(False)
        ## @brief Смонтированная сцена.
        self.scene: Optional[Scene] = None
        ## @brief Счётчик монтирований (меняется при смене сцены).
        self.generation = 0
        self._msg = None

    def k(self) -> float:
        """!
        @brief Масштаб шрифтов: текущая ширина фигуры / номинальная.
        @return Множитель.
        """
        return self.fig.get_figwidth() / BASE_FIG_W

    def show(self, scene: Scene, t: float) -> None:
        """!
        @brief Монтирует сцену (если сменилась) и приводит кадр к моменту t.
        @param scene Сцена.
        @param t Время сцены.
        """
        if scene is not self.scene:
            if self.scene is not None:
                self.scene.unmount()
            if self._msg is not None:
                self._msg.remove()
                self._msg = None
            scene.mount(self.ax)
            self.scene = scene
            self.generation += 1
        scene.render(t, self.k())

    def message(self, text: str) -> None:
        """!
        @brief Временное сообщение на пустом холсте (пока готовятся данные).
        @param text Текст.
        """
        if self.scene is not None:
            self.scene.unmount()
            self.scene = None
        if self._msg is not None:
            self._msg.remove()
        self._msg = self.ax.text(W / 2, H / 2, text, ha="center", va="center",
                                 fontsize=16 * self.k(), color=INK)
        self.generation += 1


class LayeredRenderer:
    """!
    @brief Быстрая отрисовка кадров для плеера: неподвижное — в готовом фоне.

    @details Полная перерисовка кадра matplotlib дорогая (десятки мс), а в
    каждый момент движется лишь часть акторов. Поэтому:
    - при «перестройке» определяется множество A — акторы, чьё состояние
      изменится в ближайшие ~2 с (по подписям состояний), плюс неподвижные
      акторы, которые лежат выше движущихся и пересекаются с ними по
      площади (иначе нарушится порядок наложения);
    - всё, кроме A, рисуется один раз и запоминается как фон;
    - в обычном кадре фон восстанавливается, а поверх рисуются только
      акторы из A в правильном порядке наложения.
    Перестройка происходит, если изменился актор вне A, если движущийся
    актор наехал на неподвижного, лежащего выше, или сменились сцена или
    размер окна. Результат совпадает с полной перерисовкой (это проверяет
    verify_layered()).
    """
    ## @brief На сколько секунд вперёд (времени сцены) предсказывать движение.
    LOOKAHEAD = (0.25, 0.6, 1.0, 1.5, 2.0)
    ## @brief Запас при проверке пересечений, пиксели.
    MARGIN = 3.0

    def __init__(self, stage: Stage, canvas):
        """!
        @brief Создаёт отрисовщик.
        @param stage Холст презентации.
        @param canvas Холст matplotlib на базе Agg (TkAgg или Agg).
        """
        self.stage = stage
        self.canvas = canvas
        self.bg = None
        self._gen = -1
        self._k = None
        self.rebuilds = 0
        self.frames = 0

    def invalidate(self) -> None:
        """!
        @brief Сбрасывает фон (следующий кадр — перестройка).
        """
        self.bg = None

    # ----------------------------- служебное ------------------------------
    def _leaf_boxes(self, leaves, renderer) -> np.ndarray:
        """!
        @brief Габариты листовых акторов в пикселях (видимые artist-объекты).
        @param leaves Акторы.
        @param renderer Рендерер.
        @return Массив n x 4: x0, y0, x1, y1 (пустой габарит — NaN).
        """
        out = np.full((len(leaves), 4), np.nan)
        for i, leaf in enumerate(leaves):
            box = None
            for art in leaf.artists:
                if not art.get_visible():
                    continue
                try:
                    bb = art.get_window_extent(renderer)
                except Exception:
                    continue
                if not np.all(np.isfinite([bb.x0, bb.y0, bb.x1, bb.y1])):
                    continue
                box = bb if box is None else type(bb).union([box, bb])
            if box is not None:
                out[i] = (box.x0, box.y0, box.x1, box.y1)
        return out

    @staticmethod
    def _overlap(a: np.ndarray, b: np.ndarray, m: float) -> np.ndarray:
        """!
        @brief Матрица пересечений габаритов a (n x 4) и b (k x 4).
        @param a Габариты.
        @param b Габариты.
        @param m Запас, пиксели.
        @return Логическая матрица n x k.
        """
        if a.size == 0 or b.size == 0:
            return np.zeros((len(a), len(b)), dtype=bool)
        ax0, ay0, ax1, ay1 = (a[:, i][:, None] for i in range(4))
        bx0, by0, bx1, by1 = (b[:, i][None, :] for i in range(4))
        with np.errstate(invalid="ignore"):
            return (ax0 - m < bx1) & (bx0 - m < ax1) & (ay0 - m < by1) & (by0 - m < ay1)

    def _setup_scene(self, scene: Scene) -> None:
        """!
        @brief Списки листовых акторов и порядок наложения для новой сцены.
        @param scene Сцена.
        """
        self.leaves = [a for a in scene.root.walk() if not isinstance(a, Group)]
        order = {id(art): i for i, art in enumerate(self.stage.ax.get_children())}
        lo, hi = [], []
        self._art_rank = {}
        for leaf in self.leaves:
            ranks = []
            for art in leaf.artists:
                r = art.get_zorder() * 1e5 + order.get(id(art), 0)
                self._art_rank[id(art)] = r
                ranks.append(r)
            lo.append(min(ranks) if ranks else 0.0)
            hi.append(max(ranks) if ranks else 0.0)
        self.rank_lo = np.array(lo)
        self.rank_hi = np.array(hi)
        self.bg = None

    def _rebuild(self, scene: Scene, t: float, speed: float) -> None:
        """!
        @brief Перестройка: множество движущихся A, новый фон, кадр.
        @param scene Сцена (уже отрисована на момент t).
        @param t Время сцены.
        @param speed Скорость воспроизведения.
        """
        self.rebuilds += 1
        k = self.stage.k()
        leaves = self.leaves
        n = len(leaves)
        cur = [leaf._sig for leaf in leaves]
        moving = np.zeros(n, dtype=bool)
        future_t = [min(scene.duration, t + d * max(1.0, speed)) for d in self.LOOKAHEAD]
        for tf in future_t:
            sigs = scene.signatures(tf, k)
            for i, leaf in enumerate(leaves):
                if not moving[i] and sigs.get(id(leaf)) != cur[i]:
                    moving[i] = True
        renderer = self.canvas.get_renderer()
        # габариты сейчас и в будущем (для движущихся — заметаемая область)
        boxes = self._leaf_boxes(leaves, renderer)
        if moving.any():
            idx = np.where(moving)[0]
            sweep = boxes[idx].copy()
            for tf in future_t:
                scene.render(tf, k)
                fb = self._leaf_boxes([leaves[i] for i in idx], renderer)
                with np.errstate(invalid="ignore"):
                    sweep[:, 0] = np.fmin(sweep[:, 0], fb[:, 0])
                    sweep[:, 1] = np.fmin(sweep[:, 1], fb[:, 1])
                    sweep[:, 2] = np.fmax(sweep[:, 2], fb[:, 2])
                    sweep[:, 3] = np.fmax(sweep[:, 3], fb[:, 3])
            scene.render(t, k)
            boxes[idx] = sweep
        # замыкание по порядку наложения
        anim = moving.copy()
        while True:
            a_idx = np.where(anim)[0]
            s_idx = np.where(~anim)[0]
            if a_idx.size == 0 or s_idx.size == 0:
                break
            ov = self._overlap(boxes[s_idx], boxes[a_idx], self.MARGIN)
            above = self.rank_hi[s_idx][:, None] > self.rank_lo[a_idx][None, :]
            hit = np.any(ov & above, axis=1)
            if not hit.any():
                break
            anim[s_idx[hit]] = True
        self.anim = anim
        # фон без A
        arts = []
        for i in np.where(anim)[0]:
            arts.extend(leaves[i].artists)
        vis = [a.get_visible() for a in arts]
        for a in arts:
            a.set_visible(False)
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg.draw(self.canvas)
        self.bg = self.canvas.copy_from_bbox(self.stage.fig.bbox)
        for a, v in zip(arts, vis):
            a.set_visible(v)
        self.fg = sorted(arts, key=lambda a: self._art_rank.get(id(a), 0.0))
        for i, leaf in enumerate(leaves):
            leaf._bg_sig = cur[i]
        s_idx = np.where(~anim)[0]
        self.static_idx = s_idx
        self.static_boxes = boxes[s_idx]
        self.static_hi = self.rank_hi[s_idx]
        self.anim_idx = np.where(anim)[0]
        self._k = k
        self._draw_fg()

    def _draw_fg(self) -> None:
        """!
        @brief Рисует акторов A поверх фона и выводит кадр на экран.
        """
        ax = self.stage.ax
        for a in self.fg:
            if a.get_visible():
                ax.draw_artist(a)
        self.canvas.blit(self.stage.fig.bbox)

    # ----------------------------- кадр -----------------------------------
    def frame(self, scene: Scene, t: float, speed: float = 1.0) -> None:
        """!
        @brief Рисует кадр сцены в момент t.
        @param scene Сцена.
        @param t Время сцены.
        @param speed Скорость воспроизведения (для предсказания движения).
        """
        self.frames += 1
        self.stage.show(scene, t)
        if self.stage.generation != self._gen:
            self._gen = self.stage.generation
            self._setup_scene(scene)
        k = self.stage.k()
        if self.bg is None or k != self._k:
            self._rebuild(scene, t, speed)
            return
        leaves = self.leaves
        for i in self.static_idx:
            if leaves[i]._sig != leaves[i]._bg_sig:
                self._rebuild(scene, t, speed)
                return
        if self.anim_idx.size and self.static_idx.size:
            renderer = self.canvas.get_renderer()
            boxes = self._leaf_boxes([leaves[i] for i in self.anim_idx], renderer)
            ov = self._overlap(self.static_boxes, boxes, self.MARGIN)
            above = self.static_hi[:, None] > self.rank_lo[self.anim_idx][None, :]
            if np.any(ov & above):
                self._rebuild(scene, t, speed)
                return
        self.canvas.restore_region(self.bg)
        self._draw_fg()


class Timeline:
    """!
    @brief Сцены, выстроенные одна за другой на общей шкале времени.
    """

    def __init__(self, scenes: Sequence[Scene]):
        """!
        @brief Создаёт шкалу.
        @param scenes Сцены по порядку.
        """
        self.scenes = list(scenes)
        self.starts = []
        acc = 0.0
        for s in self.scenes:
            self.starts.append(acc)
            acc += s.duration
        ## @brief Общая длительность, с.
        self.total = acc

    def locate(self, t: float) -> Tuple[int, float]:
        """!
        @brief Какая сцена идёт в момент t и сколько от её начала.
        @param t Время от начала презентации.
        @return (номер сцены, локальное время).
        """
        t = max(0.0, min(t, self.total))
        i = int(np.searchsorted(self.starts, t, side="right")) - 1
        i = max(0, min(i, len(self.scenes) - 1))
        return i, min(t - self.starts[i], self.scenes[i].duration)


def fmt_time(t: float) -> str:
    """!
    @brief Время в виде мм:сс.
    @param t Секунды.
    @return Строка.
    """
    t = max(0, int(t))
    return f"{t // 60:02d}:{t % 60:02d}"


# ----------------------------------------------------------------------------
# Плеер (Tk)
# ----------------------------------------------------------------------------

class Player:
    """!
    @brief Окно презентации с пультом управления.

    @details Пульт: «|◀ В начало», «◀◀ Сцена» (предыдущая сцена), «−5 с»,
    «▶ Пуск» / «II Пауза», «■ Стоп» (пауза и возврат в начало), «+5 с»,
    «Сцена ▶▶» (следующая), ползунок перемотки по всей презентации, список
    сцен для перехода и скорость 0.25x…3x. Клавиши: Пробел — пуск/пауза,
    ←/→ — ±5 с, PgUp/PgDn — сцены, Home — в начало, +/− — скорость,
    F — во весь экран, Esc — выйти из полноэкранного режима.
    Время идёт по реальным часам, умноженным на скорость, поэтому при
    медленной отрисовке анимация не замедляется, а пропускает кадры.
    """
    ## @brief Доступные скорости.
    SPEEDS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
    ## @brief Желаемая частота кадров.
    FPS = 30

    def __init__(self, title: str, prepare: Callable[[Callable[[str], None]], object],
                 build: Callable[[object], List[Scene]]):
        """!
        @brief Создаёт окно; данные готовятся в фоне, затем строятся сцены.
        @param title Заголовок окна.
        @param prepare Функция подготовки данных (выполняется в фоновом
               потоке); получает функцию для сообщений о ходе работы.
        @param build Функция, строящая сцены по подготовленным данным
               (выполняется в главном потоке).
        """
        import threading
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self.tk, self.ttk = tk, ttk
        self.root = tk.Tk()
        self.root.title(title)
        self.root.geometry("1280x860")
        self.root.minsize(800, 520)

        status = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        status.pack(side=tk.BOTTOM, fill=tk.X)
        bar2 = ttk.Frame(self.root, padding=(8, 2))
        bar2.pack(side=tk.BOTTOM, fill=tk.X)
        bar1 = ttk.Frame(self.root, padding=(8, 4, 8, 0))
        bar1.pack(side=tk.BOTTOM, fill=tk.X)
        self.container = tk.Frame(self.root)
        self.container.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(12.8, 7.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.container)
        self.widget = self.canvas.get_tk_widget()
        self.widget.place(x=0, y=0, width=1280, height=720)
        self.container.bind("<Configure>", self._fit)
        self.stage = Stage(self.fig)
        ## @brief Быстрая послойная отрисовка кадров.
        self.layered = LayeredRenderer(self.stage, self.canvas)

        # --- ползунок и время
        self.pos_var = tk.DoubleVar(value=0.0)
        self.scale = ttk.Scale(bar1, from_=0.0, to=1.0, orient=tk.HORIZONTAL,
                               variable=self.pos_var, command=self._on_scale)
        self.scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.time_var = tk.StringVar(value="00:00 / 00:00")
        ttk.Label(bar1, textvariable=self.time_var, width=14, anchor="e").pack(side=tk.RIGHT)

        # --- кнопки
        def btn(text, cmd, width=None):
            b = ttk.Button(bar2, text=text, command=cmd, width=width)
            b.pack(side=tk.LEFT, padx=2)
            return b
        btn("|◀ В начало", self.home)
        btn("◀◀ Сцена", self.prev_scene)
        btn("−5 с", lambda: self.seek(self.t - 5))
        self.play_btn = btn("▶ Пуск", self.toggle, width=10)
        btn("■ Стоп", self.stop)
        btn("+5 с", lambda: self.seek(self.t + 5))
        btn("Сцена ▶▶", self.next_scene)
        ttk.Label(bar2, text="Скорость:").pack(side=tk.LEFT, padx=(14, 2))
        self.speed_var = tk.StringVar(value="1×")
        sp = ttk.Combobox(bar2, textvariable=self.speed_var, width=6, state="readonly",
                          values=[self._speed_label(s) for s in self.SPEEDS])
        sp.pack(side=tk.LEFT)
        sp.bind("<<ComboboxSelected>>", lambda e: self._set_speed_from_box())
        ttk.Label(bar2, text="Сцена:").pack(side=tk.LEFT, padx=(14, 2))
        self.scene_var = tk.StringVar()
        self.scene_box = ttk.Combobox(bar2, textvariable=self.scene_var, width=48,
                                      state="readonly")
        self.scene_box.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.scene_box.bind("<<ComboboxSelected>>", lambda e: self._jump_from_box())

        self.status_var = tk.StringVar(value="Готовлю реальные примеры данных…")
        ttk.Label(status, textvariable=self.status_var, foreground="#555555").pack(side=tk.LEFT)
        ttk.Label(status, text="Пробел — пуск/пауза · ←/→ — 5 с · PgUp/PgDn — сцены · "
                               "+/− — скорость · F — во весь экран",
                  foreground="#777777").pack(side=tk.RIGHT)

        r = self.root
        r.bind("<space>", lambda e: self.toggle())
        r.bind("<Left>", lambda e: self.seek(self.t - 5))
        r.bind("<Right>", lambda e: self.seek(self.t + 5))
        r.bind("<Prior>", lambda e: self.prev_scene())
        r.bind("<Next>", lambda e: self.next_scene())
        r.bind("<Home>", lambda e: self.home())
        for key in ("<plus>", "<equal>", "<KP_Add>"):
            r.bind(key, lambda e: self.step_speed(+1))
        for key in ("<minus>", "<KP_Subtract>"):
            r.bind(key, lambda e: self.step_speed(-1))
        for key in ("<f>", "<F>", "<F11>"):
            r.bind(key, lambda e: self.toggle_fullscreen())
        r.bind("<Escape>", lambda e: self.root.attributes("-fullscreen", False))

        self.timeline: Optional[Timeline] = None
        self.t = 0.0
        self.speed = 1.0
        self.playing = False
        self._last = time.perf_counter()
        self._scale_guard = False
        self._dirty = True
        self._scene_idx = -1

        self.stage.message("Готовлю реальные примеры данных…")
        self.canvas.draw()
        self._prepared = None
        self._error = None
        self._progress = "Готовлю реальные примеры данных…"

        def work():
            try:
                self._prepared = prepare(self._report)
            except Exception as exc:          # показать ошибку в окне
                import traceback
                traceback.print_exc()
                self._error = exc

        self._worker = threading.Thread(target=work, daemon=True)
        self._worker.start()
        self._build = build
        self.root.after(100, self._wait_ready)

    # ----------------------------- подготовка ----------------------------
    def _report(self, text: str) -> None:
        """!
        @brief Сообщение о ходе подготовки (из фонового потока).
        @param text Текст.
        """
        self._progress = text

    def _wait_ready(self) -> None:
        """!
        @brief Ждёт окончания подготовки данных, затем строит сцены.
        """
        if self._worker.is_alive():
            self.status_var.set(self._progress)
            self.root.after(100, self._wait_ready)
            return
        if self._error is not None:
            self.stage.message(f"Не удалось подготовить данные:\n{self._error}")
            self.canvas.draw()
            self.status_var.set("Ошибка подготовки данных")
            return
        self.status_var.set("Строю сцены…")
        self.root.update_idletasks()
        scenes = self._build(self._prepared)
        self.timeline = Timeline(scenes)
        self.scale.configure(to=self.timeline.total)
        self.scene_box.configure(values=[f"{i + 1}. {s.title}" for i, s in enumerate(scenes)])
        self.scene_box.current(0)
        self.playing = True
        self.play_btn.configure(text="II Пауза")
        self._last = time.perf_counter()
        self._tick()

    # ----------------------------- управление ----------------------------
    @staticmethod
    def _speed_label(s: float) -> str:
        """!
        @brief Подпись скорости «1.5×».
        @param s Скорость.
        @return Строка.
        """
        return (f"{s:g}") + "×"

    def toggle(self) -> None:
        """!
        @brief Пуск / пауза. В конце презентации пуск начинает сначала.
        """
        if self.timeline is None:
            return
        if not self.playing and self.t >= self.timeline.total - 1e-6:
            self.t = 0.0
        self.playing = not self.playing
        self.play_btn.configure(text="II Пауза" if self.playing else "▶ Пуск")
        self._last = time.perf_counter()
        self._dirty = True

    def stop(self) -> None:
        """!
        @brief Стоп: пауза и возврат в начало.
        """
        self.playing = False
        self.play_btn.configure(text="▶ Пуск")
        self.seek(0.0)

    def home(self) -> None:
        """!
        @brief В начало (воспроизведение не останавливается).
        """
        self.seek(0.0)

    def seek(self, t: float) -> None:
        """!
        @brief Переход к моменту t.
        @param t Время от начала презентации, с.
        """
        if self.timeline is None:
            return
        self.t = max(0.0, min(float(t), self.timeline.total))
        self._dirty = True

    def prev_scene(self) -> None:
        """!
        @brief К началу текущей сцены, а если она только началась — к предыдущей.
        """
        if self.timeline is None:
            return
        i, local = self.timeline.locate(self.t)
        if local < 1.5 and i > 0:
            i -= 1
        self.seek(self.timeline.starts[i])

    def next_scene(self) -> None:
        """!
        @brief К началу следующей сцены.
        """
        if self.timeline is None:
            return
        i, _ = self.timeline.locate(self.t)
        if i + 1 < len(self.timeline.scenes):
            self.seek(self.timeline.starts[i + 1])

    def step_speed(self, d: int) -> None:
        """!
        @brief Следующая / предыдущая скорость из списка.
        @param d +1 или -1.
        """
        k = min(range(len(self.SPEEDS)), key=lambda j: abs(self.SPEEDS[j] - self.speed))
        k = max(0, min(len(self.SPEEDS) - 1, k + d))
        self.speed = self.SPEEDS[k]
        self.speed_var.set(self._speed_label(self.speed))

    def _set_speed_from_box(self) -> None:
        """!
        @brief Скорость выбрана в списке.
        """
        try:
            self.speed = float(self.speed_var.get().replace("×", ""))
        except ValueError:
            self.speed = 1.0
        self.root.focus_set()

    def _jump_from_box(self) -> None:
        """!
        @brief Сцена выбрана в списке.
        """
        if self.timeline is None:
            return
        i = self.scene_box.current()
        if i >= 0:
            self.seek(self.timeline.starts[i])
        self.root.focus_set()

    def toggle_fullscreen(self) -> None:
        """!
        @brief Полноэкранный режим.
        """
        cur = bool(self.root.attributes("-fullscreen"))
        self.root.attributes("-fullscreen", not cur)

    def _on_scale(self, _value) -> None:
        """!
        @brief Ползунок передвинут пользователем.
        @param _value Новое значение (строка).
        """
        if self._scale_guard or self.timeline is None:
            return
        self.t = float(self.pos_var.get())
        self._dirty = True

    def _fit(self, event) -> None:
        """!
        @brief Вписывает холст 16:9 в доступную область окна.
        @param event Событие Configure контейнера.
        """
        cw, ch = max(1, event.width), max(1, event.height)
        w = min(cw, int(ch * W / H))
        h = int(w * H / W)
        self.widget.place(x=(cw - w) // 2, y=(ch - h) // 2, width=w, height=h)
        self._dirty = True

    # ----------------------------- цикл ----------------------------------
    def _tick(self) -> None:
        """!
        @brief Один шаг цикла: продвинуть время, нарисовать кадр, обновить пульт.
        """
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        tl = self.timeline
        if self.playing:
            self.t += min(dt, 0.25) * self.speed
            if self.t >= tl.total:
                self.t = tl.total
                self.playing = False
                self.play_btn.configure(text="▶ Пуск")
            self._dirty = True
        if self._dirty:
            self._dirty = False
            i, local = tl.locate(self.t)
            try:
                self.layered.frame(tl.scenes[i], local, self.speed)
            except Exception as exc:                 # не ронять плеер из-за кадра
                print(f"Ошибка кадра (сцена {i + 1}, t={local:.2f}): {exc}")
                self.layered.invalidate()
                try:
                    self.stage.show(tl.scenes[i], local)
                    self.canvas.draw()
                except Exception:
                    pass
            if i != self._scene_idx:
                self._scene_idx = i
                self.scene_box.current(i)
                s = tl.scenes[i]
                self.status_var.set(f"{s.chapter} — {s.title}" if s.chapter else s.title)
            self._scale_guard = True
            self.pos_var.set(self.t)
            self._scale_guard = False
            self.time_var.set(f"{fmt_time(self.t)} / {fmt_time(tl.total)}")
        spent = (time.perf_counter() - now) * 1000.0
        self.root.after(max(1, int(1000.0 / self.FPS - spent)), self._tick)

    def run(self) -> None:
        """!
        @brief Запускает главный цикл Tk.
        """
        self.root.mainloop()


# ----------------------------------------------------------------------------
# Отрисовка без окна и проверка
# ----------------------------------------------------------------------------

def _offscreen(width_in: float = 12.8, height_in: float = 7.2, dpi: int = 100):
    """!
    @brief Фигура с Agg-холстом для отрисовки без окна.
    @param width_in Ширина, дюймы.
    @param height_in Высота, дюймы.
    @param dpi Точек на дюйм.
    @return (figure, canvas, stage).
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width_in, height_in), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    return fig, canvas, Stage(fig)


def render_png(scenes: Sequence[Scene], index: int, t: float, path: str, dpi: int = 100) -> None:
    """!
    @brief Сохраняет кадр сцены index в момент t в PNG.
    @param scenes Сцены.
    @param index Номер сцены (с 0).
    @param t Время сцены, с.
    @param path Файл PNG.
    @param dpi Точек на дюйм.
    """
    fig, canvas, stage = _offscreen(dpi=dpi)
    stage.show(scenes[index], t)
    canvas.draw()
    fig.savefig(path, dpi=dpi)


def check(scenes: Sequence[Scene], fps: float = 4.0, only: Optional[Sequence[int]] = None,
          out_dir: Optional[str] = None, png_every: float = 0.0) -> List[str]:
    """!
    @brief Прогоняет сцены без окна и ищет проблемы раскладки.
    @details На каждом кадре проверяется: отрисовка без исключений (в том
    числе формулы), выход надписей за край кадра, взаимные наложения
    видимых надписей, надписи шапки/подписи в области контента и наоборот,
    тексты, не влезающие в свои плашки, и время отрисовки кадра.
    @param scenes Сцены.
    @param fps Кадров в секунду для проверки.
    @param only Номера сцен (с 0) или None — все.
    @param out_dir Папка для PNG-кадров (None — не сохранять).
    @param png_every Сохранять кадр каждые столько секунд (0 — не сохранять).
    @return Список замечаний (пустой — всё хорошо).
    """
    import os
    fig, canvas, stage = _offscreen()
    issues: Dict[Tuple, List[float]] = {}
    slow: List[str] = []
    W_px, H_px = fig.bbox.width, fig.bbox.height

    def note(key, t):
        issues.setdefault(key, []).append(t)

    for idx, sc in enumerate(scenes):
        if only is not None and idx not in only:
            continue
        times = list(np.arange(0.0, sc.duration, 1.0 / fps)) + [max(0.0, sc.duration - 0.01)]
        frame_ms = []
        next_png = 0.0
        for t in times:
            t0 = time.perf_counter()
            try:
                stage.show(sc, t)
                canvas.draw()
            except Exception as exc:
                note((idx, "ошибка отрисовки", f"{type(exc).__name__}: {exc}"[:200], ""), t)
                continue
            frame_ms.append((time.perf_counter() - t0) * 1000)
            if out_dir and png_every > 0 and t + 1e-9 >= next_png:
                os.makedirs(out_dir, exist_ok=True)
                fig.savefig(os.path.join(out_dir, f"s{idx + 1:02d}_t{t:06.2f}.png"))
                next_png += png_every
            renderer = canvas.get_renderer()
            texts = []
            for actor in sc.root.walk():
                for art in getattr(actor, "artists", []):
                    if not hasattr(art, "get_text") or not art.get_visible():
                        continue
                    col = art.get_color()
                    alpha = mcolors.to_rgba(col)[3]
                    if alpha < 0.5 or not art.get_text().strip():
                        continue
                    bb = art.get_window_extent(renderer)
                    texts.append((bb, art.get_text().replace("\n", " ")[:60],
                                  getattr(actor, "allow_overlap", False), actor))
            for bb, s, _, _ in texts:
                if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W_px + 1 or bb.y1 > H_px + 1:
                    note((idx, "надпись выходит за край кадра", s, ""), t)
            for a in range(len(texts)):
                for b in range(a + 1, len(texts)):
                    ba, sa, oka, _ = texts[a]
                    bb_, sb, okb, _ = texts[b]
                    if oka or okb:
                        continue
                    ix = min(ba.x1, bb_.x1) - max(ba.x0, bb_.x0)
                    iy = min(ba.y1, bb_.y1) - max(ba.y0, bb_.y0)
                    if ix <= 1 or iy <= 1:
                        continue
                    small = min(ba.width * ba.height, bb_.width * bb_.height)
                    if small > 0 and ix * iy / small > 0.08:
                        note((idx, "наложение надписей", sa, sb), t)
            for m in sc.root.qa(renderer):
                note((idx, "плашка", m, ""), t)
        if frame_ms:
            avg = float(np.mean(frame_ms))
            if avg > 70:
                slow.append(f"сцена {idx + 1}: средний кадр {avg:.0f} мс (медленно)")
    out = []
    for (idx, kind, a, b), ts in sorted(issues.items(), key=lambda kv: (kv[0][0], kv[1][0])):
        span = f"t={ts[0]:.2f}..{ts[-1]:.2f}" if len(ts) > 1 else f"t={ts[0]:.2f}"
        extra = f" <-> «{b}»" if b else ""
        out.append(f"сцена {idx + 1} «{scenes[idx].title}», {span}: {kind}: «{a}»{extra}")
    return out + slow


def verify_layered(scenes: Sequence[Scene], only: Optional[Sequence[int]] = None,
                   fps: float = 30.0, speed: float = 1.0) -> List[str]:
    """!
    @brief Сравнивает быструю послойную отрисовку с полной перерисовкой.
    @details Кадры идут подряд с шагом speed / fps, как в плеере. Для
    каждого кадра снимается картинка LayeredRenderer, затем тот же кадр
    рисуется полностью, и картинки сравниваются попиксельно.
    @param scenes Сцены.
    @param only Номера сцен (с 0) или None — все.
    @param fps Частота кадров.
    @param speed Скорость воспроизведения.
    @return Строки отчёта по сценам.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig, canvas, stage = _offscreen()
    lr = LayeredRenderer(stage, canvas)
    out = []
    for idx, sc in enumerate(scenes):
        if only is not None and idx not in only:
            continue
        n_bad, worst, times_fast, n = 0, 0, [], 0
        rb0 = lr.rebuilds
        t = 0.0
        while t <= sc.duration:
            t0 = time.perf_counter()
            lr.frame(sc, t, speed)
            times_fast.append((time.perf_counter() - t0) * 1000)
            fast = np.asarray(canvas.buffer_rgba()).copy()
            FigureCanvasAgg.draw(canvas)
            full = np.asarray(canvas.buffer_rgba())
            diff = np.abs(fast.astype(int) - full.astype(int)).max(axis=2)
            bad = int((diff > 40).sum())
            if bad > 30:
                n_bad += 1
                if bad > worst:
                    worst = bad
                    out.append(f"  сцена {idx + 1}: t={t:.2f} отличается {bad} пикс.")
            n += 1
            t += speed / fps
        out.append(f"сцена {idx + 1}: кадров {n}, перестроек {lr.rebuilds - rb0}, "
                   f"кадров с отличиями {n_bad}, медиана {np.median(times_fast):.1f} мс, "
                   f"среднее {np.mean(times_fast):.1f} мс")
    return out
