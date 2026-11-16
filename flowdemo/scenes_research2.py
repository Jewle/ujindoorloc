# -*- coding: utf-8 -*-
"""!
@file scenes_research2.py
@brief Часть 4 презентации: SVD-базисы классов, распознавание отпечатка,
сетка M x r, итоги исследования, эталоны и готовые графики.

@details Все числа берутся из настоящего прогона ExperimentRunner
(self.ex.report, self.ex.log_lines) и из примеров samples.Examples.
Недостающие быстрые расчёты (базисы классов при M = demo_m, ответы на
валидации, миниатюры графиков) делаются здесь теми же классами ujiapp
(ApSelectionModel, RssiNormalizer, ResearchPlotter) и кэшируются на
self.ex под именами с префиксом _r2.
"""

from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ujiapp import config
from ujiapp.controllers.research_controller import ResearchController
from ujiapp.data import RssiNormalizer
from ujiapp.math_core import ClassificationMetrics
from ujiapp.research import ApSelectionModel
from ujiapp.research_plots import ResearchPlotter

from .engine import (Arrow, Box, Cursor, Img, INK, MUTED, Rect, Scene, Table, Text,
                     Token, Window, Bars, HeatGrid, measure, fmt_vec, ink_on, PALETTE,
                     BAD_GRAY)

## @brief Название части.
CHAPTER = "Часть 4. SVD, распознавание и итоги"
## @brief Цвет «трубы» потока данных.
FLOW = "#e07b00"
## @brief Цвет служебных стрелок порядка вызовов.
CALL = "#9aa3ad"
## @brief Светлые цвета 13 классов (для полос и столбиков).
CLASS_COLORS = ["#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2",
                "#dbdb8d", "#9edae5", "#c7c7c7", "#bcd6a4", "#f5c48c", "#b9b3e6"]
## @brief Цвет «победителя».
WIN = "#2e8540"
## @brief Цвет обычного столбика.
BAR = "#7da7d9"


# ----------------------------------------------------------------------------
# Вспомогательные функции
# ----------------------------------------------------------------------------

def _cond(line: str) -> str:
    """!
    @brief Строка отчёта без лишних пробелов (содержимое то же).
    @param line Строка из log_lines.
    @return Строка, где подряд идущие пробелы заменены одним.
    """
    return " ".join(str(line).split())


def _class_color(classes: Sequence[int], c: int) -> str:
    """!
    @brief Светлый цвет класса для полос (по номеру класса в списке, по кругу).
    @param classes Метки классов по порядку.
    @param c Метка класса.
    @return Цвет.
    """
    return CLASS_COLORS[classes.index(c) % len(CLASS_COLORS)]


def _plural(n: float, one: str, few: str, many: str) -> str:
    """!
    @brief Форма слова после целого числа (1 столбец, 2 столбца, 5 столбцов).
    @param n Число (дробная часть отбрасывается).
    @param one Форма для 1, 21, 31…
    @param few Форма для 2–4, 22–24…
    @param many Форма для 0, 5–20, 25…
    @return Подходящая форма.
    """
    k = abs(int(n)) % 100
    if 11 <= k <= 14:
        return many
    if k % 10 == 1:
        return one
    if 2 <= k % 10 <= 4:
        return few
    return many


def _log_line(ex, start: str, after: Optional[str] = None) -> str:
    """!
    @brief Ищет в отчёте строку, начинающуюся с start (после пробелов).
    @param ex Examples.
    @param start Начало строки.
    @param after Если задано — искать только после строки, начинающейся так.
    @return Найденная строка без лишних пробелов или пустая строка.
    """
    seen = after is None
    start = _cond(start)
    for raw in ex.log_lines:
        for line in str(raw).split("\n"):
            s = _cond(line)
            if not seen:
                if s.startswith(_cond(after)):
                    seen = True
                continue
            if s.startswith(start):
                return s
    return ""


def _u8(img: np.ndarray) -> np.ndarray:
    """!
    @brief Картинка RGBA в uint8 (рисуется быстрее float).
    @param img Массив float 0..1 или uint8.
    @return Массив uint8.
    """
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return a


def _rgba(values: np.ndarray, cmap: str, vmin: float, vmax: float,
          bad: Optional[str] = None) -> np.ndarray:
    """!
    @brief Матрица значений -> картинка RGBA uint8 в заданной палитре.
    @param values Матрица (n x m); NaN (и значения, замаскированные bad) — серые.
    @param cmap Имя палитры matplotlib.
    @param vmin Нижняя граница.
    @param vmax Верхняя граница.
    @param bad Цвет NaN.
    @return Массив (n x m x 4) uint8.
    """
    cm = matplotlib.colormaps[cmap].copy()
    if bad is not None:
        cm.set_bad(bad)
    v = np.ma.masked_invalid(np.asarray(values, dtype=float))
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    return _u8(cm(norm(v)))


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

    def _at(s: float) -> Tuple[float, float]:
        """!
        @brief Точка ломаной на расстоянии s от начала.
        @param s Длина пути.
        @return (x, y).
        """
        return (float(np.interp(s, cum, p[:, 0])), float(np.interp(s, cum, p[:, 1])))

    inner = [tuple(q) for q, c in zip(p, cum) if a < c < L - b]
    return [_at(a)] + inner + [_at(L - b)]


def _send(scene: Scene, pts: Sequence[Tuple[float, float]], t: float,
          text: Optional[str] = None, dur: float = 1.0, size: float = 10.0,
          kind: str = "token", keep: float = 1.2, trim: Tuple[float, float] = (0.3, 0.3),
          color=FLOW, lw: float = 2.2, curve: float = 0.0, head: float = 0.17,
          dashed: bool = False) -> Tuple[Arrow, Optional[Token]]:
    """!
    @brief Стрелка-«труба» и посылка с данными, которая едет по ней.
    @param scene Сцена.
    @param pts Точки пути.
    @param t Начало прорисовки стрелки.
    @param text Текст посылки (None — без посылки).
    @param dur Время пути посылки.
    @param size Кегль посылки.
    @param kind Роль посылки (token, event…).
    @param keep Сколько держать стрелку после прибытия (<0 — не гасить).
    @param trim Сколько единиц пути не проезжать в начале и в конце.
    @param color Цвет стрелки.
    @param lw Толщина.
    @param curve Изгиб (для двух точек).
    @param head Длина наконечника.
    @param dashed Пунктир.
    @return (стрелка, посылка или None).
    """
    arr = scene.add(Arrow(pts, color=color, lw=lw, curve=curve, head=head, dashed=dashed,
                          z=6.5))
    arr.draw(t, 0.5)
    tok = None
    if text:
        path = _trim(arr.points(), *trim)
        tok = scene.add(Token(path[0][0], path[0][1], text, size=size, kind=kind, z=7.5))
        tok.show(t + 0.15, 0.25)
        tok.along(t + 0.2, dur, path)
        tok.hide(t + 0.2 + dur, 0.3)
    if keep >= 0:
        arr.hide(t + 0.2 + dur + keep, 0.5)
    return arr, tok


def _box_label_image(w: float, h: float, title: str, sub: Optional[str],
                     scale: float = 1.0) -> np.ndarray:
    """!
    @brief Заголовок и подпись плашки цепочки одной прозрачной картинкой.
    @details Раскладка как у engine.Box: заголовок жирным 10.5 пт на +0.16 h,
    подпись моноширинным 9 пт серым на −0.24 h. Картинка вместо двух надписей
    заметно ускоряет полную перерисовку кадра.
    @param w Ширина плашки.
    @param h Высота плашки.
    @param title Заголовок.
    @param sub Подпись или None (тогда — только место под неё).
    @param scale Чёткость.
    @return RGBA uint8.
    """
    fig = Figure(figsize=(w * 0.8, h * 0.8), dpi=100 * scale)
    fig.patch.set_alpha(0.0)
    canvas = FigureCanvasAgg(fig)
    fig.text(0.5, 0.5 + 0.16, title, ha="center", va="center", fontsize=10.5,
             fontweight="bold", color=INK, family="DejaVu Sans")
    if sub:
        fig.text(0.5, 0.5 - 0.24, sub, ha="center", va="center", fontsize=9, color=MUTED,
                 family="DejaVu Sans Mono")
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def _crop_alpha(arr: np.ndarray, w: float, h: float,
                pad: int = 2) -> Tuple[np.ndarray, float, float, float, float]:
    """!
    @brief Обрезает прозрачные поля картинки (меньше пикселей — быстрее кадр).
    @param arr RGBA uint8 размером w x h единиц.
    @param w Ширина картинки, единицы.
    @param h Высота картинки, единицы.
    @param pad Запас в пикселях вокруг непрозрачной части.
    @return (обрезанный массив, сдвиг центра по x, сдвиг центра по y, ширина, высота).
    """
    ys, xs = np.nonzero(arr[:, :, 3] > 0)
    if xs.size == 0:
        return arr, 0.0, 0.0, w, h
    H_, W_ = arr.shape[:2]
    x0, x1 = max(0, xs.min() - pad), min(W_, xs.max() + 1 + pad)
    y0, y1 = max(0, ys.min() - pad), min(H_, ys.max() + 1 + pad)
    px, py = w / W_, h / H_
    dx = ((x0 + x1) / 2 - W_ / 2) * px
    dy = (H_ / 2 - (y0 + y1) / 2) * py
    return arr[y0:y1, x0:x1].copy(), dx, dy, (x1 - x0) * px, (y1 - y0) * py


def _label(scene: Scene, x: float, y: float, s: str, size: float = 14.0, ha: str = "center",
           mono: bool = False, color=INK, weight: str = "normal", z: float = 4.0) -> Img:
    """!
    @brief Неподвижная надпись (или формула mathtext) картинкой — замена Text.
    @details Ставится ровно туда же, куда встал бы Text(x, y, s, …) с va='center',
    но рисуется одной обрезанной картинкой: формулы и длинные строки не
    раскладываются заново в каждом кадре. Годится для надписей, которые только
    появляются и исчезают (show/hide/pulse), но не меняют текст.
    @param scene Сцена.
    @param x Позиция по x (смысл — см. ha).
    @param y Центр по высоте.
    @param s Текст.
    @param size Кегль.
    @param ha Выравнивание: 'left', 'center' или 'right'.
    @param mono Моноширинный шрифт.
    @param color Цвет.
    @param weight Насыщенность шрифта.
    @param z Порядок наложения.
    @return Актор-картинка (уже добавлен в сцену).
    """
    tw, th = measure(s, size, mono=mono, weight=weight)
    W_, H_ = tw + 0.8, max(0.6, th + 0.5)
    if ha == "left":
        x0 = x - 0.3
    elif ha == "right":
        x0 = x + 0.3 - W_
    else:
        x0 = x - W_ / 2
    fig = Figure(figsize=(W_ * 0.8, H_ * 0.8), dpi=100)
    fig.patch.set_alpha(0.0)
    canvas = FigureCanvasAgg(fig)
    fig.text((x - x0) / W_, 0.5, s, ha=ha, va="center", fontsize=size, color=color,
             fontweight=weight, family="DejaVu Sans Mono" if mono else "DejaVu Sans")
    canvas.draw()
    arr, dx, dy, wc, hc = _crop_alpha(np.asarray(canvas.buffer_rgba()).copy(), W_, H_)
    return scene.add(Img(arr, x0 + W_ / 2 + dx, y + dy, wc, hc, z=z))


def _top_chain(scene: Scene, specs: Sequence[Tuple[str, str, str]], t: float,
               step: float = 0.25, y: float = 7.3, h: float = 0.8,
               x0: float = 0.35, x1: float = 15.65, dynamic: Sequence[int] = ()) -> List[Box]:
    """!
    @brief Цепочка плашек «кто кого вызывает» вдоль верха кадра.
    @details Ширина каждой плашки — по её тексту, промежутки равные; между
    соседями — серые стрелки порядка вызовов. Заголовки и подписи нарисованы
    картинкой внутри плашки (она двигается и подсвечивается вместе с ней);
    у плашек из dynamic подпись — обычная надпись box.sub, её можно менять.
    @param scene Сцена.
    @param specs Список (заголовок, подпись, роль).
    @param t Момент появления первой плашки.
    @param step Шаг появления следующих.
    @param y Центр по высоте.
    @param h Высота плашек.
    @param x0 Левый край.
    @param x1 Правый край.
    @param dynamic Номера плашек с изменяемой подписью.
    @return Плашки по порядку.
    """
    widths = []
    for title, sub, _ in specs:
        tw = measure(title, 10.5, weight="bold")[0]
        sw = measure(sub, 9, mono=True)[0] if sub else 0.0
        widths.append(max(tw, sw) + 0.36)
    gap = (x1 - x0 - sum(widths)) / max(1, len(specs) - 1)
    boxes, x = [], x0
    for k, ((title, sub, kind), w) in enumerate(zip(specs, widths)):
        dyn = k in dynamic
        b = scene.add(Box(x + w / 2, y, w, h, "", sub=sub if dyn else None, kind=kind,
                          size=10.5, sub_size=9))
        arr, dx, dy, wc, hc = _crop_alpha(_box_label_image(w, h, title, None if dyn else sub),
                                          w, h)
        b.add(Img(arr, dx, dy, wc, hc, z=2.5))
        b.show(t + k * step, 0.45)
        boxes.append(b)
        if k > 0:
            xa = x - gap + 0.06
            scene.add(Arrow([(xa, y), (x - 0.06, y)], color=CALL, lw=1.4,
                            head=min(0.13, gap * 0.4))).draw(t + k * step + 0.2, 0.4)
        x += w + gap
    return boxes


def _bottom(box: Box) -> Tuple[float, float]:
    """!
    @brief Середина нижнего края плашки.
    @param box Плашка.
    @return (x, y).
    """
    return float(box.p0["x"]), float(box.p0["y"]) - box._h / 2


def _prep(ex) -> SimpleNamespace:
    """!
    @brief Быстрые расчёты для сцен части 4 (кэшируются в ex._r2).
    @details Модель ApSelectionModel при M = demo_m обучается заново теми же
    классами, что в ApSelectionStudy.run: так получаются базисы всех 13
    классов, ответы на всей валидации и энергии проекций примера при всех
    допустимых r.
    @param ex Examples.
    @return Пространство имён с результатами.
    """
    cached = getattr(ex, "_r2", None)
    if cached is not None:
        return cached
    d = SimpleNamespace()
    norm = RssiNormalizer()
    cfg = ex.cfg
    sel = ex.report.selection
    ranks = sorted(set(cfg.ranks))
    d.rmax = max(ranks)
    d.ranks = ranks
    d.m_grid = list(sel.m_grid)
    d.n_features = int(sel.n_features)
    xtr = norm.unit(ex.train.wap_matrix())
    cols = np.asarray(ex.demo_cols)
    model = ApSelectionModel(cols, norm)
    model.fit(xtr, ex.ytr, d.rmax)
    d.usable = model.usable_ranks(ranks)
    d.min_rank = int(model.classifier.min_rank())
    d.bases = {int(c): model.classifier.subspaces[int(c)].basis for c in ex.classes_lab}
    d.cls_n = {int(c): int(np.sum(ex.ytr == c)) for c in ex.classes_lab}

    # одна строка класса svd_label до и после normalize_rows
    lab = ex.svd_label
    rows_c = np.where(ex.ytr == lab)[0]
    xu = xtr[rows_c][:, cols]
    nnz = (xu > 0).sum(axis=1)
    pick = int(np.argmin(np.abs(nnz - 5) + (nnz == 0) * 100))
    d.row_idx = int(rows_c[pick])
    nz = np.where(xu[pick] > 0)[0][:6]
    d.row_cols = [int(cols[k]) for k in nz]
    d.row_unit = [float(xu[pick, k]) for k in nz]
    zrow = norm.normalize_rows(xu[pick:pick + 1])[0]
    d.row_z = [float(zrow[k]) for k in nz]
    d.row_norm = float(np.linalg.norm(xu[pick]))
    d.row_nnz = int(nnz[pick])

    # полосы «как лежат строки в файле» для показа x[y == c]
    n_sl = 52
    idx = np.linspace(0, len(ex.ytr) - 1, n_sl).round().astype(int)
    d.slice_cls = [int(v) for v in ex.ytr[idx]]

    # размер базиса класса svd_label при каждом M: min(rmax, строк Vt)
    d.k_by_m = {int(m): int(min(d.rmax, m, d.cls_n[lab])) for m in d.m_grid}
    n_min = min(d.cls_n.values())
    d.min_rank_by_m = {int(m): int(min(d.rmax, m, n_min)) for m in d.m_grid}
    d.usable_by_m = {int(m): [r for r in ranks if r <= min(m - 1, d.min_rank_by_m[m])]
                     for m in d.m_grid}
    del xtr

    # распознавание валидации при (demo_m, r)
    xva = norm.unit(ex.val.wap_matrix())
    d.pred = model.recognize(xva, ex.demo_r)
    del xva
    z = np.asarray(ex.v_z, dtype=float)[None, :]
    d.energy_by_r = {}
    d.pred_by_r = {}
    for r in d.usable:
        e = np.array([model.classifier.subspaces[int(c)].projection_energy(z, r)[0]
                      for c in ex.classes_lab])
        d.energy_by_r[r] = e
        d.pred_by_r[r] = int(ex.classes_lab[int(np.argmax(e))])
    y = ex.yva
    p = d.pred
    picks = []
    for mask in (p == y, (p // 10 == y // 10) & (p != y),
                 (p // 10 != y // 10) & (p % 10 == y % 10),
                 (p // 10 != y // 10) & (p % 10 != y % 10)):
        w = np.where(mask)[0]
        if w.size:
            picks.append(int(w[0]))
    d.metric_rows = picks
    d.acc = ClassificationMetrics.all(p, y)
    ex._r2 = d
    return d


# ----------------------------------------------------------------------------
# D1. Обучение: SVD-базис каждого класса
# ----------------------------------------------------------------------------

class SvdTraining(Scene):
    """!
    @brief Обучение ApSelectionModel: отбор M столбцов, нормирование строк,
    разбиение по классам и SVD-базис каждого класса.

    @details Сверху — цепочка вызовов ApSelectionStudy.run →
    FisherCriterion.select_columns → ApSelectionModel.fit →
    SubspaceClassifier.fit_labeled → SvdSubspace.fit. Под ней на настоящих
    данных: M = ex.demo_m столбцов вырезаются из матрицы train, строка
    нормируется, строки раскладываются по классам, для класса ex.svd_label
    считается SVD (сингулярные числа, доля энергии, базис
    ex.svd_basis_shape), затем базисы всех классов и повтор для каждого M.
    """
    chapter = CHAPTER
    title = "Обучение: у каждого класса свой SVD-базис"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        d = _prep(ex)
        M = int(ex.demo_m)
        n_tr = int(ex.n_train)
        n_wap = int(ex.n_wap)
        lab = int(ex.svd_label)
        n_c = int(ex.svd_n)
        k_basis, m_basis = ex.svd_basis_shape
        cols = [int(c) for c in ex.demo_cols]
        classes = [int(c) for c in ex.classes_lab]

        boxes = _top_chain(self, [
            ("ApSelectionStudy.run", "for m in m_grid", "lib"),
            ("FisherCriterion", ".select_columns(scores, M)", "math"),
            ("ApSelectionModel.fit", "normalize_rows(x[:, columns])", "lib"),
            ("SubspaceClassifier", ".fit_labeled(x, y, rmax)", "math"),
            ("SvdSubspace.fit", "svd(x) → vt[:k]", "math"),
        ], 0.3, dynamic=(0,))
        b_run, b_sel, b_fit, b_lab, b_svd = boxes

        self.say(0.4, 5.6, f"Теперь обучение. Сначала берём только M «самых полезных» роутеров — "
                           f"для примера M = {M} из {n_wap}.")
        self.code(0.4, 10.4, "research.py · ApSelectionStudy.run()")
        b_run.lit(1.2, 3.4)
        b_run.sub.change(1.6, f"m = {M}  (rmax = {d.rmax})")

        # --- большая матрица train
        mx0, my0, mw, mh = 0.8, 1.95, 3.6, 3.8
        big = self.add(Rect(mx0, my0, mw, mh, fc="#eef1f5", ec="#5f6b7a", lw=1.2, r=0.04,
                            anchor="ll"))
        big.show(1.8, 0.5)
        big_lab = self.add(Text(mx0 + mw / 2, 1.62, f"xtr_scaled: {n_tr} x {n_wap}", size=10,
                                mono=True))
        big_lab.show(2.0, 0.4)
        sw = mw / n_wap
        stripes = []
        for j in cols:
            s = self.add(Rect(mx0 + (j + 0.5) * sw, my0, 0.055, mh, fc="#f39c4a", ec="none",
                              lw=0, r=0.0, anchor="bottom", z=2.3))
            stripes.append(s)

        bx, by = _bottom(b_sel)
        _send(self, [(bx, by), (bx, 6.42), (mx0 + mw / 2, 6.42), (mx0 + mw / 2, my0 + mh)],
              3.0, f"columns: {fmt_vec(cols, limit=4)}", dur=1.2, keep=1.0)
        b_sel.lit(2.8, 4.6)
        for k, s in enumerate(stripes):
            s.show(4.3 + 0.02 * k, 0.3)

        # --- сжатие до x[:, columns]
        nx0, nw = 7.5, 1.6
        cw = nw / len(cols)
        self.say(5.8, 10.6, f"Из большой таблицы вырезаем эти {M} столбцов. Остальные "
                            f"{n_wap - M} роутеров в этой ветке не нужны.")
        b_fit.lit(5.8, 9.6)
        bx, by = _bottom(b_fit)
        _send(self, [(bx, by), (bx, 6.3)], 5.9, None, keep=3.0)
        for k, s in enumerate(stripes):
            s.to(6.4, 1.6, "inout", x=nx0 + (k + 0.5) * cw, w=cw)
            s.to(6.4, 1.6, "inout", fc="#f6c48a")
        big.to(8.2, 0.6, fc="#f5f6f8", ec="#b9c0ca")
        big_lab.to(8.2, 0.6, color=MUTED)
        nframe = self.add(Rect(nx0, my0, nw, mh, fc="none", ec="#c86812", lw=1.4, r=0.03,
                               anchor="ll", z=2.4))
        nframe.show(8.0, 0.4)
        n_lab = self.add(Text(nx0 + nw / 2, 1.62, f"x[:, columns]: {n_tr} x {M}", size=10,
                              mono=True))
        n_lab.show(8.0, 0.4)

        # --- одна строка: [0, 1] -> длина 1
        self.say(10.8, 16.2, "Каждую строку делим на её длину — у всех отпечатков длина "
                             "становится 1. Громкий и тихий телефон станут похожи.")
        self.code(10.6, 16.4, "research.py · ApSelectionModel.fit()")
        ry = my0 + mh * 0.62
        row_mark = self.add(Rect(nx0 + nw / 2, ry, nw + 0.16, 0.07, fc=FLOW, ec="none", r=0.0,
                                 z=2.6))
        row_mark.show(11.0, 0.3)
        rows_tab = [[ex.train.wap_cols[c], f"{u:.3f}", f"{z:.3f}"]
                    for c, u, z in zip(d.row_cols, d.row_unit, d.row_z)]
        tx0 = 9.75
        tab = _ImgTable(self, tx0, 5.75, [1.2, 1.05, 1.15], rows_tab,
                        header=["WAP", "[0, 1]", "длина 1"], row_h=0.36, size=10)
        tab.show_rows(11.4, step=0.12)
        # столбец «длина 1» пока закрыт шторками цвета фона ячеек
        c2x = tx0 + float(tab.xl[2])
        col_cov = []
        for r in range(len(rows_tab)):
            cv = self.add(Rect(c2x + 0.03, tab.row_top(r) - 0.03, tab.cols[2] - 0.06,
                               tab.row_h - 0.06, fc="#ffffff", ec="none", lw=0, r=0.0,
                               anchor="tl", z=2.5))
            cv.p0["alpha"] = 0.0
            cv.set(11.39, alpha=1.0)
            col_cov.append(cv)
        _send(self, [(nx0 + nw + 0.1, ry), (tx0 - 0.05, 5.4)], 11.0, None, keep=4.4, lw=1.8)
        n_tab_bottom = 5.75 - 0.36 * (len(rows_tab) + 1)
        row_note = self.add(Text(tx0, n_tab_bottom - 0.3,
                                 f"строка {d.row_idx}: не ноль у {d.row_nnz} из {M}",
                                 size=9.5, ha="left", color=MUTED))
        row_note.show(11.8, 0.4)
        len_txt = self.add(Text(tx0, n_tab_bottom - 0.68, f"длина: {d.row_norm:.3f}",
                                size=10.5, ha="left", mono=True))
        len_txt.show(12.2, 0.4)
        tab.highlight_col(13.3, 2, color="#fff4c2", with_header=True)
        for r, cv in enumerate(col_cov):
            cv.to(13.3, 0.3, "inout", fc="#fff4c2")
            cv.to(13.4 + 0.15 * r, 0.35, "inout", alpha=0.0)
        len_txt.change(14.3, f"длина: {d.row_norm:.3f} → 1.000")

        # --- раскладка по классам
        self.say(16.4, 22.4, f"Потом отпечатки раскладываются по {len(classes)} коробкам — "
                             f"по одной на каждый этаж каждого здания.")
        self.code(16.6, 22.6, "math_core.py · SubspaceClassifier.fit_labeled()")
        tab.hide(16.4, 0.5)
        for a in [row_note, len_txt, row_mark]:
            a.hide(16.4, 0.5)
        b_lab.lit(16.6, 22.4)
        bx, by = _bottom(b_lab)
        _send(self, [(bx, by), (bx, 6.42), (11.0, 6.42), (11.0, 6.0)], 16.7,
              f"x[y == c] для {len(classes)} классов", dur=1.1, keep=1.5)
        n_sl = len(d.slice_cls)
        sh = mh / n_sl
        slices = []
        for i, c in enumerate(d.slice_cls):
            s = self.add(Rect(nx0, my0 + mh - (i + 1) * sh, nw, sh, fc=_class_color(classes, c),
                              ec="none", lw=0, r=0.0, anchor="ll", z=2.7))
            s.show(17.6 + 0.012 * i, 0.4)
            slices.append(s)
        gap = 0.05
        tot_n = sum(d.cls_n[c] for c in classes)
        avail = mh - gap * (len(classes) - 1)
        bands_x = 10.6
        band_top = {}
        ytop = my0 + mh
        for c in classes:
            hh = avail * d.cls_n[c] / tot_n
            band_top[c] = (ytop, hh)
            ytop -= hh + gap
        # каждая полоса едет в свою коробку
        cnt = {c: 0 for c in classes}
        tot_sl = {c: d.slice_cls.count(c) for c in classes}
        for i, (s, c) in enumerate(zip(slices, d.slice_cls)):
            yt, hh = band_top[c]
            k = cnt[c]
            cnt[c] += 1
            hs = hh / max(1, tot_sl[c])
            s.to(19.0 + 0.01 * i, 1.6, "inout", x=bands_x, y=yt - (k + 1) * hs, h=hs)
        bands = {}
        band_labs = []
        for c in classes:
            yt, hh = band_top[c]
            b = self.add(Rect(bands_x, yt - hh, nw, hh, fc=_class_color(classes, c),
                              ec="#7a828c", lw=0.8, r=0.02, anchor="ll", z=2.8))
            b.show(20.8, 0.4)
            bands[c] = b
            tl = self.add(Text(bands_x - 0.12, yt - hh / 2, str(c), size=9, ha="right",
                               mono=True))
            tl.show(20.9, 0.4)
            band_labs.append(tl)
        for s in slices:
            s.hide(21.0, 0.3)
        yt0, hh0 = band_top[lab]
        b0_note = self.add(Text(bands_x + nw + 0.18, yt0 - hh0 / 2,
                                f"x[y == {lab}]: {n_c} x {M}", size=10, ha="left", mono=True,
                                color="#7448ad"))
        b0_note.show(21.4, 0.4)
        bands[lab].glow(21.4)

        # --- SVD класса lab
        t = 22.8
        self.say(t, 28.6, f"Возьмём коробку класса {lab}: {n_c} "
                          f"{_plural(n_c, 'отпечаток', 'отпечатка', 'отпечатков')} по {M} "
                          f"{_plural(M, 'числу', 'числа', 'чисел')}. "
                          f"SVD разбирает её, как фото лица — на главные черты.")
        self.code(t, 45.6, "math_core.py · SvdSubspace.fit()")
        fade = [big, big_lab, nframe, n_lab, b0_note] + stripes + band_labs
        fade += [bands[c] for c in classes if c != lab]
        for a in fade:
            a.hide(t, 0.6)
        Xx0, Xy0, Xw, Xh = 0.9, 2.4, 1.5, 3.1
        bands[lab].to(t + 0.4, 1.2, "inout", x=Xx0, y=Xy0, w=Xw, h=Xh)
        bands[lab].unglow(t + 1.6)
        x_lab = self.add(Text(Xx0 + Xw / 2, 2.12, f"X = x[y == {lab}]", size=10, mono=True))
        x_lab.show(t + 1.4, 0.4)
        x_lab2 = self.add(Text(Xx0 + Xw / 2, 1.78, f"{n_c} x {M}", size=10, mono=True,
                               color=MUTED))
        x_lab2.show(t + 1.5, 0.4)
        b_svd.lit(t + 1.6, 44.0)
        bx, by = _bottom(b_svd)
        _send(self, [(bx, by), (bx, 6.45), (4.3, 6.45), (4.3, 6.05)], t + 1.8,
              f"svd({n_c} x {M})", dur=1.6, keep=1.0)
        f1 = _label(self, 4.3, 5.6, r"$X = U\,S\,V^{T}$", size=20)
        f1.show(t + 3.4, 0.6)
        n_s = min(n_c, M)
        shapes = [f"U:  {n_c} x {n_s}", f"S:  {n_s} {_plural(n_s, 'число', 'числа', 'чисел')}", f"Vt: {n_s} x {M}"]
        shape_tx = []
        for i, s in enumerate(shapes):
            tx = self.add(Text(3.15, 4.85 - 0.36 * i, s, size=10, mono=True, ha="left"))
            tx.show(t + 4.0 + 0.3 * i, 0.4)
            shape_tx.append(tx)

        # сингулярные числа
        t = 28.8
        s_vals = list(ex.svd_s)
        n_b = len(s_vals)
        bx0, bw_, bh_ = 6.5, 4.2, 3.0
        bars = self.add(Bars(bx0, 2.45, bw_, bh_, s_vals, color=BAR, gap=0.22))
        bars.show(t + 0.3, 0.3)
        bars.grow(t + 0.4, 0.7, stagger=0.12)
        bars_t = self.add(Text(bx0 + bw_ / 2, 5.95, f"сингулярные числа s (первые {n_b} из {n_s})",
                               size=10))
        bars_t.show(t, 0.4)
        # подписи столбиков — две картинки (значения и имена s1…)
        vb = (bx0 - 0.2, 2.45, bx0 + bw_ + 0.2, 2.45 + bh_ + 0.45)
        v_spans = [(bx0 + (i + 0.5) * bars.bw, 2.45 + bars.height_of(v) + 0.14, f"{v:.1f}",
                    INK, 9) for i, v in enumerate(s_vals)]
        v_img = self.add(Img(_spans_image(v_spans, vb, ha="center", mono=True),
                             (vb[0] + vb[2]) / 2, (vb[1] + vb[3]) / 2, vb[2] - vb[0],
                             vb[3] - vb[1], z=2.2))
        v_img.show(t + 1.0, 0.8)
        nb = (bx0 - 0.2, 2.1, bx0 + bw_ + 0.2, 2.42)
        n_spans = [(bx0 + (i + 0.5) * bars.bw, 2.27, f"s{i + 1}", MUTED, 9)
                   for i in range(n_b)]
        n_img = self.add(Img(_spans_image(n_spans, nb, ha="center"), (nb[0] + nb[2]) / 2,
                             (nb[1] + nb[3]) / 2, nb[2] - nb[0], nb[3] - nb[1], z=2.2))
        n_img.show(t + 0.5, 0.3)
        val_tx = [v_img, n_img]
        self.say(t, 34.4, "Сингулярные числа говорят, насколько сильна каждая черта: первая — "
                          "самая сильная, дальше всё слабее.")

        # доля энергии первых r компонент
        t = 34.6
        share = list(ex.svd_share)
        r_show = [r for r in (1, 3, 10) if r <= len(share)]
        self.say(t, 40.4, "Чем больше первых черт взять, тем больше «энергии» класса они держат: " +
                 ", ".join(f"r\u00a0=\u00a0{r}\u00a0→\u00a0{share[r - 1] * 100:.1f}\u00a0%"
                           for r in r_show) + ".")
        e_head = self.add(Text(4.3, 3.65, "доля энергии:", size=9.5, color=MUTED))
        e_head.show(t, 0.4)
        e_f = _label(self, 4.3, 3.05, r"$\dfrac{s_1^2 + \dots + s_r^2}{s_1^2 + \dots + s_{%d}^2}$"
                     % n_s, size=12)
        e_f.show(t + 0.2, 0.5)
        e_txt = self.add(Text(bx0 + bw_ / 2, 1.78, "", size=10.5, mono=True))
        e_bg = self.add(Rect(bx0, 1.36, bw_, 0.16, fc="#eef1f5", ec="#b9c0ca", lw=0.8, r=0.04,
                             anchor="ll"))
        e_bg.show(t + 0.3, 0.3)
        e_fill = self.add(Rect(bx0, 1.36, 0.001, 0.16, fc=FLOW, ec="none", r=0.04,
                               anchor="ll", z=2.2))
        e_fill.show(t + 0.3, 0.2)

        # базис
        basis = d.bases[lab]
        bmax = float(np.max(np.abs(basis))) or 1.0
        img = _rgba(basis, "RdBu_r", -bmax, bmax)
        ix0, iw, ih = 11.75, 3.2, 3.0
        iy0 = 2.45
        b_img = self.add(Img(img, ix0 + iw / 2, iy0 + ih / 2, iw, ih))
        b_title = self.add(Text(ix0 + iw / 2, 5.95, f"basis = vt[:{k_basis}] → {k_basis} x {m_basis}",
                                size=10, mono=True))
        r_lab1 = self.add(Text(ix0 - 0.1, iy0 + ih - ih / k_basis / 2, "v1", size=9, ha="right",
                               mono=True))
        r_lab2 = self.add(Text(ix0 - 0.1, iy0 + ih / k_basis / 2, f"v{k_basis}", size=9,
                               ha="right", mono=True))
        c_lab = self.add(Text(ix0 + iw / 2, 2.2, f"{m_basis} отобранных WAP", size=9.5,
                              color=MUTED))
        frame = self.add(Rect(ix0 - 0.04, iy0 + ih + 0.04, iw + 0.08, ih / k_basis + 0.08,
                              fc="none", ec=FLOW, lw=2.2, r=0.02, anchor="tl", z=2.5))
        for a in (b_img, b_title, r_lab1, r_lab2, c_lab):
            a.show(t + 0.6, 0.6)
        frame.show(t + 1.2, 0.3)
        tt = t + 1.2
        for r in r_show:
            frac = share[r - 1]
            e_txt.change(tt, f"первые r = {r}: {frac * 100:.1f} % энергии")
            e_fill.to(tt, 0.8, "inout", w=bw_ * frac)
            frame.to(tt, 0.8, "inout", h=ih / k_basis * r + 0.08)
            for i in range(n_b):
                bars.bar(i).to(tt, 0.5, fc=FLOW if i < r else BAR)
            tt += 1.7

        t = 40.6
        self.say(t, 45.8, f"Строки Vt и есть главные направления. Программа хранит первые {k_basis} — "
                          f"это базис класса, {k_basis} x {m_basis} чисел.")
        b_img.pulse(t + 0.4)
        b_title.pulse(t + 0.4)

        # --- 13 базисов
        t = 46.0
        stage_b = [f1, e_head, e_f, e_txt, e_bg, e_fill, bars, bars_t, b_img, b_title, r_lab1,
                   r_lab2, c_lab, frame, x_lab, x_lab2, bands[lab]] + shape_tx + val_tx
        for a in stage_b:
            a.hide(t, 0.6)
        self.say(t, 51.4, f"Так делается для всех {len(classes)} классов: у каждого свой базис — "
                          f"свой «портрет» этажа.")
        self.code(t, 63.0, "math_core.py · SubspaceClassifier.fit_labeled()")
        b_lab.lit(t + 0.2, 51.0)
        sub_t = self.add(Text(3.5, 6.1, f"subspaces: {len(classes)} базисов при M = {M}",
                              size=10.5))
        sub_t.show(t + 0.4, 0.4)
        # 13 миниатюр с подписями — одна картинка, открываются шторками по очереди
        th_imgs, th_cent, th_txt = [], [], []
        for i, c in enumerate(classes):
            bc = d.bases[c]
            mxv = float(np.max(np.abs(bc))) or 1.0
            cx = 1.1 + (i % 5) * 1.2
            cy = 5.1 - (i // 5) * 1.42
            th_imgs.append(_rgba(bc, "RdBu_r", -mxv, mxv))
            th_cent.append((cx, cy))
            th_txt.append((cx, cy - 0.62, f"{c}: {bc.shape[0]} x {bc.shape[1]}", INK, 9))
        tb = (0.45, 1.4, 6.45, 5.65)
        th_all = self.add(Img(_composite(th_imgs, th_cent, 0.95, 0.9, tb, texts=th_txt,
                                         interp="nearest"),
                              (tb[0] + tb[2]) / 2, (tb[1] + tb[3]) / 2, tb[2] - tb[0],
                              tb[3] - tb[1], z=2.0))
        th_all.p0["alpha"] = 0.0
        th_all.set(t + 0.6, alpha=1.0)
        for i, (cx, cy) in enumerate(th_cent):
            cv = self.add(Rect(cx, cy - 0.12, 1.18, 1.38, fc="#ffffff", ec="none", lw=0, r=0.0,
                               z=2.3))
            cv.p0["alpha"] = 0.0
            cv.set(t + 0.59, alpha=1.0)
            cv.to(t + 0.8 + 0.22 * i, 0.45, "inout", alpha=0.0)

        # --- повтор для каждого M
        t = 51.6
        self.say(t, 57.8, f"И всё повторяется для каждого M. При M = {d.m_grid[0]} базис всего "
                          f"{d.k_by_m[d.m_grid[0]]} x {d.m_grid[0]}: направлений не больше, "
                          f"чем столбцов.")
        rows = [[str(m), f"{d.k_by_m[m]} x {m}", f"{ex.best_by_m[m].train_time:.4f}"]
                for m in d.m_grid if m in ex.best_by_m]
        tab2 = _ImgTable(self, 8.0, 6.25, [0.9, 1.95, 2.35], rows,
                         header=["M", f"базис класса {lab}", f"обучение {len(classes)} SVD, с"],
                         row_h=0.37, size=10)
        tab2.show_rows(t + 0.2, step=0.1)
        b_run.lit(t + 0.2, 58.0)
        note1 = self.add(Text(13.55, 5.6, f"rmax = max(ranks) = {d.rmax}", size=9.5, mono=True,
                              ha="left"))
        note2 = self.add(Text(13.55, 5.2, "k = min(rmax, строк Vt)", size=9.5, ha="left"))
        note1.show(t + 0.6, 0.4)
        note2.show(t + 0.9, 0.4)
        tt = t + 1.4
        for i, m in enumerate([m for m in d.m_grid if m in ex.best_by_m]):
            b_run.sub.change(tt, f"m = {m}  (rmax = {d.rmax})", 0.3)
            tab2.highlight_row(tt, i, color="#ffe8a3", dur=0.25)
            tab2.highlight_row(tt + 0.55, i, color="#ffffff", dur=0.25)
            tt += 0.6
        if M in d.m_grid:
            tab2.highlight_row(tt + 0.2, d.m_grid.index(M), color="#fff4c2", dur=0.3)

        self.say(58.0, 63.4, "Обучение готово. Дальше — как по этим портретам узнать этаж "
                             "нового отпечатка.")
        self.duration = 64.0


# ----------------------------------------------------------------------------
# D2. Распознавание одного отпечатка
# ----------------------------------------------------------------------------

def _num(v: float, fmt: str = "{:.3f}") -> str:
    """!
    @brief Число для ячейки: ноль пишется коротко.
    @param v Значение.
    @param fmt Формат ненулевого значения.
    @return Строка.
    """
    return "0" if abs(v) < 5e-4 else fmt.format(v)


class Recognition(Scene):
    """!
    @brief Онлайн-распознавание одного валидационного отпечатка.

    @details Сначала — какие ранги допустимы (usable_ranks). Затем отпечаток
    ex.v_row проходит путь ApSelectionModel.recognize: сырые RSSI → [0, 1]
    (один раз для всей валидации в ExperimentRunner.run) → выбранные M
    столбцов → длина 1 → энергии проекций на 13 базисов
    (SvdSubspace.projection_energy) → argmax → метка класса. В конце —
    то же для других r: столбики меняются, ответы и время — из отчёта.
    """
    chapter = CHAPTER
    title = "Распознавание одного отпечатка"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        d = _prep(ex)
        M = int(ex.demo_m)
        r0 = int(ex.demo_r)
        cols = [int(c) for c in ex.demo_cols]
        classes = [int(c) for c in ex.classes_lab]
        names = list(ex.train.wap_cols)
        sel = ex.report.selection
        acc_grid = sel.grid("acc")
        time_grid = sel.grid("rec_time")
        mi = sel.m_grid.index(M) if M in sel.m_grid else None

        boxes = _top_chain(self, [
            ("ExperimentRunner.run", "xva_scaled = norm.unit(xva_raw)", "lib"),
            ("ApSelectionModel", ".recognize(xva_scaled, r)", "lib"),
            ("RssiNormalizer", ".normalize_rows(x[:, columns])", "lib"),
            ("SubspaceClassifier", ".predict_shared(z, r)", "math"),
            ("SvdSubspace", ".projection_energy(z, r)", "math"),
        ], 0.3)
        b_run, b_rec, b_norm, b_pred, b_proj = boxes

        self.say(0.4, 5.6, "Теперь экзамен: программа берёт отпечаток из проверочного файла и "
                           "угадывает этаж по портретам классов.")
        self.code(0.6, 5.6, "research.py · ExperimentRunner.run()")

        # --- вступление: проверочный файл и базисы из обучения
        f_val = self.add(Box(3.6, 4.3, 4.0, 1.05, "ValidationData.csv",
                             sub=f"{ex.n_val} отпечатков x {ex.n_wap} WAP", kind="data",
                             size=11, sub_size=9.5))
        f_val.show(1.4, 0.5)
        f_bas = self.add(Box(11.4, 4.3, 4.0, 1.05, f"{len(classes)} базисов классов",
                             sub=f"из обучения, M = {M}", kind="math", size=11, sub_size=9.5))
        f_bas.show(1.8, 0.5)
        bx, by = _bottom(b_run)
        _send(self, [(3.6, 4.85), (3.6, 6.0), (bx, 6.0), (bx, by)], 2.4, "xva_raw",
              dur=1.2, keep=1.4)
        b_run.lit(3.4, 5.4)
        bx2, by2 = _bottom(b_rec)
        _send(self, [(11.4, 4.85), (11.4, 6.3), (bx2, 6.3), (bx2, by2)], 3.2, "subspaces",
              dur=1.2, keep=1.0)
        b_rec.lit(4.2, 5.6)
        for a in (f_val, f_bas):
            a.hide(5.4, 0.4)

        # --- допустимые ранги
        t = 5.8
        m_small = d.m_grid[0]
        ms = []
        for m in (m_small, M, d.n_features):
            if m in d.usable_by_m and m not in ms:
                ms.append(m)
        self.say(t, 11.2, f"Но сначала — какие r можно пробовать. Направлений не бывает больше, "
                          f"чем столбцов: при M = {m_small} только r ≤ "
                          f"{min(m_small - 1, d.min_rank_by_m[m_small])}.")
        self.code(t, 11.2, "research.py · ApSelectionModel.usable_ranks()")
        rows = [[str(m), str(m - 1), str(d.min_rank_by_m[m]),
                 ", ".join(str(r) for r in d.usable_by_m[m])] for m in ms]
        utab = self.add(Table(3.2, 6.15, [0.9, 1.2, 1.5, 4.0], rows,
                              header=["M", "M − 1", "min_rank", "допустимые r"], row_h=0.4,
                              size=10))
        utab.show_rows(t + 0.3, step=0.25)
        u1 = self.add(Text(7.0, 4.05, "r ≤ min(M − 1, наименьший размер базиса)", size=12))
        u2 = self.add(Text(7.0, 3.55, "limit = min(len(self.columns) - 1, "
                                      "self.classifier.min_rank())", size=9.5, mono=True,
                           color=MUTED))
        u3 = self.add(Text(7.0, 3.1, f"ranks = {', '.join(str(r) for r in d.ranks)}  →  "
                                     f"лишние r пропускаются (в сетке будут серыми)",
                           size=9.5, color=MUTED))
        u1.show(t + 1.3, 0.4)
        u2.show(t + 1.8, 0.4)
        u3.show(t + 2.4, 0.4)
        if M in ms:
            utab.highlight_row(t + 3.2, ms.index(M), color="#fff4c2")
        for a in (utab, u1, u2, u3):
            a.hide(11.2, 0.5)

        # --- сырые значения окна -> [0, 1]
        t = 11.4
        v_raw = np.asarray(ex.v_raw)
        v_sel = np.asarray(ex.v_sel, dtype=float)
        if np.any(v_sel > 0):
            jstar = cols[int(np.argmax(v_sel))]
        else:
            jstar = int(np.argmax(np.where(v_raw == config.NOT_DETECTED, -999, v_raw)))
        j0 = int(min(max(0, jstar - 3), len(v_raw) - 8))
        win = list(range(j0, j0 + 8))
        self.say(t, 16.8, f"Наш пример — строка {ex.v_row} проверки. Вот 8 её роутеров: "
                          f"{config.NOT_DETECTED} значит «не слышно», остальные — сила сигнала "
                          f"в дБм.")
        self.code(t, 22.2, "research.py · ExperimentRunner.run()")
        b_run.lit(t, 21.0)
        wtab = self.add(Table(0.55, 6.2, [1.75] + [0.95] * 8,
                              [["сырые, дБм"] + [str(int(v_raw[j])) for j in win],
                               ["[0, 1]"] + [""] * 8],
                              header=["WAP"] + [names[j] for j in win], row_h=0.42, size=10))
        _send(self, [_bottom(b_run), (_bottom(b_run)[0], 6.45), (2.0, 6.45), (2.0, 6.25)],
              t + 0.1, f"строка {ex.v_row}: {ex.n_wap} {_plural(ex.n_wap, 'число', 'числа', 'чисел')}", dur=1.0, keep=0.8)
        wtab.show_rows(t + 1.2, step=0.15)
        f_a = self.add(Text(12.9, 6.0, f"{config.NOT_DETECTED} → {config.RSSI_FLOOR:.0f} дБм → 0",
                            size=11, mono=True))
        f_b = _label(self, 12.9, 5.2, r"$x = \dfrac{\mathrm{RSSI} + 105}{105}$", size=15)
        js = max(win, key=lambda j: -999 if v_raw[j] == config.NOT_DETECTED else v_raw[j])
        f_c = _label(self, 12.9, 4.35, f"{int(v_raw[js])} дБм → {float(ex.v_unit[js]):.3f}",
                     size=11, mono=True)
        t = 16.9
        self.say(t, 22.2, "Всё переводится в числа от 0 до 1: «не слышно» → 0, а чем громче "
                          "роутер, тем ближе к 1. Это делается один раз для всей проверки.")
        f_a.show(t + 0.3, 0.4)
        f_b.show(t + 0.9, 0.5)
        f_c.show(t + 1.5, 0.4)
        for k, j in enumerate(win):
            wtab.set_text(t + 2.0 + 0.18 * k, 1, k + 1, _num(float(ex.v_unit[j])))
        for k, j in enumerate(win):
            if j in cols:
                wtab.highlight_col(t + 4.0, k + 1, color="#fde6cc")

        # --- выбранные M столбцов и длина 1
        t = 22.4
        nz = [k for k in range(len(cols)) if v_sel[k] > 0]
        self.say(t, 28.2, f"Потом берутся только наши {M} "
                          f"{_plural(M, 'столбец', 'столбца', 'столбцов')}. У этого отпечатка из "
                          f"них слышно лишь {len(nz)}, остальные — нули.")
        self.code(t, 34.0, "research.py · ApSelectionModel.recognize()")
        for a in (f_a, f_b, f_c):
            a.hide(t, 0.4)
        b_rec.lit(t, 27.8)
        cw = min(0.3, 9.6 / M)
        sx0, sy0 = 0.6, 3.75
        strip = self.add(HeatGrid(sx0, sy0, v_sel[None, :], cw=cw, ch=0.42, cmap="YlOrBr",
                                  vmin=0.0, vmax=1.0, ec="#d0d4da", lw=0.6))
        strip.show_cells(t + 0.8, 1.2, by="col")
        s_lab = self.add(Text(sx0 + cw * M / 2, 3.05, f"x[:, columns]: {M} {_plural(M, 'число', 'числа', 'чисел')}", size=10,
                              mono=True))
        s_lab.show(t + 1.0, 0.4)
        _send(self, [_bottom(b_rec), (_bottom(b_rec)[0], 6.45), (10.35, 6.45), (10.35, 4.2),
                     (sx0 + cw * M + 0.05, 3.55)], t + 0.2, None, keep=1.5, lw=1.8)
        links = []
        for k, j in enumerate(win):
            if j in cols:
                xa, ya = wtab.cell_center(1, k + 1)
                xa += 0.55
                ya -= 0.21
                kk = cols.index(j)
                a = self.add(Arrow([(xa, ya - 0.02), (sx0 + (kk + 0.5) * cw, sy0 + 0.04)],
                                   color=FLOW, lw=1.6, head=0.12, z=6))
                a.draw(t + 1.6, 0.6)
                links.append(a)
        ztab_rows = [[names[cols[k]], f"{v_sel[k]:.3f}", f"{float(ex.v_z[k]):.3f}"]
                     for k in nz[:6]]
        ztab = self.add(Table(11.1, 6.2, [1.3, 1.4, 1.6], ztab_rows,
                              header=["WAP", "x", "z = x / ‖x‖"], row_h=0.36, size=10))
        ztab.show_rows(t + 2.4, step=0.15)
        for r in range(len(ztab_rows)):
            ztab.text(r, 2).p0["alpha"] = 0.0
        zb = 6.2 - 0.36 * (len(ztab_rows) + 1)
        norm_x = float(np.linalg.norm(v_sel))
        n_txt = self.add(Text(11.1, zb - 0.32, f"‖x‖ = {norm_x:.3f}", size=10.5, mono=True,
                              ha="left"))
        n_txt.show(t + 3.2, 0.4)

        t = 28.4
        self.say(t, 33.8, "И строка снова делится на свою длину — как при обучении. Теперь её "
                          "длина ровно 1.")
        b_norm.lit(t, 33.6)
        _send(self, [_bottom(b_norm), (_bottom(b_norm)[0], 6.45), (10.45, 6.45), (10.45, 3.9),
                     (sx0 + cw * M + 0.05, 3.5)], t + 0.1, "÷ ‖x‖", dur=1.4, keep=1.0)
        ztab.highlight_col(t + 1.3, 2, color="#fff4c2")
        for r in range(len(ztab_rows)):
            ztab.text(r, 2).show(t + 1.4 + 0.15 * r, 0.35)
        n_txt.change(t + 2.4, f"‖x‖ = {norm_x:.3f}  →  ‖z‖ = 1")
        strip.set_values(t + 2.0, np.asarray(ex.v_z, dtype=float)[None, :], dur=0.9)
        s_lab.change(t + 2.0, f"z: {M} {_plural(M, 'число', 'числа', 'чисел')}, длина 1")
        for a in links:
            a.hide(t + 0.5, 0.5)

        # --- энергии проекций
        t = 34.0
        for a in (wtab, ztab, n_txt):
            a.hide(t, 0.5)
        strip.move(t + 0.4, 0.9, y=6.25)
        s_lab.move(t + 0.4, 0.9, y=5.6)
        self.say(t, 40.0, f"Теперь отпечаток «прикладываем» к каждому из {len(classes)} портретов: "
                          f"насколько хорошо его описывают главные направления класса (r = {r0})?")
        self.code(t, 46.2, "math_core.py · SvdSubspace.projection_energy()")
        b_pred.lit(t + 0.6, 45.6)
        en0 = np.asarray(ex.v_energy, dtype=float)
        ebx, eby, ebw, ebh = 0.85, 2.05, 8.6, 2.7
        ebars = self.add(Bars(ebx, eby, ebw, ebh, list(en0), vmax=1.0, color=BAR, gap=0.3))
        ebars.show(t + 0.8, 0.3)
        e_lab = []
        for i, c in enumerate(classes):
            xt = ebx + (i + 0.5) * ebars.bw
            lt = self.add(Text(xt, 1.82, str(c), size=9.5, mono=True))
            lt.show(t + 0.9, 0.3)
            e_lab.append(lt)
        ax_t = self.add(Text(ebx - 0.32, eby + ebh / 2, "$E_c$", size=12))
        ax_t.show(t + 0.9, 0.3)
        one = self.add(Arrow([(ebx, eby + ebh), (ebx + ebw, eby + ebh)], color="#c3c9d1", lw=1.0,
                             head=0, dashed=True))
        one.show(t + 0.9, 0.3)
        one_t = self.add(Text(ebx + ebw + 0.12, eby + ebh, "1", size=9.5, ha="left", color=MUTED))
        one_t.show(t + 0.9, 0.3)
        _send(self, [_bottom(b_pred), (_bottom(b_pred)[0], 6.45), (9.75, 6.45), (9.75, 5.1),
                     (ebx + ebw - 0.2, eby + ebh + 0.25)], t + 0.7, f"z, r = {r0}", dur=1.2,
              keep=0.8)
        b_proj.lit(t + 2.0, 40.6)
        for i in range(len(classes)):
            b = ebars.bar(i)
            target = float(b.p0["h"])
            b.p0["h"] = 0.0
            b.to(t + 2.2 + 0.28 * i, 0.5, "out", h=target)
        v_tx = []
        for i, v in enumerate(en0):
            xt = ebx + (i + 0.5) * ebars.bw
            yt = eby + ebars.height_of(v) + 0.15
            tx = self.add(Text(xt, yt, _num(v), size=9, mono=True))
            tx.show(t + 2.5 + 0.28 * i, 0.3)
            v_tx.append(tx)

        t = 40.2
        self.say(t, 46.0, "Энергия — это сумма квадратов «совпадений» с каждым направлением "
                          "портрета. Чем ближе к 1, тем лучше подходит класс.")
        fx = 12.75
        fe1 = _label(self, fx, 5.45, r"$E_c = \|z\,V_{c,r}^{T}\|^{2}$", size=15)
        fe2 = _label(self, fx, 4.6, r"$= \sum_{k=1}^{r}\,(z \cdot v_{ck})^{2}$", size=15)
        fe1.show(t + 0.3, 0.5)
        fe2.show(t + 1.2, 0.5)
        fe3 = self.add(Text(fx, 3.75, f"np.column_stack → (1 x {len(classes)})", size=9.5, mono=True,
                            color=MUTED))
        fe3.show(t + 2.2, 0.4)

        t = 46.2
        k_pred = classes.index(int(ex.v_pred))
        if int(ex.v_pred) == int(ex.v_true):
            verdict = (f"Это правильный ответ: отпечаток и правда с класса {ex.v_true}.")
        else:
            verdict = f"Но это ошибка: на самом деле отпечаток с класса {ex.v_true}."
        self.say(t, 52.0, f"Побеждает самый большой столбик — класс {ex.v_pred}. " + verdict)
        self.code(t, 52.0, "math_core.py · SubspaceClassifier.predict()")
        b_pred.lit(t, 51.0)
        fa = _label(self, fx, 3.15, r"$\hat{c} = \arg\max_c\;E_c$", size=15)
        fa.show(t + 0.2, 0.5)
        ebars.bar(k_pred).to(t + 0.8, 0.5, fc=WIN)
        ebars.bar(k_pred).pulse(t + 1.0)
        bx_w = ebx + (k_pred + 0.5) * ebars.bw
        _send(self, [(bx_w + 0.2, eby + ebars.height_of(en0[k_pred]) + 0.3), (fx - 1.6, 2.35)],
              t + 1.2, f"класс {ex.v_pred}", dur=0.9, keep=0.6, curve=-0.15)
        okc = "✓" if int(ex.v_pred) == int(ex.v_true) else "×"
        ans = self.add(Box(fx - 0.95, 2.2, 2.3, 0.56, f"ответ: {ex.v_pred}", kind="model",
                           size=11))
        tru = self.add(Box(fx + 1.55, 2.2, 2.3, 0.56, f"правда: {ex.v_true} {okc}", kind="data",
                           size=11))
        ans.show(t + 2.2, 0.4)
        tru.show(t + 2.8, 0.4)

        # --- другие r и замер времени
        t = 52.2
        rs = [r for r in d.usable if r != r0]
        pick = []
        for idx in (0, len(rs) // 2, len(rs) - 1):
            if rs and rs[idx] not in pick:
                pick.append(rs[idx])
        self.say(t, 58.0, "Так программа проверяет каждый допустимый r на всех отпечатках сразу и "
                          "засекает время — медиану из нескольких повторов.")
        self.code(t, 66.0, "research.py · median_time()")
        for a in (fe1, fe2, fe3, fa, ans, tru):
            a.hide(t, 0.5)
        rt_rows = []
        for r in [r0] + pick:
            ri = sel.ranks.index(r) if r in sel.ranks else None
            acc = acc_grid[mi, ri] if (mi is not None and ri is not None) else float("nan")
            tm = time_grid[mi, ri] if (mi is not None and ri is not None) else float("nan")
            rt_rows.append([str(r), str(d.pred_by_r.get(r, "")), f"{acc * 100:.2f} %",
                            f"{tm * 1000:.2f}"])
        rtab = self.add(Table(10.15, 5.75, [0.75, 1.0, 1.95, 1.75], rt_rows,
                              header=["r", "ответ", "точность*", "время, мс"], row_h=0.38,
                              size=10))
        for (rr, cc), (rect, text) in rtab._cells.items():
            if rr >= 1:
                rect.p0["alpha"] = 0.0
                text.p0["alpha"] = 0.0
        rtab.show(t + 0.4, 0.4)
        foot = self.add(Text(10.15, 5.75 - 0.38 * (len(rt_rows) + 1) - 0.28,
                             f"* на всей проверке: {ex.n_val} отпечатков, M = {M}", size=9,
                             ha="left", color=MUTED))
        foot.show(t + 0.6, 0.4)
        mt = self.add(Text(12.85, 2.45, "median_time(lambda: model.recognize(xva_scaled, r),",
                           size=9, mono=True))
        mt2 = self.add(Text(12.85, 2.1, "cfg.timing_repeats)", size=9, mono=True))
        mt.show(t + 1.0, 0.4)
        mt2.show(t + 1.0, 0.4)
        r_title = self.add(Text(ebx + ebw / 2, 5.22, f"r = {r0}", size=11, weight="bold"))
        r_title.show(t + 0.4, 0.4)
        tt = t + 1.6
        for i, r in enumerate(pick):
            e = d.energy_by_r[r]
            ebars.morph(tt, list(e), 1.0)
            kp = classes.index(d.pred_by_r[r])
            for k in range(len(classes)):
                ebars.bar(k).to(tt, 0.6, fc=WIN if k == kp else BAR)
            for k, tx in enumerate(v_tx):
                tx.to(tt, 1.0, "inout", y=eby + ebars.height_of(e[k]) + 0.15)
                tx.change(tt + 0.2, _num(float(e[k])), 0.6)
            r_title.change(tt, f"r = {r}")
            for (rr, cc), (rect, text) in rtab._cells.items():
                if rr == i + 1:
                    rect.to(tt + 0.6, 0.4, alpha=1.0)
                    text.to(tt + 0.6, 0.4, alpha=1.0)
            rtab.highlight_row(tt + 0.6, i + 1, color="#fff4c2", dur=0.3)
            rtab.highlight_row(tt + 2.4, i + 1, color="#ffffff", dur=0.3)
            tt += 2.6
        for (rr, cc), (rect, text) in rtab._cells.items():
            if rr == 0:
                rect.to(t + 0.9, 0.4, alpha=1.0)
                text.to(t + 0.9, 0.4, alpha=1.0)
        e_last = d.energy_by_r[pick[-1]] if pick else en0
        if float(np.min(e_last)) > 0.85:
            msg = ("Смотрите: при большом r почти все столбики тянутся к 1 — каждый класс "
                   "«объясняет» всё, и различать труднее.")
        else:
            msg = "Ответ и точность меняются с r — поэтому программа и перебирает их все."
        self.say(max(58.2, tt - 2.4), max(58.2, tt - 2.4) + 6.0, msg)
        self.duration = max(58.2, tt - 2.4) + 6.6


# ----------------------------------------------------------------------------
# D3. Сетка M x r
# ----------------------------------------------------------------------------

def _log_blocks(ex) -> Dict[int, List[str]]:
    """!
    @brief Строки отчёта по блокам «M = …»: заголовок и строки «r = …».
    @param ex Examples.
    @return {M: [заголовок, строка r, …]} — строки без лишних пробелов.
    """
    out: Dict[int, List[str]] = {}
    cur = None
    for raw in ex.log_lines:
        for line in str(raw).split("\n"):
            s = line.strip()
            if s.startswith("M =") and "SVD" in s:
                try:
                    cur = int(s[3:].split("(")[0].strip())
                except ValueError:
                    cur = None
                    continue
                out[cur] = [_cond(s)]
            elif s.startswith("r =") and cur is not None:
                out[cur].append(_cond(s))
            elif s.startswith("=") or s.startswith("СВОДНАЯ"):
                if out:
                    cur = None
    return out


def _grid_image(acc: np.ndarray, m_list: Sequence[int], r_list: Sequence[int], cw: float,
                ch: float, lab_w: float, head_h: float, vmin: float, vmax: float,
                size: float = 9.0, scale: float = 1.0) -> np.ndarray:
    """!
    @brief Сетка точностей M x r одной картинкой: подписи M и r, цвет viridis,
    серые NaN, числа в клетках.
    @details Одна картинка вместо десятков надписей рисуется гораздо быстрее;
    размеры подобраны так, что подписи выглядят кеглем size при номинальном
    размере кадра (1 единица = 0.8 дюйма).
    @param acc Матрица точностей, %.
    @param m_list Подписи строк (M).
    @param r_list Подписи столбцов (r).
    @param cw Ширина клетки, единицы.
    @param ch Высота клетки, единицы.
    @param lab_w Ширина полосы подписей M слева, единицы.
    @param head_h Высота полосы подписей r сверху, единицы.
    @param vmin Нижняя граница палитры.
    @param vmax Верхняя граница палитры.
    @param size Кегль подписей, пт.
    @param scale Во сколько раз чётче номинала.
    @return Массив RGBA uint8.
    """
    nm, nr = acc.shape
    W_, H_ = lab_w + nr * cw, head_h + nm * ch
    fig = Figure(figsize=(W_ * 0.8, H_ * 0.8), dpi=100 * scale)
    canvas = FigureCanvasAgg(fig)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([lab_w / W_, 0, nr * cw / W_, nm * ch / H_])
    ax.set_axis_off()
    cm = matplotlib.colormaps["viridis"].copy()
    cm.set_bad(BAD_GRAY)
    ax.imshow(np.ma.masked_invalid(acc), cmap=cm, vmin=vmin, vmax=vmax, aspect="auto",
              interpolation="nearest", extent=(0, nr, nm, 0))
    for i in range(nm + 1):
        ax.axhline(i, color="#ffffff", lw=1.2)
    for j in range(nr + 1):
        ax.axvline(j, color="#ffffff", lw=1.2)
    ax.set_xlim(0, nr)
    ax.set_ylim(nm, 0)
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    for i in range(nm):
        for j in range(nr):
            v = acc[i, j]
            if np.isfinite(v):
                ax.text(j + 0.5, i + 0.5, f"{v:.1f}", ha="center", va="center", fontsize=size,
                        family="DejaVu Sans Mono", color=ink_on(cm(norm(v))))
    for i, m in enumerate(m_list):
        fig.text((lab_w - 0.1) / W_, 1 - (head_h + (i + 0.5) * ch) / H_, f"M = {m}",
                 ha="right", va="center", fontsize=size + 0.5, family="DejaVu Sans Mono",
                 color=INK)
    for j, r in enumerate(r_list):
        fig.text((lab_w + (j + 0.5) * cw) / W_, 1 - head_h * 0.5 / H_, str(r), ha="center",
                 va="center", fontsize=size + 0.5, family="DejaVu Sans Mono", color=INK)
    fig.text((lab_w - 0.1) / W_, 1 - head_h * 0.5 / H_, "r:", ha="right", va="center",
             fontsize=size + 0.5, color=MUTED)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def _lines_image(lines: Sequence[str], w: float, line_h: float, size: float = 9.0,
                 color: str = INK, scale: float = 1.0) -> np.ndarray:
    """!
    @brief Несколько строк моноширинного текста одной прозрачной картинкой.
    @details Длинные строки отчёта, нарисованные надписями, заметно
    замедляют кадр; картинка рисуется за одну операцию. Размер подобран так,
    что текст выглядит кеглем size при номинальном размере кадра.
    @param lines Строки сверху вниз.
    @param w Ширина картинки, единицы.
    @param line_h Шаг строк, единицы.
    @param size Кегль, пт.
    @param color Цвет текста.
    @param scale Во сколько раз чётче номинала.
    @return Массив RGBA uint8.
    """
    n = max(1, len(lines))
    fig = Figure(figsize=(w * 0.8, n * line_h * 0.8), dpi=100 * scale)
    fig.patch.set_alpha(0.0)
    canvas = FigureCanvasAgg(fig)
    for k, s in enumerate(lines):
        fig.text(0.0, 1.0 - (k + 0.5) / n, s, ha="left", va="center", fontsize=size,
                 family="DejaVu Sans Mono", color=color)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


class _ImgTable:
    """!
    @brief Таблица, у которой текст каждой строки — картинка, а фон ячеек — Rect.

    @details Повторяет внешний вид и основные методы engine.Table
    (show_rows, highlight_row, highlight_col, cell_center), но десятки
    надписей заменены одной картинкой на строку: так кадр рисуется заметно
    быстрее. Фон ячеек лежит под картинкой, поэтому подсветка не
    перекрывает текст.
    """

    def __init__(self, scene: Scene, x: float, y: float, cols: Sequence[float],
                 rows: Sequence[Sequence[str]], header: Optional[Sequence[str]] = None,
                 row_h: float = 0.4, size: float = 10.0, mono: bool = True,
                 fc: str = "#ffffff", head_fc: str = "#eef1f5", ec: str = "#c3c9d1",
                 z: float = 2.0, scale: float = 1.0):
        """!
        @brief Создаёт таблицу (x, y — левый верхний угол).
        @param scene Сцена.
        @param x Левый край.
        @param y Верхний край.
        @param cols Ширины столбцов.
        @param rows Строки.
        @param header Заголовки или None.
        @param row_h Высота строки.
        @param size Кегль.
        @param mono Моноширинный шрифт ячеек.
        @param fc Заливка ячеек.
        @param head_fc Заливка шапки.
        @param ec Цвет сетки.
        @param z Порядок наложения.
        @param scale Чёткость картинок.
        """
        self.x, self.y, self.cols, self.row_h = x, y, list(cols), row_h
        self.xl = np.r_[0.0, np.cumsum(self.cols)]
        ## @brief Полная ширина.
        self.width = float(self.xl[-1])
        self.bg: Dict[Tuple[int, int], Rect] = {}
        self.cover: Dict[int, Rect] = {}
        start = 0
        all_rows = []
        if header is not None:
            all_rows.append((-1, list(header), head_fc, False, "bold"))
            start = 1
        for r, row in enumerate(rows):
            all_rows.append((r, list(row), fc, mono, "normal"))
        H_ = len(all_rows) * row_h
        fig = Figure(figsize=(self.width * 0.8, H_ * 0.8), dpi=100 * scale)
        fig.patch.set_alpha(0.0)
        canvas = FigureCanvasAgg(fig)
        for k, (r, cells, cfc, cmono, wt) in enumerate(all_rows):
            ytop = y - k * row_h
            for c, w in enumerate(self.cols):
                self.bg[(r, c)] = scene.add(Rect(x + self.xl[c], ytop, w, row_h, fc=cfc, ec=ec,
                                                 lw=1.0, r=0.0, anchor="tl", z=z))
            self.cover[r] = scene.add(Rect(x - 0.03, ytop + 0.01, self.width + 0.06, row_h + 0.02,
                                           fc="#ffffff", ec="none", lw=0, r=0.0, anchor="tl",
                                           z=z + 0.6))
            self.cover[r].p0["alpha"] = 0.0
            for c in range(len(self.cols)):
                self.bg[(r, c)].p0["alpha"] = 0.0
            for c, txt in enumerate(cells):
                fig.text((self.xl[c] + self.cols[c] / 2) / self.width, 1 - (k + 0.5) / len(all_rows),
                         txt, ha="center", va="center", fontsize=size, fontweight=wt, color=INK,
                         family="DejaVu Sans Mono" if cmono else "DejaVu Sans")
        canvas.draw()
        arr = np.asarray(canvas.buffer_rgba()).copy()
        ## @brief Картинка всего текста таблицы.
        self.image = scene.add(Img(arr, x + self.width / 2, y - H_ / 2, self.width, H_, z=z + 0.4))
        self.image.p0["alpha"] = 0.0
        self.n_rows = len(rows)
        self._start = start
        ## @brief Полная высота.
        self.height = H_

    def show_rows(self, t: float, step: float = 0.12, dur: float = 0.35) -> "_ImgTable":
        """!
        @brief Шапка появляется в момент t, строки — по очереди (белые шторки уходят).
        @details До этого момента ни фон, ни шторки таблицы не рисуются.
        @param t Начало.
        @param step Пауза между строками.
        @param dur Длительность появления строки.
        @return self.
        """
        self.image.set(t - 0.01, alpha=1.0)
        for rect in self.bg.values():
            rect.set(t - 0.01, alpha=1.0)
        for r, cv in self.cover.items():
            tt = t if r < 0 else t + (r + 1) * step
            cv.set(t - 0.01, alpha=1.0)
            cv.to(tt, dur, "inout", alpha=0.0)
        return self

    def hide(self, t: float, dur: float = 0.5) -> "_ImgTable":
        """!
        @brief Плавно скрывает всю таблицу.
        @param t Начало.
        @param dur Длительность.
        @return self.
        """
        self.image.hide(t, dur)
        for rect in self.bg.values():
            rect.hide(t, dur)
        return self

    def highlight_row(self, t: float, r: int, color="#ffe8a3", dur: float = 0.3) -> "_ImgTable":
        """!
        @brief Перекрашивает фон строки.
        @param t Начало.
        @param r Строка.
        @param color Цвет.
        @param dur Длительность.
        @return self.
        """
        for c in range(len(self.cols)):
            self.bg[(r, c)].to(t, dur, "inout", fc=color)
        return self

    def highlight_col(self, t: float, c: int, color="#ffe8a3", dur: float = 0.3,
                      with_header: bool = True) -> "_ImgTable":
        """!
        @brief Перекрашивает фон столбца.
        @param t Начало.
        @param c Столбец.
        @param color Цвет.
        @param dur Длительность.
        @param with_header Красить и шапку.
        @return self.
        """
        for (r, cc), rect in self.bg.items():
            if cc == c and (r >= 0 or with_header):
                rect.to(t, dur, "inout", fc=color)
        return self

    def row_top(self, r: int) -> float:
        """!
        @brief Верхний край строки r.
        @param r Строка (-1 — шапка).
        @return y.
        """
        return self.y - (r + self._start) * self.row_h


def _text_image(lines: Sequence[Tuple[str, str]], w: float, line_h: float, size: float = 10.0,
                mono: bool = True, scale: float = 1.0) -> np.ndarray:
    """!
    @brief Несколько строк текста (каждая своим цветом) одной прозрачной картинкой.
    @param lines Пары (текст, цвет) сверху вниз.
    @param w Ширина, единицы.
    @param line_h Шаг строк, единицы.
    @param size Кегль.
    @param mono Моноширинный шрифт.
    @param scale Чёткость.
    @return Массив RGBA uint8.
    """
    n = max(1, len(lines))
    fig = Figure(figsize=(w * 0.8, n * line_h * 0.8), dpi=100 * scale)
    fig.patch.set_alpha(0.0)
    canvas = FigureCanvasAgg(fig)
    for k, (s, col) in enumerate(lines):
        fig.text(0.0, 1.0 - (k + 0.5) / n, s, ha="left", va="center", fontsize=size,
                 family="DejaVu Sans Mono" if mono else "DejaVu Sans", color=col)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


class GridScene(Scene):
    """!
    @brief Метрики качества, число умножений и заполнение сетки M x r.

    @details На примерах валидации показано, как ClassificationMetrics.all
    сравнивает ответ с правдой по классу, зданию (// 10) и этажу (% 10);
    затем online_mac = 13·r·M + 2·M и запись GridResult. Потом сетка
    точностей M x r заполняется по строкам отчёта в том же порядке, что в
    ApSelectionStudy.run, серые клетки — недопустимые ранги, рамка —
    лучший r для каждого M.
    """
    chapter = CHAPTER
    title = "Сетка M x r: точность, время, умножения"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        d = _prep(ex)
        sel = ex.report.selection
        M = int(ex.demo_m)
        r0 = int(ex.demo_r)
        n_cls = len(ex.classes_lab)
        row0 = next((row for row in sel.rows if row.m == M and row.r == r0), ex.best_by_m[M])
        full = ex.full
        blocks = _log_blocks(ex)

        boxes = _top_chain(self, [
            ("ApSelectionStudy.run", "for r in usable", "lib"),
            ("ApSelectionModel", ".recognize(xva_scaled, r)", "lib"),
            ("ClassificationMetrics", ".all(pred, yva)", "math"),
            ("ClassificationMetrics", f".online_mac(m, r, {n_cls})", "math"),
            ("GridResult", "(m, r, …, acc, …, mac)", "data"),
        ], 0.3, dynamic=(0,))
        b_run, b_rec, b_all, b_mac, b_res = boxes

        # --- метрики на примерах
        t = 0.4
        self.say(t, 6.0, "Как понять, хорошо ли угадали? Метка класса = здание · 10 + этаж, "
                         "поэтому из неё легко достать и здание, и этаж.")
        self.code(t, 17.6, "math_core.py · ClassificationMetrics.all()")
        b_rec.lit(t + 0.6, 2.6)
        _send(self, [_bottom(b_rec), (_bottom(b_rec)[0], 6.5), (3.5, 6.5), (3.5, 6.25)],
              t + 0.8, f"pred: {ex.n_val} меток (M = {M}, r = {r0})", dur=1.2, keep=0.6)
        yva = ex.yva
        pred = d.pred

        def _mark(ok: bool) -> str:
            """!
            @brief Значок совпадения для ячейки таблицы.
            @param ok Совпало ли.
            @return «✓» или «×».
            """
            return "✓" if ok else "×"

        rows = []
        for i in d.metric_rows:
            tv, pv = int(yva[i]), int(pred[i])
            rows.append([str(i), str(tv), str(pv), _mark(pv == tv), _mark(pv // 10 == tv // 10),
                         _mark(pv % 10 == tv % 10)])
        mtab = _ImgTable(self, 0.55, 6.2, [1.45, 1.05, 1.05, 1.0, 1.1, 1.0], rows,
                         header=["строка", "правда", "ответ", "класс", "здание", "этаж"],
                         row_h=0.42, size=10.5)
        mtab.show_rows(t + 2.2, step=0.3)
        # значки ✓/× пока закрыты шторками цвета фона ячеек
        m_cov = {}
        for r in range(len(rows)):
            for c in (3, 4, 5):
                cv = self.add(Rect(0.55 + float(mtab.xl[c]) + 0.03, mtab.row_top(r) - 0.03,
                                   mtab.cols[c] - 0.06, mtab.row_h - 0.06, fc="#ffffff",
                                   ec="none", lw=0, r=0.0, anchor="tl", z=2.5))
                cv.p0["alpha"] = 0.0
                cv.set(t + 2.19, alpha=1.0)
                m_cov[(r, c)] = cv
        fx = 8.3
        f0 = self.add(Text(fx, 6.0, "метка = здание · 10 + этаж", size=10.5, ha="left"))
        f0.show(t + 2.6, 0.4)
        t = 6.2
        self.say(t, 11.8, "Ответ сравнивается с правдой три раза: весь класс, только здание "
                          "(// 10) и только этаж (% 10).")
        b_all.lit(t, 17.0)
        forms = ["класс:  pred == true", "здание: pred // 10 == true // 10",
                 "этаж:   pred % 10 == true % 10"]
        f_tx = []
        for k, s in enumerate(forms):
            tx = self.add(Text(fx, 5.4 - 0.45 * k, s, size=10.5, mono=True, ha="left"))
            tx.show(t + 0.4 + 1.2 * k, 0.4)
            f_tx.append(tx)
            for r in range(len(rows)):
                cv = m_cov[(r, 3 + k)]
                cv.to(t + 0.6 + 1.2 * k, 0.3, "inout", fc="#fff4c2")
                cv.to(t + 0.8 + 1.2 * k + 0.15 * r, 0.3, "inout", alpha=0.0)
            mtab.highlight_col(t + 0.6 + 1.2 * k, 3 + k, color="#fff4c2")
            mtab.highlight_col(t + 1.7 + 1.2 * k, 3 + k, color="#ffffff")

        t = 12.0
        self.say(t, 17.6, f"Доля верных по всем {ex.n_val} отпечаткам — это и есть точность. "
                          f"При M = {M} и r = {r0} класс угадан в {row0.acc * 100:.2f}\u00a0% случаев.")
        res_t = _label(self, 0.55, 3.55, f"доля верных по всем {ex.n_val} отпечаткам:", size=10.5,
                       ha="left")
        res_t.show(t + 0.3, 0.4)
        chips = []
        for k, (name, v) in enumerate((("класс", row0.acc), ("здание", row0.building),
                                       ("этаж", row0.floor))):
            ch = self.add(Box(1.75 + 2.5 * k, 2.95, 2.3, 0.5, f"{name} {v * 100:.2f} %",
                              kind="model", size=11))
            ch.show(t + 1.6 + 0.3 * k, 0.4)
            chips.append(ch)
        _send(self, [_bottom(b_all), (_bottom(b_all)[0], 6.5), (12.7, 6.5), (12.7, 2.95),
                     (8.95, 2.95)], t + 0.3, "(acc, bacc, facc)", dur=1.6, keep=0.6)
        line_r0 = ""
        for s in blocks.get(M, [])[1:]:
            if s.startswith(f"r = {r0}:"):
                line_r0 = s
        log0 = _label(self, 0.55, 2.25, line_r0, size=9, mono=True, ha="left", color=MUTED)
        log0.show(t + 3.0, 0.5)

        # --- число умножений
        t = 17.8
        self.say(t, 23.4, f"А сколько это стоит? Считаем умножения: {n_cls} классов × r "
                          f"направлений × M чисел, плюс 2M на нормирование строки.")
        self.code(t, 29.2, "math_core.py · ClassificationMetrics.online_mac()")
        for a in [f0] + f_tx:
            a.hide(t, 0.4)
        b_mac.lit(t + 0.2, 28.6)
        mac_t = _label(self, 11.9, 6.0, "умножений на один отпечаток:", size=10.5)
        mac_t.show(t + 0.4, 0.4)
        mac_f = _label(self, 11.9, 5.35, r"$%d \cdot r \cdot M + 2 \cdot M$" % n_cls, size=17)
        mac_f.show(t + 0.9, 0.5)
        ratio = ex.mac_full / max(1, ex.mac_demo)
        m1 = _label(self, 8.6, 4.55, f"M = {M}, r = {r0}:", size=10.5, mono=True, ha="left")
        m1v = _label(self, 15.6, 4.55, f"{n_cls}·{r0}·{M} + 2·{M} = {ex.mac_demo}", size=10.5,
                     mono=True, ha="right")
        m2 = _label(self, 8.6, 4.1, f"M = {d.n_features}, r = {full.r}:", size=10.5, mono=True,
                    ha="left")
        m2v = _label(self, 15.6, 4.1, f"{n_cls}·{full.r}·{d.n_features} + 2·{d.n_features} = "
                                f"{ex.mac_full}", size=10.5, mono=True, ha="right")
        for k, a in enumerate((m1, m1v, m2, m2v)):
            a.show(t + 2.2 + 0.5 * (k // 2), 0.4)
        _send(self, [_bottom(b_mac), (_bottom(b_mac)[0], 6.5), (15.45, 6.5), (15.45, 4.8)],
              t + 1.6, str(ex.mac_demo), dur=1.0, keep=0.6)
        t = 23.6
        times_w = _plural(round(ratio), "раз", "раза", "раз")
        self.say(t, 29.0, f"Маленькая модель делает {ex.mac_demo} умножений, полная — "
                          f"{ex.mac_full}: в {ratio:.0f} {times_w} больше работы.")
        rt = _label(self, 11.9, 3.55, f"в {ratio:.0f} {times_w} больше умножений у полной матрицы",
                    size=11, weight="bold", color="#bf3a30")
        rt.show(t + 0.6, 0.5)

        # --- GridResult
        t = 29.2
        self.say(t, 34.8, "Всё складывается в одну запись GridResult — по одной на каждую "
                          "пару M и r.")
        self.code(t, 34.8, "research.py · GridResult")
        b_res.lit(t + 0.2, 34.4)
        gr = (f"GridResult(m={row0.m}, r={row0.r}, train_time={row0.train_time:.4f},\n"
              f"  rec_time={row0.rec_time:.5f}, acc={row0.acc:.4f},\n"
              f"  building={row0.building:.4f}, floor={row0.floor:.4f},\n"
              f"  mac={row0.mac}, n_pred_classes={row0.n_pred_classes})")
        gw = measure(gr, 9.5, mono=True)[0] + 0.4
        g_box = self.add(Box(15.65 - gw / 2, 2.35, gw, 1.2, gr, kind="data", size=9.5,
                             weight="normal", mono=True))
        for a in (mac_t, mac_f, m1, m1v, m2, m2v, rt):
            a.hide(t, 0.4)
        _send(self, [_bottom(b_res), (_bottom(b_res)[0], 3.0)], t + 0.3, None, keep=1.0)
        g_box.show(t + 0.9, 0.5)

        # --- сетка M x r
        t = 35.0
        for a in [mtab, res_t, log0, g_box] + chips:
            a.hide(t, 0.5)
        acc = sel.grid("acc") * 100
        m_list = list(sel.m_grid)
        r_list = list(sel.ranks)
        nm, nr = acc.shape
        cw, chh = 0.56, 0.4
        gx0, gy0 = 1.55, 6.05
        vmin, vmax = float(np.nanmin(acc)), float(np.nanmax(acc))
        lab_w, head_h = 1.0, 0.34
        g_img = self.add(Img(_grid_image(acc, m_list, r_list, cw, chh, lab_w, head_h, vmin, vmax),
                             gx0 - lab_w + (lab_w + nr * cw) / 2,
                             gy0 + head_h - (head_h + nm * chh) / 2, lab_w + nr * cw,
                             head_h + nm * chh))
        g_img.show(t + 0.2, 0.4)
        covers = []
        for i in range(nm):
            cv = self.add(Rect(gx0 - 0.01, gy0 - (i + 1) * chh - 0.01, nr * cw + 0.02, chh + 0.02,
                               fc="#ffffff", ec="none", lw=0, r=0.0, anchor="ll", z=2.0))
            cv.show(t + 0.15, 0.05)
            covers.append(cv)
        row_mark = self.add(Rect(gx0 - lab_w, gy0, lab_w + nr * cw, chh, fc="none", ec="#c86812",
                                 lw=2.0, r=0.03, anchor="tl", z=3.2))
        panel = self.add(Rect(6.2, 2.45, 9.45, 3.8, fc="#fbfbfc", ec="#c3c9d1", lw=1.0, r=0.06,
                              anchor="ll"))
        panel.show(t + 0.3, 0.4)
        p_t = _label(self, 6.35, 6.05, "отчёт в окне исследования:", size=9.5, ha="left",
                     color=MUTED)
        p_t.show(t + 0.4, 0.4)
        n_lines = 1 + nr
        lw_, lh_, ltop = 9.25, 0.34, 5.85
        l_cover = self.add(Rect(6.25, ltop - n_lines * lh_, lw_ + 0.15, n_lines * lh_,
                                fc="#fbfbfc", ec="none", lw=0, r=0.0, anchor="ll", z=2.3))
        l_cover.show(t + 0.3, 0.05)
        prev_img = None
        lg1 = self.add(Rect(0.75, 1.75, 0.3, 0.22, fc=BAD_GRAY, ec="none", r=0.02))
        lg1t = _label(self, 1.0, 1.75, "серая — ранг недопустим (r > M − 1 или больше базиса)",
                      size=9, ha="left", color=MUTED)
        lg2 = self.add(Rect(0.75, 1.42, 0.3, 0.22, fc="none", ec="#d62728", lw=2.0, r=0.0))
        lg2t = _label(self, 1.0, 1.42, "рамка — лучший r для этого M (наибольшая точность)",
                      size=9, ha="left", color=MUTED)
        self.say(t, 41.0, f"Теперь перебор: сколько роутеров (M) и сколько направлений (r) "
                          f"взять. Начинаем с M = {m_list[0]}: допустимы только r ≤ "
                          f"{min(m_list[0] - 1, d.min_rank_by_m.get(m_list[0], m_list[0]))}.")
        self.code(t, 63.0, "research.py · ApSelectionStudy.run()")
        lg1.show(t + 3.0, 0.4)
        lg1t.show(t + 3.0, 0.4)

        tt = t + 1.2
        frames: Dict[int, Rect] = {}
        for i, m in enumerate(m_list):
            blk = blocks.get(m, [])
            slow = i == 0
            mid = i in (1, 2)
            dt = 0.6 if slow else (0.32 if mid else 0.14)
            b_run.sub.change(tt, f"m = {m}: for r in usable", 0.25)
            if i == 0:
                row_mark.show(tt, 0.3)
            else:
                row_mark.move(tt - 0.3, 0.3, y=gy0 - i * chh)
            blk_lines = (blk + [""] * n_lines)[:n_lines]
            im = self.add(Img(_lines_image(blk_lines, lw_, lh_), 6.35 + lw_ / 2,
                              ltop - n_lines * lh_ / 2, lw_, n_lines * lh_, z=2.2))
            if prev_img is not None:
                prev_img.hide(tt - 0.3, 0.25)
            l_cover.set(tt - 0.04, h=n_lines * lh_)
            im.show(tt - 0.02, 0.05)
            l_cover.to(tt, 0.25, "inout", h=(n_lines - 1) * lh_)
            for k in range(1, len(blk)):
                l_cover.to(tt + dt * (k - 1) + 0.1, min(0.25, dt * 0.9), "inout",
                           h=(n_lines - 1 - k) * lh_)
            prev_img = im
            if slow or mid:
                for j in range(nr):
                    when = tt + dt * j + 0.2
                    covers[i].to(when, min(0.3, dt * 0.9), "inout", x=gx0 + (j + 1) * cw - 0.01,
                                 w=(nr - j - 1) * cw + 0.02)
                    if slow and np.isfinite(acc[i, j]):
                        cx = gx0 + (j + 0.5) * cw
                        _send(self, [_bottom(b_res), (_bottom(b_res)[0], 6.62), (cx, 6.62)],
                              when - 0.9, f"acc={acc[i, j] / 100:.4f}", dur=0.7, keep=0.0,
                              trim=(0.3, 0.05), size=9.5)
            else:
                covers[i].to(tt + 0.2, dt * nr, "linear", x=gx0 + nr * cw + 0.01, w=0.0)
            b = ex.best_by_m.get(m)
            if b is not None and b.r in r_list:
                j = r_list.index(b.r)
                fr = self.add(Rect(gx0 + j * cw, gy0 - i * chh, cw, chh, fc="none", ec="#d62728",
                                   lw=2.2, r=0.0, anchor="tl", z=3.0))
                fr.show(tt + dt * nr + 0.3, 0.3)
                frames[m] = fr
            tt += dt * nr + (1.6 if slow else (0.9 if mid else 0.55))
            if i == 0:
                lg2.show(tt - 0.8, 0.4)
                lg2t.show(tt - 0.8, 0.4)
        t_end = tt
        self.say(41.2, 47.0, "Строки отчёта появляются в окне сразу, а клетки сетки заполняются "
                             "настоящими точностями.")
        accs_m = [ex.best_by_m[m].acc for m in m_list if m in ex.best_by_m]
        if all(b >= a for a, b in zip(accs_m, accs_m[1:])):
            more = "Чем больше роутеров, тем лучше угадывает."
        else:
            more = "Больше роутеров — обычно лучше угадывает."
        self.say(47.2, max(53.0, t_end), more + " А r нужно подбирать: больше направлений — "
                                                "не всегда лучше.")
        t = max(53.2, t_end + 0.2)
        bb = max((ex.best_by_m[m] for m in m_list if m in ex.best_by_m),
                 key=lambda row: (row.acc, row.m))
        if bb.m == d.n_features:
            best_txt = (f"Лучше всех — полная матрица: M = {bb.m}, r = {bb.r}, "
                        f"{bb.acc * 100:.2f}\u00a0%.")
        else:
            best_txt = (f"Лучше всех — M = {bb.m}, r = {bb.r}: {bb.acc * 100:.2f}\u00a0% — даже "
                        f"лучше полной матрицы ({full.acc * 100:.2f}\u00a0%).")
        self.say(t, t + 6.0, "Рамка отмечает лучший r для каждого M. " + best_txt)
        if bb.m in frames:
            frames[bb.m].pulse(t + 0.6)
        row_mark.hide(t + 0.2, 0.4)
        self.duration = t + 6.6


# ----------------------------------------------------------------------------
# D4. Итоги: сводная таблица, допуски, вырождение
# ----------------------------------------------------------------------------

def _split_tol(line: str) -> Tuple[str, str]:
    """!
    @brief Делит строку допуска из отчёта на две части перед «умножений».
    @param line Строка без лишних пробелов.
    @return (первая часть, вторая часть или "").
    """
    k = line.find(" умножений")
    if k < 0:
        return line, ""
    return line[:k], line[k + 1:]


class Summary(Scene):
    """!
    @brief Итоги ApSelectionStudy: _summary, _tolerances, _degeneracy.

    @details Сводная таблица лучших r для каждого M (точность, Δ к полной
    матрице, умножений на отпечаток), затем для допусков 0.5 / 1 / 2 / 5 п.п.
    подсвечиваются подходящие строки и выбирается наименьшее M (строки
    отчёта — настоящие), в конце — проверка на вырождение: распределения
    предсказаний и истинных меток, ответ большинством и отпечатки без
    отобранных AP.
    """
    chapter = CHAPTER
    title = "Итоги: допуск и проверка на вырождение"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        sel = ex.report.selection
        full = ex.full
        ms = sorted(ex.best_by_m)
        M = int(ex.demo_m)

        boxes = _top_chain(self, [
            ("ApSelectionStudy.run", "best_by_m: max по acc", "lib"),
            ("ApSelectionStudy", "._summary(best_by_m, full)", "lib"),
            ("ApSelectionStudy", "._tolerances(…)", "lib"),
            ("ApSelectionStudy", "._degeneracy(…)", "lib"),
            ("ApSelectionResult", "tolerances, degeneracy", "data"),
        ], 0.3)
        b_run, b_sum, b_tol, b_deg, b_res = boxes

        # --- сводная таблица
        t = 0.4
        self.say(t, 6.0, "Теперь итоги. Для каждого M программа оставляет лучший r — тот, где "
                         "точность самая высокая.")
        self.code(t, 16.6, "research.py · ApSelectionStudy._summary()")
        b_run.lit(t + 0.4, 3.0)
        rows = []
        for m in ms:
            row = ex.best_by_m[m]
            rows.append([str(m), str(row.r), f"{row.acc * 100:.2f}%",
                         f"{(row.acc - full.acc) * 100:+.2f}", str(row.mac)])
        tx0, ty0, rh = 0.5, 6.3, 0.4
        tab = _ImgTable(self, tx0, ty0, [0.8, 0.6, 1.35, 1.45, 1.6], rows,
                        header=["M", "r", "точность", "Δ к полной", "умнож./отп."],
                        row_h=rh, size=10)
        tw_ = tab.width
        _send(self, [_bottom(b_run), (_bottom(b_run)[0], 6.6), (tx0 + 3.0, 6.6), (tx0 + 3.0, 6.32)],
              t + 0.8, f"best_by_m: {len(ms)} строк", dur=1.0, keep=0.6, trim=(0.3, 0.05))
        tab.show_rows(t + 2.0, step=0.22)
        bm = self.add(Text(tx0, ty0 - rh * (len(rows) + 1) - 0.3,
                           "max(строки этого M, key=acc)", size=9.5, mono=True, ha="left",
                           color=MUTED))
        bm.show(t + 3.8, 0.4)
        k_full = ms.index(full.m) if full.m in ms else len(ms) - 1
        tab.highlight_row(t + 4.4, k_full, color="#dcebfa")

        t = 6.2
        dM = (ex.best_by_m[M].acc - full.acc) * 100 if M in ex.best_by_m else 0.0
        self.say(t, 11.6, f"Получилась сводная таблица. Δ — насколько вариант хуже полной матрицы: "
                          f"при M = {M} это {dM:+.2f} п.п. (процентных пункта).")
        b_sum.lit(t, 16.0)
        tab.highlight_col(t + 0.6, 3, color="#fff4c2")
        tab.highlight_col(t + 4.6, 3, color="#ffffff")
        if M in ms:
            tab.highlight_row(t + 1.2, ms.index(M), color="#fde6cc")
        t = 11.8
        self.say(t, 16.6, "А в последнем столбце — сколько умножений нужно на один отпечаток: "
                          "чем меньше, тем быстрее работает.")
        tab.highlight_col(t + 0.4, 4, color="#fff4c2")
        tab.highlight_col(t + 4.2, 4, color="#ffffff")
        tab.highlight_row(t + 4.4, k_full, color="#dcebfa")
        if M in ms:
            tab.highlight_row(t + 4.4, ms.index(M), color="#ffffff")

        # --- допуски
        t = 16.8
        self.say(t, 25.4, "Какую потерю точности можно стерпеть? Программа пробует допуски 0.5, "
                          "1, 2 и 5 процентных пунктов и для каждого ищет самое маленькое M.")
        self.code(t, 37.0, "research.py · ApSelectionStudy._tolerances()")
        b_tol.lit(t, 36.0)
        rx = 6.85
        tol_t = self.add(Text(rx, 6.2, "наименьшее M, где точность ≥ полной − допуск", size=10.5,
                              ha="left"))
        tol_t.show(t + 0.3, 0.4)
        thr = self.add(Text(rx, 5.65, "", size=10.5, mono=True, ha="left"))
        frame = self.add(Rect(tx0 - 0.03, ty0 - rh, tw_ + 0.06, rh, fc="none", ec="#2e8540",
                              lw=2.4, r=0.02, anchor="tl", z=3.0))
        tol_lines = [_split_tol(_log_line(ex, f"допуск {tr.tolerance * 100:4.1f} п.п."))
                     for tr in sel.tolerances]
        tol_actors = []
        tt = t + 1.2
        prev_fit: List[int] = []
        for k, tr in enumerate(sel.tolerances):
            tol = tr.tolerance
            thr_v = (full.acc - tol) * 100
            thr.change(tt, f"порог = {full.acc * 100:.2f}% − {tol * 100:.1f} п.п. = {thr_v:.2f}%")
            if k == 0:
                thr.show(tt, 0.3)
            fit = [i for i, m in enumerate(ms) if ex.best_by_m[m].acc >= full.acc - tol]
            for i in range(len(ms)):
                col = "#d9f0d9" if i in fit else "#ffffff"
                if (i in fit) != (i in prev_fit) or k == 0:
                    tab.highlight_row(tt + 0.5, i, color=col, dur=0.4)
            prev_fit = fit
            if tr.row is not None and tr.row.m in ms:
                i0 = ms.index(tr.row.m)
                if k == 0:
                    frame.set(tt + 0.9, y=ty0 - rh * (i0 + 1))
                    frame.show(tt + 0.9, 0.3)
                else:
                    frame.move(tt + 0.9, 0.5, y=ty0 - rh * (i0 + 1))
            l1, l2 = tol_lines[k]
            y1 = 4.95 - 0.8 * k
            iw = 8.75
            a1 = self.add(Img(_text_image([(l1, INK), ("   " + l2, MUTED)], iw, 0.32),
                              rx + iw / 2,
                              y1 - 0.16, iw, 0.64, z=4.0))
            a1.show(tt + 1.3, 0.5)
            tol_actors.append(a1)
            _send(self, [(tx0 + tw_ + 0.05, ty0 - rh * (ms.index(tr.row.m) + 1.5)
                          if tr.row is not None and tr.row.m in ms else 4.0),
                         (rx - 0.1, y1)], tt + 0.9, None, keep=0.6, lw=1.6, head=0.12)
            tt += 2.0
        reduced_ok = [tr for tr in sel.tolerances if tr.row is not None and tr.row.m != full.m]
        t = max(25.6, tt - 0.4)
        if not reduced_ok:
            msg = (f"Здесь даже допуск {sel.tolerances[-1].tolerance * 100:.0f} п.п. не позволяет "
                   f"урезать роутеры: подходит только полная матрица, M = {full.m}.")
        else:
            tr = reduced_ok[0]
            msg = (f"При допуске {tr.tolerance * 100:.1f} п.п. хватает M = {tr.row.m}: умножений "
                   f"в {tr.speedup:.1f} раза меньше, память базисов — {tr.memory * 100:.1f}\u00a0%.")
        self.say(t, t + 5.4, msg)
        note = self.add(Text(rx, 1.6, f"во сколько раз меньше = {full.mac} / mac;   память = "
                                      f"{len(ex.classes_lab)}·r·M / ({len(ex.classes_lab)}·"
                                      f"{full.r}·{full.m})", size=9.5, mono=True, ha="left",
                             color=MUTED))
        note.show(t + 5.6, 0.4)
        self.say(t + 5.6, 36.6, "Для подходящего варианта считается выигрыш: во сколько раз меньше "
                             "умножений и сколько памяти займут базисы.")

        # --- вырождение
        t = 36.8
        dg = sel.degeneracy
        for a in [tol_t, thr, note] + tol_actors:
            a.hide(t, 0.5)
        frame.hide(t, 0.4)
        for i in range(len(ms)):
            tab.highlight_row(t + 0.2, i, color="#ffffff", dur=0.3)
        self.code(t, 59.0, "research.py · ApSelectionStudy._degeneracy()")
        b_deg.lit(t, 58.0)
        if dg is None:
            self.say(t, 42.0, "Сокращённых вариантов нет — проверять на вырождение нечего.")
            self.duration = 42.6
            return
        i_p = ms.index(dg.m) if dg.m in ms else 0
        tab.highlight_row(t + 0.8, i_p, color="#fde6cc")
        self.say(t, 42.2, f"Последняя проверка — не хитрит ли модель. Берём лучший сокращённый "
                          f"вариант: M = {dg.m}, r = {dg.r}.")
        d_t = self.add(Text(rx, 6.2, f"M = {dg.m}, r = {dg.r}: сколько раз назван класс и сколько "
                                     f"их на самом деле", size=10.5, ha="left"))
        d_t.show(t + 0.6, 0.4)
        _send(self, [(tx0 + tw_ + 0.05, ty0 - rh * (i_p + 1.5)), (rx + 0.6, 5.3)], t + 0.8,
              f"recognize(xva, r = {dg.r})", dur=1.0, keep=0.6, curve=0.1, trim=(1.4, 0.2))
        classes = sorted(set(dg.true_classes.tolist()) | set(dg.pred_classes.tolist()))
        true = dict(zip(dg.true_classes.tolist(), dg.true_counts.tolist()))
        pred = dict(zip(dg.pred_classes.tolist(), dg.pred_counts.tolist()))
        tv = [true.get(c, 0) for c in classes]
        pv = [pred.get(c, 0) for c in classes]
        vmax = float(max(tv + pv)) or 1.0
        bx0, bw, by0, bh = rx + 0.25, 8.4, 2.95, 2.0
        step = bw / len(classes)
        b_true = self.add(Bars(bx0 - 0.2 * step, by0, bw, bh, tv, vmax=vmax, color="#4c72b0",
                               gap=0.62))
        b_pred = self.add(Bars(bx0 + 0.2 * step, by0, bw, bh, pv, vmax=vmax, color="#e07b00",
                               gap=0.62, baseline=False))
        t = 42.4
        b_true.show(t - 2.0, 0.3)
        b_true.grow(t - 1.9, 0.8, stagger=0.06)
        b_pred.show(t - 0.6, 0.3)
        b_pred.grow(t - 0.5, 0.8, stagger=0.06)
        c_tx = []
        for i, c in enumerate(classes):
            tx = self.add(Text(bx0 + (i + 0.5) * step - 0.2 * step, by0 - 0.2, str(int(c)), size=9,
                               mono=True))
            tx.show(t - 1.9, 0.3)
            c_tx.append(tx)
        lg = [(self.add(Rect(rx + 0.4, 5.5, 0.3, 0.2, fc="#4c72b0", ec="none", r=0.02)),
               self.add(Text(rx + 0.62, 5.5, "истинных меток", size=9.5, ha="left"))),
              (self.add(Rect(rx + 2.9, 5.5, 0.3, 0.2, fc="#e07b00", ec="none", r=0.02)),
               self.add(Text(rx + 3.12, 5.5, "предсказаний", size=9.5, ha="left")))]
        for k, (a, b) in enumerate(lg):
            a.show(t - 1.8 + 1.4 * k, 0.3)
            b.show(t - 1.8 + 1.4 * k, 0.3)
        n_pred_cls = len(dg.pred_classes)
        if n_pred_cls >= len(dg.true_classes) - 1:
            msg = ("Синие — сколько отпечатков каждого класса на самом деле, оранжевые — сколько "
                   "раз программа его назвала. Они похожи: ответы не «одни и те же».")
        else:
            msg = (f"Синие — сколько отпечатков каждого класса на самом деле, оранжевые — ответы "
                   f"программы: они собрались лишь в {n_pred_cls} классах.")
        self.say(t, 48.2, msg)
        t = 48.4
        lines = [_log_line(ex, "точность тривиального"), _log_line(ex, "достигнутая точность"),
                 _log_line(ex, "отпечатков без единой")]
        warn = _log_line(ex, "ВНИМАНИЕ")
        if warn:
            lines.append(warn)
        l_act = []
        iw = 8.75
        for k, s in enumerate(lines):
            tx = self.add(Img(_text_image([(s, "#bf3a30" if s.startswith("ВНИМАНИЕ") else INK)],
                                          iw, 0.36), rx + iw / 2, 2.35 - 0.36 * k,
                              iw, 0.36,
                              z=4.0))
            tx.show(t + 0.3 + (0 if k < 2 else 6.0) + 0.6 * min(k, 1), 0.4)
            l_act.append(tx)
        better = dg.accuracy > dg.majority + 1e-9
        self.say(t, 54.2, f"Если всегда отвечать самым частым классом, угадаешь лишь "
                          f"{dg.majority * 100:.2f}\u00a0%. А модель угадывает {dg.accuracy * 100:.2f}\u00a0% — "
                          + ("она правда работает." if better else "это не лучше угадывания!"))
        t = 54.4
        if dg.empty > 0:
            fp = _plural(dg.empty, "отпечаток", "отпечатка", "отпечатков")
            hear = "не слышит" if _plural(dg.empty, "1", "2", "5") == "1" else "не слышат"
            msg = (f"И ещё: {dg.empty} {fp} из {ex.n_val} {hear} ни одного из {dg.m} отобранных "
                   f"роутеров. У них все энергии равны 0, и ответ — всегда первый класс "
                   f"({int(ex.classes_lab[0])}).")
        else:
            msg = (f"Отпечатков, где не слышен ни один из {dg.m} отобранных роутеров, нет — "
                   f"каждому есть что сравнить.")
        self.say(t, 60.0, msg)
        l_act[2].pulse(t + 0.8)
        b_res.lit(t + 1.0, 59.4)
        self.duration = 60.6


# ----------------------------------------------------------------------------
# D5. Эталоны в исследовании
# ----------------------------------------------------------------------------

class Prototypes(Scene):
    """!
    @brief PrototypeStudy: эталоны классов, скалярное произведение и косинус.

    @details Все 13 эталонов (средние нормированных векторов класса) —
    настоящая матрица отчёта картинкой, рядом их длины. Отпечаток ex.v_row в
    полном представлении (520 WAP, длина 1) умножается скалярно на каждый
    эталон (ex.v_dot), затем делится на длины эталонов — косинусы
    (ex.v_cos). В конце — общая точность обоих вариантов и сравнение с SVD
    из отчёта.
    """
    chapter = CHAPTER
    title = "Эталоны в исследовании"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        pr = ex.report.prototypes
        if pr is None:
            self.say(0.4, 5.0, "Исследование эталонов в этом прогоне было отключено.")
            self.duration = 5.6
            return
        full = ex.full
        classes = [int(c) for c in pr.classes]
        n = len(classes)
        P = np.asarray(pr.prototypes, dtype=float)
        norms = list(ex.proto_norms)
        dot = list(ex.v_dot)
        cos = list(ex.v_cos)
        x_full = RssiNormalizer().full(np.asarray(ex.v_raw)[None, :])[0]

        boxes = _top_chain(self, [
            ("PrototypeStudy.run", "xtr, xva = norm.full(…)", "lib"),
            ("RssiNormalizer.full", "unit → normalize_energy", "lib"),
            ("PrototypeClassifier", ".fit(xtr, ytr)", "math"),
            ("PrototypeClassifier", ".scores(x) = x @ P.T", "math"),
            ("ClassificationMetrics", ".all(pred, yva)", "math"),
        ], 0.3)
        b_run, b_full, b_fit, b_sc, b_met = boxes

        # --- эталоны
        t = 0.4
        self.say(t, 6.0, "Есть и совсем простой способ — эталоны. Эталон класса — это «средний "
                         "отпечаток» этого этажа.")
        self.code(t, 12.0, "research.py · PrototypeStudy.run()")
        ix0, iw, top, rh = 1.35, 5.2, 5.75, 0.27
        ih = rh * n
        vmax = float(P.max()) or 1.0
        p_img = self.add(Img(_rgba(np.where(P > 0, P, np.nan), "viridis", 0.0, vmax, bad=BAD_GRAY),
                             ix0 + iw / 2, top - ih / 2, iw, ih))
        lab_img = self.add(Img(_text_image([(str(c), INK) for c in classes], 0.5, rh, size=9),
                               0.8 + 0.25, top - ih / 2, 0.5, ih, z=4.0))
        cap = self.add(Text(ix0 + iw / 2, top - ih - 0.25, f"WAP 1 … {P.shape[1]}", size=9.5,
                            color=MUTED))
        p_head = self.add(Text(ix0 + iw / 2, top + 0.62, f"P: {n} эталонов x {P.shape[1]} WAP",
                               size=10, mono=True))
        b_run.lit(0.9, 8.4)
        xa = ix0 + 1.2
        _send(self, [_bottom(b_run), (_bottom(b_run)[0], 6.45), (xa, 6.45), (xa, top + 0.03)],
              1.2, f"xtr_raw: {ex.n_train} x {ex.n_wap}", dur=1.3, keep=0.8, trim=(0.3, 0.05))
        xtr_r = self.add(Rect(ix0, top - ih, iw, ih, fc="#eef1f5", ec="#5f6b7a", lw=1.2, r=0.04,
                              anchor="ll"))
        xtr_t = self.add(Text(ix0 + iw / 2, top - ih / 2 + 0.2,
                              f"xtr_raw: {ex.n_train} x {ex.n_wap}", size=11, mono=True))
        xtr_t2 = self.add(Text(ix0 + iw / 2, top - ih / 2 - 0.2,
                               f"сырые RSSI, дБм ({config.NOT_DETECTED} — не слышно)", size=10,
                               color=MUTED))
        for a in (xtr_r, xtr_t, xtr_t2):
            a.show(2.4, 0.5)
            a.hide(13.2, 0.6)
        t = 6.2
        self.say(t, 11.8, f"Все векторы сначала приводятся к [0, 1] и длине 1 — по всем "
                          f"{ex.n_wap} роутерам, без отбора.")
        b_full.lit(t + 1.0, 11.6)
        xb = ix0 + iw - 1.1
        _send(self, [_bottom(b_full), (_bottom(b_full)[0], 6.45), (xb, 6.45), (xb, top + 0.03)],
              t + 1.2, f"norm.full(xtr_raw): {ex.n_train} x {ex.n_wap}", dur=1.2, keep=0.8,
              trim=(0.3, 0.05))
        fx = 13.9
        f_full = self.add(Text(fx, 5.3, "[0, 1]  →  ‖x‖ = 1", size=12, mono=True))
        f_full.show(t + 1.6, 0.4)
        xtr_t.change(t + 2.2, f"xtr: {ex.n_train} x {ex.n_wap}", 0.5)
        xtr_t2.change(t + 2.2, "[0, 1], каждая строка длины 1", 0.5)
        xtr_r.pulse(t + 2.3)

        t = 12.0
        self.say(t, 17.6, f"Отпечатки класса складываются и делятся на их количество. Получается "
                          f"{n} эталонов — по строке на класс.")
        self.code(t, 17.6, "math_core.py · PrototypeClassifier.fit()")
        b_fit.lit(t, 17.4)
        f_full.hide(t, 0.4)
        f_p = _label(self, fx, 5.2, r"$p_c = \dfrac{x_1 + x_2 + \dots + x_{N_c}}{N_c}$", size=14)
        f_p.show(t + 0.4, 0.5)
        n_c = self.add(Text(fx, 4.35, f"класс {classes[0]}: N_c = {int(pr.counts[0])}", size=10.5,
                            mono=True))
        n_c.show(t + 1.0, 0.4)
        xb = ix0 + iw - 0.45
        _send(self, [_bottom(b_fit), (_bottom(b_fit)[0], 6.62), (xb, 6.62), (xb, top + 0.03)],
              t + 0.4, f"{n} средних", dur=1.0, keep=0.6, trim=(0.3, 0.05))
        p_head.show(t + 1.2, 0.4)
        p_img.show(t + 1.4, 0.8)
        lab_img.show(t + 1.6, 0.5)
        cap.show(t + 1.6, 0.4)
        nx = ix0 + iw + 0.15
        nm_img = self.add(Img(_text_image([(f"{v:.3f}", INK) for v in norms], 0.75, rh, size=9),
                              nx + 0.375, top - ih / 2, 0.75, ih, z=4.0))
        nm_head = self.add(Text(nx + 0.36, top + 0.2, "‖p_c‖", size=10))
        nm_img.show(t + 3.0, 0.5)
        nm_head.show(t + 3.0, 0.5)
        nm_note = self.add(Text(fx, 3.75, "длины эталонов разные", size=10, color=MUTED))
        nm_note.show(t + 3.4, 0.4)

        # --- скалярные произведения
        t = 17.8
        self.say(t, 23.4, f"Наш отпечаток (строка {ex.v_row} проверки) скалярно умножается на "
                          f"каждый эталон: совпали громкие роутеры — число большое.")
        self.code(t, 35.0, "math_core.py · PrototypeClassifier.scores()")
        for a in (f_p, n_c, nm_note):
            a.hide(t, 0.4)
        p_head.hide(t, 0.3)
        xs = self.add(Img(_rgba(np.where(x_full > 0, x_full, np.nan)[None, :], "viridis", 0.0,
                                float(x_full.max()) or 1.0, bad=BAD_GRAY),
                          ix0 + iw / 2, top + 0.38, iw, 0.24))
        xs_lab = self.add(Text(ix0 - 0.12, top + 0.38, "x", size=11, weight="bold", ha="right"))
        xs_cap = self.add(Text(ix0 + iw / 2, top + 0.72, f"x = full(строка {ex.v_row}): слышно "
                                                         f"{ex.v_count} из {ex.n_wap}, длина 1",
                               size=9.5))
        xs.show(t + 0.4, 0.5)
        xs_lab.show(t + 0.4, 0.4)
        xs_cap.show(t + 0.5, 0.4)
        f_s = _label(self, fx, 5.3, r"$s_c = x \cdot p_c$", size=16)
        f_s.show(t + 1.0, 0.5)
        f_code = self.add(Text(fx, 4.55, "scores = x @ P.T", size=10.5, mono=True))
        f_code.show(t + 1.5, 0.4)
        b_sc.lit(t + 0.8, 34.6)
        bx0 = nx + 1.1
        sc = 2.9 / max(max(dot), max(cos), 1e-9)
        hbars, vals = [], []
        row_mark = self.add(Rect(ix0 - 0.04, top + 0.02, iw + 0.08, rh + 0.04, fc="none",
                                 ec=FLOW, lw=2.2, r=0.02, anchor="tl", z=3.0))
        row_mark.show(t + 2.0, 0.2)
        for i in range(n):
            yb = top - (i + 1) * rh + rh * 0.15
            hb = self.add(Rect(bx0, yb, 0.0, rh * 0.7, fc=BAR, ec="none", r=0.0, anchor="ll"))
            tt = t + 2.0 + 0.32 * i
            if i > 0:
                row_mark.move(tt - 0.15, 0.15, y=top - i * rh + 0.02)
            hb.to(tt, 0.35, "out", w=max(0.0, dot[i] * sc))
            vt = self.add(Text(bx0 + max(0.0, dot[i] * sc) + 0.08, yb + rh * 0.35, _num(dot[i]),
                               size=9, mono=True, ha="left"))
            vt.show(tt + 0.1, 0.3)
            hbars.append(hb)
            vals.append(vt)
        row_mark.hide(t + 2.0 + 0.32 * n, 0.3)
        k_dot = classes.index(int(ex.v_dot_pred))
        t = 23.6
        ok = int(ex.v_dot_pred) == int(ex.v_true)
        self.say(t, 29.2, f"Побеждает самое большое произведение — класс {ex.v_dot_pred}"
                          + (", и это правильный ответ." if ok else
                             f", а правильный — {ex.v_true}."))
        hbars[k_dot].to(t + 0.4, 0.5, fc=WIN)
        hbars[k_dot].pulse(t + 0.6)
        f_arg = self.add(Text(fx, 3.75, f"argmax → класс {ex.v_dot_pred}", size=11, mono=True,
                              color=WIN))
        f_arg.show(t + 0.8, 0.4)

        # --- косинус
        t = 29.4
        self.say(t, 35.0, "Но у эталонов разная длина: где отпечатки разбросаны, средний вектор "
                          "короче. Это мешает честному сравнению.")
        nm_img.pulse(t + 0.6)
        nm_head.pulse(t + 0.6)
        lo = int(np.argmin(norms))
        hi = int(np.argmax(norms))
        n_hl = []
        for k in (lo, hi):
            r_ = self.add(Rect(nx - 0.03, top - k * rh, 0.8, rh, fc="none", ec="#bf3a30", lw=1.8,
                               r=0.02, anchor="tl", z=4.2))
            r_.show(t + 1.2, 0.3)
            r_.hide(t + 5.0, 0.4)
            n_hl.append(r_)
        t = 35.2
        self.say(t, 41.0, "Поэтому второй вариант приводит эталоны к длине 1 — остаётся косинус "
                          "угла: важно только направление.")
        self.code(t, 47.0, "math_core.py · RssiMath.normalize_energy()")
        for a in (f_s, f_code, f_arg):
            a.hide(t, 0.4)
        f_c = _label(self, fx, 5.2, r"$\cos(x, p_c) = \dfrac{x \cdot p_c}{\|x\|\,\|p_c\|}$",
                     size=13)
        f_c.show(t + 0.4, 0.5)
        f_c2 = self.add(Text(fx, 4.3, "‖x‖ = 1", size=11, mono=True))
        f_c2.show(t + 1.0, 0.4)
        f_c3 = self.add(Text(fx, 3.8, "PrototypeClassifier(normalize=True)", size=9, mono=True,
                             color=MUTED))
        f_c3.show(t + 1.4, 0.4)
        ex_k = classes.index(int(ex.v_true))
        f_c4 = self.add(Text(fx, 3.2, f"класс {classes[ex_k]}: {dot[ex_k]:.4f} / {norms[ex_k]:.4f} "
                                      f"= {cos[ex_k]:.4f}",
                             size=10.5, mono=True))
        f_c4.show(t + 2.0, 0.4)
        for i in range(n):
            tt = t + 2.4 + 0.1 * i
            hbars[i].to(tt, 0.8, "inout", w=max(0.0, cos[i] * sc))
            vals[i].to(tt, 0.8, "inout", x=bx0 + max(0.0, cos[i] * sc) + 0.08)
            vals[i].change(tt + 0.2, _num(cos[i]), 0.5)
        k_cos = classes.index(int(ex.v_cos_pred))
        t = 41.2
        okc = int(ex.v_cos_pred) == int(ex.v_true)
        same = int(ex.v_cos_pred) == int(ex.v_dot_pred)
        self.say(t, 47.0, f"С косинусом побеждает класс {ex.v_cos_pred}"
                          + (" — снова он." if same else ".")
                          + (" Ответ правильный." if okc else f" Правильный — {ex.v_true}."))
        for i in range(n):
            hbars[i].to(t + 0.3, 0.4, fc=WIN if i == k_cos else BAR)
        hbars[k_cos].pulse(t + 0.6)
        f_arg2 = self.add(Text(fx, 2.6, f"argmax → класс {ex.v_cos_pred}", size=11, mono=True,
                               color=WIN))
        f_arg2.show(t + 0.8, 0.4)

        # --- итог на всей проверке
        t = 47.2
        self.code(t, 59.4, "research.py · PrototypeStudy._evaluate()")
        b_met.lit(t, 58.0)
        for a in [f_c, f_c2, f_c3, f_c4, f_arg2, xs, xs_lab, xs_cap] + hbars + vals:
            a.hide(t, 0.5)
        accs = [pr.dot.accuracy * 100, pr.cosine.accuracy * 100, full.acc * 100]
        names = ["эталон · x", "косинус", f"SVD, M = {full.m}, r = {full.r}"]
        cols_ = ["#4c72b0", "#e07b00", "#7a828c"]
        abx, aby, abw, abh = 8.6, 2.95, 5.4, 2.75
        ab = self.add(Bars(abx, aby, abw, abh, accs, vmax=100.0, colors=cols_, gap=0.35))
        ab.show(t + 0.5, 0.3)
        ab.grow(t + 0.6, 0.8, stagger=0.4)
        for i, (v, nm_) in enumerate(zip(accs, names)):
            xc = abx + (i + 0.5) * ab.bw
            a1 = self.add(Text(xc, aby + ab.height_of(v) + 0.18, f"{v:.2f} %", size=10.5,
                               weight="bold"))
            a2 = self.add(Text(xc, aby - 0.22, nm_, size=9.5))
            a1.show(t + 1.2 + 0.4 * i, 0.4)
            a2.show(t + 0.7, 0.4)
        ab_t = self.add(Text(abx + abw / 2, 6.25, f"точность на всей проверке ({ex.n_val} "
                                                  f"отпечатков)", size=10.5))
        ab_t.show(t + 0.5, 0.4)
        self.say(t, 53.0, f"На всей проверке: скалярное произведение — {accs[0]:.2f}\u00a0%, косинус — "
                          f"{accs[1]:.2f}\u00a0%, а SVD на полной матрице — {accs[2]:.2f}\u00a0%.")
        t = 53.2
        lines = [_log_line(ex, "время построения"),
                 _log_line(ex, "скалярное произведение: acc="),
                 _log_line(ex, "косинус (эталон длины 1)"),
                 _log_line(ex, "Δ accuracy")]
        lines = [s for s in lines if s]
        iw2 = 8.3
        lg = self.add(Img(_text_image([(s, INK) for s in lines], iw2, 0.3), 7.5 + iw2 / 2,
                          1.3 + 0.15 * max(1, len(lines)), iw2, 0.3 * max(1, len(lines)), z=4.0))
        lg.show(t + 0.3, 0.5)
        dd = (pr.dot.accuracy - full.acc) * 100
        if dd < 0:
            fin = (f"Эталоны строятся и сравниваются очень быстро, но SVD угадывает точнее: "
                   f"разница {dd:+.2f} п.п. — как в последней строке отчёта.")
        else:
            fin = (f"Эталоны строятся и сравниваются очень быстро и угадывают не хуже SVD: "
                   f"разница {dd:+.2f} п.п. — как в последней строке отчёта.")
        self.say(t, 59.4, fin)
        self.duration = 60.0


# ----------------------------------------------------------------------------
# D6. Готово: отчёт и графики
# ----------------------------------------------------------------------------

def _shrink(img: np.ndarray, k: int) -> np.ndarray:
    """!
    @brief Уменьшает картинку в k раз усреднением блоков k x k.
    @param img RGBA uint8.
    @param k Целый множитель.
    @return RGBA uint8.
    """
    h, w = (img.shape[0] // k) * k, (img.shape[1] // k) * k
    a = img[:h, :w].astype(float).reshape(h // k, k, w // k, k, img.shape[2]).mean(axis=(1, 3))
    return (a + 0.5).astype(np.uint8)


## @brief Сколько первых вкладок исследования показывает презентация: вкладки
## параллельного распознавания (CPU/GPU) появились позже и в сцены не входят.
PLOTS_SHOWN = 9


def _plot_images(ex) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """!
    @brief Все 9 графиков ResearchPlotter по настоящему отчёту (кэш ex._r2_plots).
    @details Каждый график рисуется тем же методом, что в
    ResearchController._draw_plots, в отдельной Figure(figsize=(8, 5.5)).
    @param ex Examples.
    @return [(название вкладки, картинка, миниатюра)].
    """
    cached = getattr(ex, "_r2_plots", None)
    if cached is not None:
        return cached
    out = []
    for title, draw in list(ResearchPlotter().plots().items())[:PLOTS_SHOWN]:
        fig = Figure(figsize=(8, 5.5), dpi=42)
        canvas = FigureCanvasAgg(fig)
        draw(fig, ex.report)
        canvas.draw()
        arr = np.asarray(canvas.buffer_rgba()).copy()
        out.append((title, arr, _shrink(arr, 2)))
    ex._r2_plots = out
    return out


def _spans_image(spans: Sequence[Tuple[float, float, str, str, float]],
                 box: Tuple[float, float, float, float], scale: float = 1.0,
                 ha: str = "left", mono: bool = False) -> np.ndarray:
    """!
    @brief Неподвижные надписи одной прозрачной картинкой.
    @param spans (x, центр y в кадре, текст, цвет, кегль); x — левый край или центр (см. ha).
    @param box Область картинки (x0, y0, x1, y1) в кадре.
    @param scale Чёткость.
    @param ha Выравнивание по x: 'left' или 'center'.
    @param mono Моноширинный шрифт.
    @return RGBA uint8.
    """
    x0, y0, x1, y1 = box
    W_, H_ = x1 - x0, y1 - y0
    fig = Figure(figsize=(W_ * 0.8, H_ * 0.8), dpi=100 * scale)
    fig.patch.set_alpha(0.0)
    canvas = FigureCanvasAgg(fig)
    for x, y, s, col, size in spans:
        fig.text((x - x0) / W_, (y - y0) / H_, s, ha=ha, va="center", fontsize=size,
                 color=col, family="DejaVu Sans Mono" if mono else "DejaVu Sans")
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


def _composite(images: Sequence[np.ndarray], centers: Sequence[Tuple[float, float]],
               w: float, h: float, box: Tuple[float, float, float, float],
               texts: Sequence[Tuple[float, float, str, str, float]] = (),
               interp: str = "antialiased") -> np.ndarray:
    """!
    @brief Несколько миниатюр (и подписи к ним) одной картинкой, как они лежат в кадре.
    @param images Миниатюры RGBA.
    @param centers Центры миниатюр в кадре.
    @param w Ширина миниатюры.
    @param h Высота миниатюры.
    @param box Область картинки (x0, y0, x1, y1) в кадре.
    @param texts Подписи (центр x, центр y, текст, цвет, кегль), моноширинным шрифтом.
    @param interp Сглаживание при масштабировании миниатюр.
    @return RGBA uint8 (прозрачный фон).
    """
    x0, y0, x1, y1 = box
    W_, H_ = x1 - x0, y1 - y0
    fig = Figure(figsize=(W_ * 0.8, H_ * 0.8), dpi=100)
    fig.patch.set_alpha(0.0)
    canvas = FigureCanvasAgg(fig)
    for img, (cx, cy) in zip(images, centers):
        ax = fig.add_axes([(cx - w / 2 - x0) / W_, (cy - h / 2 - y0) / H_, w / W_, h / H_])
        ax.imshow(img, aspect="auto", interpolation=interp)
        ax.set_axis_off()
    for x, y, s_, col, size in texts:
        fig.text((x - x0) / W_, (y - y0) / H_, s_, ha="center", va="center", fontsize=size,
                 color=col, family="DejaVu Sans Mono")
    canvas.draw()
    return np.asarray(canvas.buffer_rgba()).copy()


class ReportDone(Scene):
    """!
    @brief Конец расчёта: очередь → _poll → ResearchModel.poll → emit("finished")
    → _on_finished → _draw_plots, 9 настоящих графиков и сохранение отчёта и PNG.

    @details Сверху — цепочка рабочий поток → очередь → главный поток Tk.
    Ниже — упрощённая копия окна ResearchView: поля M и r, «Запустить»,
    «Отчёт…», «PNG графиков…», текстовый отчёт слева и вкладки графиков
    справа. Каждая из 9 вкладок получает настоящий рисунок ResearchPlotter
    (нарисован заранее в отдельной Figure), миниатюры собираются в сетку,
    затем сохраняются файлы с именами ResearchController.FILE_NAMES.
    """
    chapter = CHAPTER
    title = "Готово: отчёт и графики"

    def build(self) -> None:
        """!
        @brief Раскладка и анимация сцены.
        """
        ex = self.ex
        rep = ex.report
        plots = _plot_images(ex)
        n_pl = len(plots)
        files = list(ResearchController.FILE_NAMES)[:PLOTS_SHOWN]

        boxes = _top_chain(self, [
            ("ExperimentRunner", "run() → report", "lib"),
            ("queue.Queue", "(\"finished\", report)", "data"),
            ("ResearchModel", "poll() → emit", "model"),
            ("ResearchController", "_poll() каждые 100 мс", "controller"),
            ("ResearchPlotter", f"plots(): {n_pl} рисунков", "lib"),
        ], 0.2, step=0.2, dynamic=(2, 3))
        b_run, b_q, b_mod, b_ctl, b_plt = boxes
        b_poll = b_fin = b_ctl

        # --- окно ResearchView
        wx0, wx1, wtop, wbot = 0.4, 15.6, 6.35, 1.2
        win = self.add(Window((wx0 + wx1) / 2, (wtop + wbot) / 2, wx1 - wx0, wtop - wbot,
                              "", size=10))
        win.show(0.5, 0.5)
        cx, cy = (wx0 + wx1) / 2, (wtop + wbot) / 2
        z_in = 1.5

        def _row_img(spans: Sequence[Tuple[float, float, str, str, float]], yc: float,
                     ha: str = "left") -> Img:
            """!
            @brief Строка неподвижных надписей окна одной обрезанной картинкой.
            @param spans Надписи (x, y, текст, цвет, кегль).
            @param yc Центр строки по высоте.
            @param ha Выравнивание по x.
            @return Актор-картинка.
            """
            box = (wx0 + 0.05, yc - 0.2, wx1 - 0.05, yc + 0.2)
            arr, dx, dy, wc, hc = _crop_alpha(_spans_image(spans, box, ha=ha),
                                              box[2] - box[0], box[3] - box[1])
            img = self.add(Img(arr, (box[0] + box[2]) / 2 + dx, yc + dy, wc, hc, z=z_in + 0.2))
            img.show(0.5, 0.5)
            return img

        # заголовок окна — картинкой (как Window.title, но без перерисовки текста)
        _row_img([(cx, wtop - Window.BAR / 2, "UJIndoorLoc — исследование: отбор WAP по Фишеру "
                  "и SVD", "#3b4250", 10)], wtop - Window.BAR / 2, ha="center")
        y1, y2 = wtop - 0.42 - 0.27, wtop - 0.42 - 0.7
        x = wx0 + 0.2
        spans1 = []
        rects = []

        def _entry(xl: float, text: str, yy: float, w: Optional[float] = None) -> float:
            """!
            @brief Поле ввода окна: рамка-Rect, текст уходит в общую картинку строки.
            @param xl Левый край.
            @param text Текст поля.
            @param yy Центр по высоте.
            @param w Ширина или None (по тексту).
            @return Правый край поля.
            """
            ww = w if w is not None else measure(text, 9.5)[0] + 0.24
            rects.append(self.add(Rect(xl, yy, ww, 0.34, fc="#ffffff", ec="#a9afb7", lw=1.0,
                                       r=0.03, anchor="ll", z=z_in)))
            rects[-1].p0["y"] = yy - 0.17
            spans1.append((xl + 0.1, text, INK, False))
            return xl + ww

        bw_run = measure("Запустить", 9.5)[0] + 0.32
        bw_png = measure("PNG графиков…", 9.5)[0] + 0.32
        bw_rep = measure("Отчёт…", 9.5)[0] + 0.32
        lab_rep = "Повторов замера:"
        rep_w = measure(str(config.TIMING_REPEATS), 9.5)[0] + 0.5
        tail = (measure(lab_rep, 9.5)[0] + 0.08 + rep_w + 0.22
                + 0.28 + measure("эталоны", 9.5)[0] + 0.25 + bw_run)
        fields = (("M (WAP по Фишеру):", ex.m_text), ("Ранги r:", ex.ranks_text))
        natural = [measure(v, 9.5)[0] + 0.24 for _, v in fields]
        spare = (wx1 - 0.4 - bw_png - bw_rep - x - tail
                 - sum(measure(lab, 9.5)[0] + 0.3 for lab, _ in fields))
        scale = min(1.0, spare / sum(natural))
        for (lab, val), w_nat in zip(fields, natural):
            spans1.append((x, lab, INK, False))
            x += measure(lab, 9.5)[0] + 0.08
            w_e = w_nat * scale
            shown = val                        # узкое поле Tk показывает только начало текста
            while "," in shown and measure(shown, 9.5)[0] + 0.24 > w_e:
                shown = shown[:shown.rfind(",")]
                if measure(shown + ", …", 9.5)[0] + 0.24 <= w_e:
                    shown += ", …"
                    break
            x = _entry(x, shown, y1, w_e) + 0.22
        spans1.append((x, lab_rep, INK, False))
        x += measure(lab_rep, 9.5)[0] + 0.08
        x = _entry(x, f"{config.TIMING_REPEATS} ⇕", y1, rep_w) + 0.22
        rects.append(self.add(Rect(x + 0.1, y1, 0.2, 0.2, fc="#ffffff", ec="#6b7480", lw=1.0,
                                   r=0.03, z=z_in)))
        spans1.append((x + 0.02, "✓", "#2f6db3", False))
        spans1.append((x + 0.28, "эталоны", INK, False))
        x += 0.28 + measure("эталоны", 9.5)[0] + 0.25
        b_go = win.button("Запустить", x + bw_run / 2 - cx, y1 - cy, size=9.5)
        b_png = win.button("PNG графиков…", wx1 - 0.15 - bw_png / 2 - cx, y1 - cy, size=9.5)
        b_rep = win.button("Отчёт…", wx1 - 0.25 - bw_png - bw_rep / 2 - cx, y1 - cy, size=9.5)

        def _btn_label(b: Box, text: str, color) -> Img:
            """!
            @brief Надпись кнопки картинкой (вместо перерисовки текста каждый кадр).
            @param b Кнопка.
            @param text Надпись.
            @param color Цвет.
            @return Актор-картинка (дочерний для кнопки).
            """
            arr, dx, dy, wc, hc = _crop_alpha(
                _spans_image([(0.0, 0.0, text, color, 9.5)], (-1.5, -0.2, 1.5, 0.2), ha="center"),
                3.0, 0.4)
            b.label.p0["text"] = ""
            return b.add(Img(arr, dx, dy, wc, hc, z=b.z + 0.2))

        # надписи кнопок — картинками (нажатие по-прежнему «проседает» вместе с ними)
        go_gray = _btn_label(b_go, "Запустить", "#a9afb7")
        go_ink = _btn_label(b_go, "Запустить", INK)
        go_ink.p0["alpha"] = 0.0
        _btn_label(b_png, "PNG графиков…", INK)
        _btn_label(b_rep, "Отчёт…", INK)
        spans2 = [(wx0 + 0.2, "Валидация:", INK, False),
                  (wx0 + 0.2 + measure("Валидация:", 9.5)[0] + 0.1, config.VAL_CSV_PATH,
                   INK, False)]
        xv = spans2[1][0] + measure(spans2[1][1], 9.5)[0] + 0.25
        bw_val = measure("Файл валидации…", 9.5)[0] + 0.32
        rects.append(self.add(Rect(xv + bw_val / 2, y2, bw_val, 0.36, fc="#f7f7f8", ec="#a9afb7",
                                   lw=1.0, r=0.07, z=z_in)))
        spans2.append((xv + 0.16, "Файл валидации…", INK, False))
        for a in rects:
            a.show(0.5, 0.5)

        # панель отчёта слева
        p_top, p_bot = y2 - 0.3, wbot + 0.5
        lx0, lx1 = wx0 + 0.15, 5.45
        log_bg = self.add(Rect(lx0, p_bot, lx1 - lx0, p_top - p_bot, fc="#ffffff", ec="#a9afb7",
                               lw=1.0, r=0.02, anchor="ll", z=z_in))
        log_bg.show(0.5, 0.5)
        flat = []
        for raw in rep.log_lines:
            flat.extend(str(raw).split("\n"))
        n_vis = int((p_top - p_bot - 0.1) / 0.27)
        lw_ = lx1 - lx0 - 0.15
        lh = (p_top - p_bot - 0.1) / n_vis
        before = flat[:-2][-n_vis:] if len(flat) > 2 else flat
        after = flat[-n_vis:]
        def _log_img(lines: Sequence[str]) -> Img:
            """!
            @brief Видимые строки панели отчёта одной обрезанной картинкой.
            @param lines Строки сверху вниз.
            @return Актор-картинка.
            """
            hh = lh * max(1, len(lines))
            arr, dx, dy, wc, hc = _crop_alpha(_text_image([(s_, INK) for s_ in lines], lw_, lh,
                                                          size=9), lw_, hh)
            return self.add(Img(arr, lx0 + 0.08 + lw_ / 2 + dx, p_top - 0.05 - hh / 2 + dy, wc,
                                hc, z=z_in + 0.2))

        log1 = _log_img(before)
        log2 = _log_img(after)
        log1.show(0.5, 0.5)

        # вкладки
        nb0, nb1 = 5.6, wx1 - 0.15
        tab_y = p_top - 0.17
        tx = nb0
        tab_bg, tab_x, spans_t = [], [], []
        for k, (title, _, _) in enumerate(plots):
            tw = measure(title, 9)[0] + 0.2
            r_ = self.add(Rect(tx, tab_y, tw, 0.32, fc="#e9ebef", ec="#a9afb7", lw=0.9, r=0.03,
                               z=z_in))
            r_.p0["x"] = tx + tw / 2
            r_.show(0.5, 0.5)
            tab_bg.append(r_)
            tab_x.append(tx + tw / 2)
            spans_t.append((tx + 0.1, title, INK, False))
            tx += tw + 0.02
        # неподвижные надписи окна — три узкие картинки (по строке)
        _row_img([(x_, y1, s_, c_, 9.5) for x_, s_, c_, _ in spans1], y1)
        _row_img([(x_, y2, s_, c_, 9.5) for x_, s_, c_, _ in spans2], y2)
        _row_img([(x_, tab_y, s_, c_, 9.0) for x_, s_, c_, _ in spans_t], tab_y)
        area = self.add(Rect(nb0, p_bot, nb1 - nb0, tab_y - 0.16 - p_bot, fc="#ffffff",
                             ec="#a9afb7", lw=1.0, r=0.0, anchor="ll", z=z_in - 0.05))
        area.show(0.5, 0.5)
        # строка состояния и индикатор
        st = self.add(Text(wx0 + 0.2, wbot + 0.24, "Идёт расчёт…", size=9.5, ha="left", z=3))
        st.show(0.5, 0.5)
        pg_x0, pg_w = wx1 - 1.95, 1.7
        pg = self.add(Rect(pg_x0, wbot + 0.24, pg_w, 0.16, fc="#ffffff", ec="#a9afb7", lw=0.9,
                           r=0.03, anchor="ll", z=z_in))
        pg.p0["y"] = wbot + 0.16
        pgb = self.add(Rect(pg_x0 + 0.02, wbot + 0.18, 0.45, 0.12, fc="#2f6db3", ec="none",
                            r=0.02, anchor="ll", z=z_in + 0.1))
        pg.show(0.5, 0.5)
        pgb.show(0.5, 0.5)
        t_stop = 19.4
        tt, right = 0.6, True
        while tt < t_stop:
            pgb.to(tt, 0.9, "inout", x=pg_x0 + (pg_w - 0.49 if right else 0.02))
            right = not right
            tt += 0.95

        # --- рабочий поток -> очередь
        t = 0.6
        self.say(t, 6.4, "Расчёт закончился. Он шёл в отдельном «рабочем» потоке, чтобы окно "
                         "в это время не зависало.")
        self.code(t, 6.4, "models.py · ResearchModel._work()")
        cy_ = 6.66

        def _hop(a: Box, b: Box, t0: float, text: Optional[str], dur: float = 1.0,
                 keep: float = 0.4) -> None:
            """!
            @brief Посылка по «коридору» под цепочкой от плашки a к плашке b.
            @param a Откуда.
            @param b Куда.
            @param t0 Начало.
            @param text Текст посылки или None.
            @param dur Время пути.
            @param keep Сколько держать стрелку после прибытия.
            """
            xa, xb = float(a.p0["x"]), float(b.p0["x"])
            _send(self, [(xa, 6.9), (xa, cy_), (xb, cy_), (xb, 6.9)], t0, text, dur=dur,
                  keep=keep, trim=(0.25, 0.25), size=9.5)

        b_run.lit(t + 0.4, 5.6)
        _hop(b_run, b_q, t + 1.0, "(\"log\", строка)", 1.3)
        _hop(b_run, b_q, t + 3.0, "(\"finished\", report)", 1.4)
        b_q.lit(t + 2.4, 6.4)
        q_n = self.add(Text(float(b_q.p0["x"]) + float(b_q._w) / 2 - 0.12, 7.62, "2", size=9,
                            weight="bold", color="#bf3a30", ha="right"))
        q_n.show(t + 4.7, 0.3)

        # --- опрос раз в 100 мс
        t = 6.6
        self.say(t, 12.4, "Окно само раз в 100 мс заглядывает в «почтовый ящик» — очередь. "
                          "Это делает ResearchController._poll.")
        self.code(t, 12.4, "research_controller.py · ResearchController._poll()")
        for k in range(5):
            b_poll.rect.glow(t + 0.3 + 1.0 * k, 0.15)
            b_poll.rect.unglow(t + 0.6 + 1.0 * k, 0.25)
        _hop(b_poll, b_mod, t + 1.0, "model.poll()", 1.0)
        b_mod.lit(t + 2.0, 12.0)
        xq, xm = float(b_q.p0["x"]), float(b_mod.p0["x"])
        _send(self, [(xq, 6.9), (xq, cy_), (xm, cy_), (xm, 6.9)], t + 2.4, "(\"log\", строка)",
              dur=1.3, keep=0.3, trim=(0.25, 0.25), size=9.5)
        q_n.change(t + 2.5, "1", 0.3)
        _hop(b_mod, b_poll, t + 4.0, "emit(\"log\", line=…)", 1.2)
        xp = float(b_poll.p0["x"])
        a_log = self.add(Arrow([(xp - 0.9, 6.9), (xp - 0.9, 6.45), (3.0, 6.45), (3.0, p_top + 0.02)],
                               color=FLOW, lw=2.0, head=0.15, z=6.5))
        a_log.draw(t + 5.2, 0.6)
        a_log.hide(t + 6.6, 0.4)
        log2.show(t + 5.6, 0.4)
        log1.hide(t + 5.6, 0.4)

        # --- finished
        t = 12.6
        self.say(t, 18.6, "Модель достаёт из ящика «finished» вместе с отчётом, запоминает его "
                          "и рассылает событие всем, кто подписан.")
        self.code(t, 18.6, "models.py · ResearchModel.poll()")
        _send(self, [(xq, 6.9), (xq, cy_), (xm, cy_), (xm, 6.9)], t + 0.4,
              "(\"finished\", report)", dur=1.4, keep=0.3, trim=(0.25, 0.25), size=9.5)
        q_n.change(t + 0.6, "0", 0.3)
        q_n.hide(t + 2.0, 0.4)
        b_mod.sub.change(t + 2.0, "report = payload", 0.4)
        b_mod.lit(t + 2.0, 18.0)
        _hop(b_mod, b_fin, t + 3.0, "emit(\"finished\")", 1.3)
        b_ctl.sub.change(t + 4.3, "_on_finished(report)", 0.4)
        b_fin.lit(t + 4.3, 24.0)

        # --- set_running(False) и ResearchPlotter
        t = 18.8
        self.say(t, 24.4, f"Контроллер выключает режим «идёт расчёт» и просит ResearchPlotter "
                          f"нарисовать все {n_pl} графиков.")
        self.code(t, 24.4, "research_controller.py · ResearchController._on_finished()")
        xf = float(b_fin.p0["x"])
        _send(self, [(xf - 0.6, 6.9), (xf - 0.6, 6.45), (pg_x0 - 0.3, 6.45)], t + 0.1,
              "set_running(False)", dur=1.0, keep=0.3, trim=(0.25, 0.1), size=9.5)
        pg.hide(t + 1.3, 0.4)
        pgb.hide(t + 1.3, 0.4)
        go_gray.hide(t + 1.3, 0.4)
        go_ink.show(t + 1.3, 0.4)
        b_go.pulse(t + 1.4)
        _hop(b_fin, b_plt, t + 2.2, "report", 1.0)
        b_plt.lit(t + 3.2, 44.0)

        # --- 9 рисунков
        t = 24.6
        self.code(t, 44.0, "research_controller.py · ResearchController._draw_plots()")
        b_ctl.sub.change(t, "_draw_plots(report)", 0.4)
        big_w, big_h = 4.05, 2.78
        big_x, big_y = nb0 + 0.12 + big_w / 2, (tab_y - 0.16 + p_bot) / 2
        g_x0, g_dx, g_dy = 10.55, 1.6, 0.97
        th_w, th_h = 1.36, 0.93
        g_top = tab_y - 0.16 - 0.12 - th_h / 2
        g_frame = self.add(Rect(g_x0 - 0.12, p_bot + 0.05, 3 * g_dx + 0.06, tab_y - 0.16 - p_bot - 0.1,
                                fc="none", ec="#c3c9d1", lw=1.0, r=0.04, anchor="ll", z=z_in))
        g_frame.show(t + 0.2, 0.4)
        xpl = float(b_plt.p0["x"])
        a_pl = self.add(Arrow([(xpl, 6.9), (xpl, wtop + 0.03)], color=FLOW, lw=2.0, head=0.13,
                              z=6.5))
        a_pl.draw(t, 0.4)
        bigs, thumbs, comps = [], [], []
        centers = [(g_x0 + (k % 3) * g_dx + th_w / 2, g_top - (k // 3) * g_dy) for k in range(n_pl)]
        cbox = (g_x0 - 0.05, g_top - 2 * g_dy - th_h / 2 - 0.05, g_x0 + 2 * g_dx + th_w + 0.05,
                g_top + th_h / 2 + 0.05)
        tt = t + 0.4
        for k, (title, img, small) in enumerate(plots):
            dt = 2.6 if k < 2 else 1.75
            tok = self.add(Token(xpl, 6.75, "fig", size=9))
            tok.show(tt, 0.15)
            tok.move(tt + 0.1, 0.4, y=wtop + 0.25)
            tok.hide(tt + 0.5, 0.2)
            for j, r_ in enumerate(tab_bg):
                if j == k:
                    r_.to(tt + 0.4, 0.25, fc="#ffffff")
                elif j == k - 1:
                    r_.to(tt + 0.4, 0.25, fc="#e9ebef")
            big = self.add(Img(img, big_x, big_y, big_w, big_h, z=z_in + 0.3))
            big.show(tt + 0.5, 0.4)
            gx = g_x0 + (k % 3) * g_dx + th_w / 2
            gy = g_top - (k // 3) * g_dy
            th = self.add(Img(small, big_x, big_y, big_w, big_h, z=z_in + 0.5))
            th.set(tt + dt - 0.85, alpha=1.0)
            th.p0["alpha"] = 0.0
            th.to(tt + dt - 0.85, 0.75, "inout", x=gx, y=gy, w=th_w, h=th_h)
            if k > 0:
                bigs[-1].hide(tt + 0.5, 0.3)
            t_land = tt + dt - 0.08
            comp = self.add(Img(_composite([p[2] for p in plots[:k + 1]], centers[:k + 1], th_w,
                                           th_h, cbox),
                                (cbox[0] + cbox[2]) / 2, (cbox[1] + cbox[3]) / 2,
                                cbox[2] - cbox[0], cbox[3] - cbox[1], z=z_in + 0.45))
            comp.show(t_land, 0.05)
            th.hide(t_land + 0.08, 0.05)
            if comps:
                comps[-1].hide(t_land + 0.08, 0.05)
            comps.append(comp)
            bigs.append(big)
            thumbs.append(th)
            tt += dt
        a_pl.hide(tt, 0.4)
        self.say(t, 31.0, "Каждый график рисуется в своей вкладке: draw(panel.fig, report), "
                          "затем panel.draw_idle() — и картинка обновляется.")
        self.say(31.2, max(37.0, tt - 6.0), "Это настоящие графики этого расчёта: точность от r, "
                                            "лучшая точность от M, сетка M x r, время, Фишер…")
        self.say(max(37.2, tt - 5.8), tt + 0.4, f"…допуски, диагностика и эталоны. Справа собраны "
                                                f"все {n_pl} вкладок.")
        t = tt + 0.6
        self.say(t, t + 5.0, f"В строке состояния — время всего расчёта: "
                             f"{rep.total_time:.2f} секунды.")
        st.change(t + 0.4, f"Готово за {rep.total_time:.2f} c.")
        b_fin.lit(t + 0.2, t + 1.6)

        # --- Отчёт…
        t = t + 5.2
        self.say(t, t + 5.6, "Кнопка «Отчёт…» сохраняет весь текст отчёта в файл — тот же, что "
                             "виден слева.")
        self.code(t, t + 5.6, "research_controller.py · ResearchController.save_report()")
        cur = self.add(Cursor(9.0, 3.5))
        cur.show(t, 0.3)
        rx_ = float(b_rep.p0["x"]) + cx
        cur.go(t + 0.3, 0.9, rx_, y1 - 0.05)
        cur.click(t + 1.3)
        b_rep.press(t + 1.3)
        f_tok = self.add(Token(3.0, (p_top + p_bot) / 2, "svd_fisher_report.txt", size=9.5))
        f_tok.show(t + 1.8, 0.3)
        f_tok.move(t + 2.0, 1.0, x=3.0, y=wbot + 0.95)
        f_tok.hide(t + 3.2, 0.3)
        st.change(t + 3.2, "Отчёт сохранён: …/svd_fisher_report.txt")

        # --- PNG графиков…
        t = t + 5.8
        self.say(t, t + 6.0, f"А «PNG графиков…» сохраняет все {n_pl} рисунков в выбранную папку — "
                             f"по файлу на каждую вкладку.")
        self.code(t, t + 6.6, "research_controller.py · ResearchController.save_png()")
        px_ = float(b_png.p0["x"]) + cx
        cur.go(t + 0.2, 0.7, px_, y1 - 0.05)
        cur.click(t + 1.0)
        b_png.press(t + 1.0)
        cur.hide(t + 1.6, 0.3)
        bigs[-1].hide(t + 1.2, 0.4)
        fold = self.add(Box(big_x, big_y, big_w, big_h, "", kind="data", z=z_in + 0.4))
        fold.show(t + 1.3, 0.4)
        f_head = self.add(Text(big_x, big_y + big_h / 2 - 0.22,
                               f"папка: {len(files)} файлов, dpi=150",
                               size=10, weight="bold", z=z_in + 0.9))
        f_head.show(t + 1.3, 0.4)
        names = [f"{f}.png" for f in files]
        fl_h = 0.235
        f_list = self.add(Img(_text_image([(s, INK) for s in names], big_w - 0.4, fl_h, size=9),
                              big_x + 0.05, big_y - 0.18, big_w - 0.4, fl_h * len(names),
                              z=z_in + 0.9))
        f_cov = self.add(Rect(big_x - big_w / 2 + 0.15, big_y - 0.18 - fl_h * len(names) / 2,
                              big_w - 0.3, fl_h * len(names), fc=PALETTE["data"][0], ec="none",
                              r=0.0, anchor="ll", z=z_in + 1.0))
        f_list.show(t + 1.5, 0.2)
        f_cov.show(t + 1.3, 0.2)
        sel_fr = self.add(Rect(0, 0, th_w + 0.08, th_h + 0.08, fc="none", ec=FLOW, lw=2.0,
                               r=0.02, z=z_in + 0.8))
        for k in range(n_pl):
            tk = t + 1.8 + 0.42 * k
            gx = g_x0 + (k % 3) * g_dx + th_w / 2
            gy = g_top - (k // 3) * g_dy
            tok = self.add(Token(gx, gy, f"{k + 1:02d}", size=9))
            tok.show(tk, 0.15)
            tok.move(tk + 0.1, 0.45, x=big_x + big_w / 2 - 0.35, y=big_y - 0.18 + fl_h *
                     (len(names) / 2 - k - 0.5))
            tok.hide(tk + 0.5, 0.15)
            if k == 0:
                sel_fr.set(tk - 0.05, x=gx, y=gy)
                sel_fr.show(tk - 0.05, 0.15)
            else:
                sel_fr.move(tk - 0.2, 0.2, x=gx, y=gy)
            f_cov.to(tk + 0.5, 0.2, h=fl_h * (len(names) - k - 1))
        t_info = t + 1.8 + 0.42 * n_pl + 0.4
        sel_fr.hide(t_info - 0.4, 0.3)
        info = self.add(Box(g_x0 + 1.5 * g_dx - 0.06, big_y, 3.3, 0.62, "Готово",
                            sub=f"Сохранено графиков: {n_pl}",
                            kind="plain", size=10.5, sub_size=9.5, sub_mono=False, z=8))
        info.show(t_info, 0.4)
        self.duration = t_info + 3.0


## @brief Сцены модуля по порядку.
SCENES = [SvdTraining, Recognition, GridScene, Summary, Prototypes, ReportDone]
