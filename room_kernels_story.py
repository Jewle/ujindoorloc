# -*- coding: utf-8 -*-
"""!
@file room_kernels_story.py
@brief Анимированный рассказ: определение помещения через ортогональные ядра
мультипликативного разложения (метод из обсуждения с А. Ю. Дороговым).

@details Запуск (файл decomposition_story.py должен лежать рядом):
    python3 room_kernels_story.py                 — показ
    python3 room_kernels_story.py --frames папка  — кадры всех сцен в PNG
Управление: пробел — пауза, → — следующая сцена, ← — предыдущая,
Home — сначала. Внизу окна те же кнопки и скорость.

Пример: отпечатки из 4 чисел, 4 = 2·2, два помещения по два замера.
В UJIApp то же самое делается для 256 = 4·4·4·4 точек доступа.
"""

import math
import os
import sys

from decomposition_story import (BG, BLUE, FONT, GREEN, GREY, H, INK, LIGHT, ORANGE,
                                 PURPLE, RED, W, Player, Stage, ease, lerp, mix, seg)

# ------------------------------------------------------------------ числа примера

## @brief Замеры помещения A.
XA = ([0.36, 0.48, 0.64, 0.48], [0.48, 0.36, 0.48, 0.64])
## @brief Замеры помещения B.
XB = ([0.64, 0.48, 0.36, 0.48], [0.48, 0.64, 0.48, 0.36])
## @brief Проверяемый отпечаток.
PHI = [0.30, 0.50, 0.70, 0.40]


def decompose(x):
    """!
    @brief Разложение вектора из 4 чисел с нормой «длина».
    @param x Четыре числа.
    @return (длины пар, ядра пар, длина верхнего уровня, верхнее ядро).
    """
    lens = [math.hypot(x[0], x[1]), math.hypot(x[2], x[3])]
    k0 = [[x[0] / lens[0], x[1] / lens[0]], [x[2] / lens[1], x[3] / lens[1]]]
    alpha = math.hypot(lens[0], lens[1])
    k1 = [lens[0] / alpha, lens[1] / alpha]
    return lens, k0, alpha, k1


def svd2(cols):
    """!
    @brief Ортогональное ядро 2 × 2 по столбцам-ядрам замеров (через B·Bᵀ).
    @param cols Список векторов из 2 чисел.
    @return (столбец 0, столбец 1, σ0², σ1²); сумма каждого столбца ≥ 0.
    """
    a = sum(v[0] * v[0] for v in cols)
    b = sum(v[0] * v[1] for v in cols)
    c = sum(v[1] * v[1] for v in cols)
    half, root = (a + c) / 2, math.sqrt(((a - c) / 2) ** 2 + b * b)
    l1, l2 = half + root, max(half - root, 0.0)
    e = [b, l1 - a] if abs(b) > 1e-12 else ([1.0, 0.0] if a >= c else [0.0, 1.0])
    n = math.hypot(*e)
    e1 = [e[0] / n, e[1] / n]
    e2 = [-e1[1], e1[0]]
    if e1[0] + e1[1] < 0:
        e1 = [-e1[0], -e1[1]]
    if e2[0] + e2[1] < 0:
        e2 = [-e2[0], -e2[1]]
    return e1, e2, l1, l2


def room_model(xs):
    """!
    @brief Ортогональные ядра и матрица H помещения.
    @param xs Замеры помещения.
    @return (ядра: [U0 при u1=0, U0 при u1=1, U1], строки H по меткам «k1k0»).
    """
    dec = [decompose(x) for x in xs]
    u00 = svd2([d[1][0] for d in dec])
    u01 = svd2([d[1][1] for d in dec])
    u1 = svd2([d[3] for d in dec])
    rows = {}
    for k1 in (0, 1):
        for k0 in (0, 1):
            top = u1[k1]
            rows[f"{k1}{k0}"] = ([top[0] * v for v in u00[k0]] + [top[1] * v for v in u01[k0]])
    return [u00, u01, u1], rows


def dot(a, b):
    """! @brief Скалярное произведение. """
    return sum(x * y for x, y in zip(a, b))


DEC1, DEC2 = decompose(XA[0]), decompose(XA[1])
KA, HA = room_model(XA)
KB, HB = room_model(XB)
ORDER = ["00", "10", "01", "11"]

# ------------------------------------------------------------------ рисование

## @brief Цвета пар (u1 = 0, u1 = 1) и верхнего уровня.
PAIR_COL = (ORANGE, GREEN)
TOP_COL = PURPLE


def f2(v):
    """! @brief Число с двумя знаками. """
    return f"{v:.2f}"


def f4(v):
    """! @brief Число с четырьмя знаками. """
    return f"{v:.4f}"


class Story:
    """!
    @brief Сцены рассказа и их рисование по времени.
    """

    ## @brief Ширина палочки, px.
    BW = 46
    ## @brief Шаг между палочками, px.
    STEP = 60
    ## @brief Дополнительный зазор между парами, px.
    PAIR_GAP = 30

    def __init__(self):
        """! @brief Список сцен. """
        self.scenes = [
            ("Начало", 7, self.s_title),
            ("Задача", 14, self.s_task),
            ("Номер позиции и пары", 12, self.s_digits),
            ("Длина пары", 16, self.s_length),
            ("Ядра нижнего слоя", 14, self.s_kernels0),
            ("Верхний слой", 12, self.s_top),
            ("Собираем обратно", 16, self.s_rebuild),
            ("Второй замер", 10, self.s_x2),
            ("Одноимённые ядра", 12, self.s_same_name),
            ("Главное направление", 24, self.s_svd_geom),
            ("Остальные места", 14, self.s_svd_others),
            ("Ортогональные ядра", 11, self.s_ortho_kernels),
            ("Сборка матрицы H", 26, self.s_build_h),
            ("Строки перпендикулярны", 15, self.s_orth),
            ("Хорошие строки", 13, self.s_order),
            ("Помещение B", 9, self.s_room_b),
            ("Распознавание", 20, self.s_recognize),
            ("То же через слои сети", 22, self.s_network),
            ("Сколько строк брать", 15, self.s_too_many),
            ("В программе", 14, self.s_scale),
            ("Что предположено", 12, self.s_assumptions),
            ("Итог", 10, self.s_end),
        ]

    # ------------------------------------------------ общие элементы
    def bx(self, x0, i):
        """!
        @brief Левый край палочки i (0..3) при левом крае группы x0.
        """
        return x0 + i * self.STEP + (i // 2) * self.PAIR_GAP

    def bars(self, st, x0, base, vals, alpha=1.0, scale=150, colors=None, labels=True,
             upto=4, fmt=f2, label_size=13):
        """!
        @brief Четыре палочки со значениями; цвет по паре (или заданный).
        """
        for i in range(min(upto, len(vals))):
            col = colors[i] if colors else PAIR_COL[i // 2]
            x = self.bx(x0, i)
            h = scale * vals[i]
            if h >= 0:
                st.bar(x, base, self.BW, h, mix(BG, col, alpha))
            else:
                st.c.create_rectangle(x, base, x + self.BW, base - h,
                                      fill=mix(BG, col, alpha * 0.55), outline=mix(BG, col, alpha))
            if labels:
                y = base - h - 12 if h >= 0 else base - h + 12
                st.text(x + self.BW / 2, y, fmt(vals[i]), label_size, mix(BG, INK, alpha))
        st.line(x0 - 8, base, self.bx(x0, 3) + self.BW + 8, base, mix(BG, GREY, alpha), 1)

    def width4(self):
        """! @brief Ширина группы из четырёх палочек, px. """
        return 3 * self.STEP + self.PAIR_GAP + self.BW

    def plane(self, st, cx, cy, R, alpha=1.0, title=None, half=False):
        """!
        @brief Плоскость ядер: оси и дуга окружности радиуса 1.
        """
        g = mix(BG, GREY, alpha)
        st.line(cx - (R * 0.35 if half else 0.15 * R), cy, cx + R * 1.15, cy, g, 1, arrow=True)
        st.line(cx, cy + (R * 0.35 if half else 0.15 * R), cx, cy - R * 1.15, g, 1, arrow=True)
        st.c.create_arc(cx - R, cy - R, cx + R, cy + R, start=0, extent=90, style="arc",
                        outline=mix(BG, LIGHT, alpha) if alpha < 1 else "#c9d1da", dash=(4, 3))
        st.text(cx + R * 1.15, cy + 16, "θ(u0 = 0)", 12, g, anchor="e")
        st.text(cx - 8, cy - R * 1.15, "θ(u0 = 1)", 12, g, anchor="e")
        if title:
            st.text(cx + R * 0.5, cy - R * 1.32, title, 15, mix(BG, INK, alpha), bold=True)

    @staticmethod
    def pt(cx, cy, R, v):
        """! @brief Точка плоскости ядер в пикселях. """
        return cx + R * v[0], cy - R * v[1]

    def kernel_glyph(self, st, x, y, v, color, alpha=1.0, scale=60, label=True):
        """!
        @brief Маленькое ядро: две узкие палочки и числа.
        """
        for j in range(2):
            st.bar(x + j * 40, y, 28, scale * max(v[j], 0), mix(BG, color, alpha))
            if label:
                st.text(x + j * 40 + 14, y + 14, f2(v[j]), 12, mix(BG, INK, alpha))

    # ------------------------------------------------ сцены
    def s_title(self, st, t):
        a = ease(seg(t, 0.05, 0.35))
        b = ease(seg(t, 0.35, 0.7))
        st.text(W / 2, 250, "Какая это комната?", 40, mix(BG, INK, a), bold=True)
        st.text(W / 2, 320, "Ортогональные ядра мультипликативного разложения", 24,
                mix(BG, BLUE, b))
        st.text(W / 2, 370, "метод из обсуждения с А. Ю. Дороговым", 18, mix(BG, GREY, b))
        st.narration("Здание и этаж уже известны. Покажем по шагам, как по отпечатку выбрать "
                     "помещение. Пример крошечный: в отпечатке всего 4 числа.", ease(seg(t, 0.4, 0.8)))

    def s_task(self, st, t):
        a = ease(seg(t, 0.0, 0.2))
        b = ease(seg(t, 0.25, 0.45))
        c = ease(seg(t, 0.55, 0.75))
        st.text(330, 70, "Помещение A: два замера", 20, mix(BG, INK, a), bold=True)
        st.text(950, 70, "Помещение B: два замера", 20, mix(BG, INK, b), bold=True)
        for j in range(2):
            self.bars(st, 60 + j * 300, 300, XA[j], a, colors=[BLUE] * 4)
            st.text(60 + j * 300 + self.width4() / 2, 330, f"x{j + 1}", 15, mix(BG, GREY, a))
            self.bars(st, 680 + j * 300, 300, XB[j], b, colors=[RED] * 4)
            st.text(680 + j * 300 + self.width4() / 2, 330, f"y{j + 1}", 15, mix(BG, GREY, b))
        x0 = W / 2 - self.width4() / 2
        self.bars(st, x0, 600, PHI, c, colors=[INK] * 4)
        st.text(W / 2, 400, "новый отпечаток φ", 20, mix(BG, INK, c), bold=True)
        st.text(x0 + self.width4() + 60, 540, "?", 60, mix(BG, RED, c), bold=True)
        st.narration("Каждая палочка — уровень RSSI одной точки доступа в шкале от 0 до 1. "
                     "В каждом помещении по два замера. Нужно решить, на чьи замеры больше "
                     "похож новый отпечаток φ.")

    def s_digits(self, st, t):
        x0 = W / 2 - self.width4() / 2
        a = ease(seg(t, 0.0, 0.15))
        self.bars(st, x0, 330, XA[0], a)
        b = ease(seg(t, 0.2, 0.45))
        for i in range(4):
            x = self.bx(x0, i) + self.BW / 2
            st.text(x, 360, f"t = {i}", 15, mix(BG, INK, b))
            st.text(x, 390, f"({i // 2}, {i % 2})", 15, mix(BG, BLUE, b), bold=True)
        st.text(x0 - 30, 390, "(u1, u0) =", 15, mix(BG, BLUE, b), anchor="e")
        c = ease(seg(t, 0.5, 0.75))
        for p in range(2):
            xl = self.bx(x0, 2 * p) - 6
            xr = self.bx(x0, 2 * p + 1) + self.BW + 6
            st.line(xl, 420, xl, 432, mix(BG, PAIR_COL[p], c), 3)
            st.line(xl, 432, xr, 432, mix(BG, PAIR_COL[p], c), 3)
            st.line(xr, 420, xr, 432, mix(BG, PAIR_COL[p], c), 3)
            st.text((xl + xr) / 2, 455, f"пара u1 = {p}", 16, mix(BG, PAIR_COL[p], c), bold=True)
        st.text(W / 2, 520, "t = u0 + 2 · u1", 26, mix(BG, INK, ease(seg(t, 0.35, 0.55))))
        st.narration("Номер палочки записываем двумя цифрами: старшей u1 и младшей u0. "
                     "Палочки с одинаковой старшей цифрой образуют пару. Пара — это нижний "
                     "слой разложения.")

    def triangle(self, st, x, y, a, b, color, alpha, sc=260):
        """!
        @brief Прямоугольный треугольник с катетами a, b и гипотенузой.
        """
        p0, p1, p2 = (x, y), (x + sc * a, y), (x + sc * a, y - sc * b)
        st.line(*p0, *p1, mix(BG, BLUE, alpha), 4)
        st.line(*p1, *p2, mix(BG, BLUE, alpha), 4)
        st.line(*p0, *p2, mix(BG, color, alpha), 5)
        st.c.create_rectangle(p1[0] - 12, p1[1] - 12, p1[0], p1[1], outline=mix(BG, GREY, alpha))
        st.text((p0[0] + p1[0]) / 2, y + 18, f2(a), 15, mix(BG, INK, alpha))
        st.text(p1[0] + 30, (p1[1] + p2[1]) / 2, f2(b), 15, mix(BG, INK, alpha))
        h = math.hypot(a, b)
        st.text((p0[0] + p2[0]) / 2 - 30, (p0[1] + p2[1]) / 2 - 12, f2(h), 17,
                mix(BG, color, alpha), bold=True)

    def s_length(self, st, t):
        x = XA[0]
        x0 = 70
        self.bars(st, x0, 330, x, 1.0)
        for p in range(2):
            a = ease(seg(t, 0.1 + 0.42 * p, 0.35 + 0.42 * p))
            cx = 470 + p * 400
            self.triangle(st, cx, 420, x[2 * p], x[2 * p + 1], PAIR_COL[p], a)
            st.text(cx + 120, 480,
                    f"√({f2(x[2 * p])}² + {f2(x[2 * p + 1])}²) = {f2(DEC1[0][p])}",
                    17, mix(BG, INK, a))
            hx = self.bx(x0, 2 * p) - 4
            st.c.create_rectangle(hx, 330 - 150 * max(x[2 * p], x[2 * p + 1]) - 30,
                                  self.bx(x0, 2 * p + 1) + self.BW + 4, 336,
                                  outline=mix(BG, PAIR_COL[p], a), width=2, dash=(5, 3))
        st.text(640, 90, "Длина пары — по теореме Пифагора", 24,
                mix(BG, INK, ease(seg(t, 0, 0.12))), bold=True)
        st.narration("Две палочки пары — как два катета. Длина пары — гипотенуза. Для первой "
                     "пары 0,36 и 0,48 дают 0,60, для второй 0,64 и 0,48 дают 0,80.")

    def s_kernels0(self, st, t):
        x = XA[0]
        x0 = 70
        self.bars(st, x0, 300, x, 1.0 - 0.6 * ease(seg(t, 0.3, 0.5)))
        a = ease(seg(t, 0.15, 0.4))
        for p in range(2):
            gx = 560 + p * 300
            lens = DEC1[0][p]
            st.text(gx + 50, 110, f"пара u1 = {p}: делим на {f2(lens)}", 16,
                    mix(BG, PAIR_COL[p], a), bold=True)
            k = DEC1[1][p]
            for j in range(2):
                st.text(gx + 20 + 60 * j, 138 + 22 * j, f"{f2(x[2 * p + j])} / {f2(lens)}", 14,
                        mix(BG, INK, a))
            m = ease(seg(t, 0.35, 0.6))
            for j in range(2):
                st.bar(gx + 60 * j, 330, 40, 160 * k[j], mix(BG, PAIR_COL[p], m))
                st.text(gx + 20 + 60 * j, 330 - 160 * k[j] - 12, f2(k[j]), 15, mix(BG, INK, m))
            st.text(gx + 50, 360, f"ядро θ0(·; {p})", 17, mix(BG, PAIR_COL[p], m), bold=True)
            st.text(gx + 50, 386, "длина = 1", 14, mix(BG, GREY, m))
        b = ease(seg(t, 0.65, 0.85))
        st.text(W / 2, 470, "Ядро — «форма» пары без её размера. Размеры пар (0.60; 0.80) "
                "уходят наверх.", 18, mix(BG, INK, b))
        for p in range(2):
            st.bar(560 + p * 300 + 30, 640, 40, 120 * DEC1[0][p], mix(BG, TOP_COL, b))
            st.text(560 + p * 300 + 50, 640 - 120 * DEC1[0][p] - 12, f2(DEC1[0][p]), 15,
                    mix(BG, INK, b))
        st.narration("Делим каждую пару на её длину и получаем ядро: «форму» пары длины 1. "
                     "Сами длины пар образуют новый, вдвое более короткий вектор.")

    def s_top(self, st, t):
        a = ease(seg(t, 0.0, 0.2))
        lens = DEC1[0]
        for p in range(2):
            st.bar(300 + p * 70, 330, 46, 150 * lens[p], mix(BG, TOP_COL, a))
            st.text(323 + p * 70, 330 - 150 * lens[p] - 12, f2(lens[p]), 15, mix(BG, INK, a))
        st.text(358, 360, "длины пар", 15, mix(BG, GREY, a))
        b = ease(seg(t, 0.2, 0.45))
        self.triangle(st, 560, 330, lens[0], lens[1], TOP_COL, b, sc=230)
        st.text(700, 380, "√(0.60² + 0.80²) = 1.00 = α", 18, mix(BG, INK, b))
        c = ease(seg(t, 0.5, 0.75))
        for j in range(2):
            st.bar(960 + 60 * j, 330, 40, 160 * DEC1[3][j], mix(BG, TOP_COL, c))
            st.text(980 + 60 * j, 330 - 160 * DEC1[3][j] - 12, f2(DEC1[3][j]), 15,
                    mix(BG, INK, c))
        st.text(1010, 360, "верхнее ядро θ1", 17, mix(BG, TOP_COL, c), bold=True)
        st.narration("С вектором длин делаем то же самое: его длина равна 1, это общий "
                     "множитель α, а сам вектор длин после деления — верхнее ядро θ1.")

    def s_rebuild(self, st, t):
        x0 = W / 2 - self.width4() / 2
        k0, k1, alpha = DEC1[1], DEC1[3], DEC1[2]
        st.text(W / 2, 70, "x(t) = α · θ1(u1) · θ0(u0; u1)", 26, INK, bold=True)
        for j in range(2):
            st.bar(x0 + 70 + 110 * j, 230, 40, 110 * k1[j], TOP_COL)
            st.text(x0 + 90 + 110 * j, 230 - 110 * k1[j] - 12, f2(k1[j]), 13, INK)
        for p in range(2):
            for j in range(2):
                st.bar(self.bx(x0, 2 * p + j) + 3, 400, 40, 110 * k0[p][j], PAIR_COL[p])
                st.text(self.bx(x0, 2 * p + j) + 23, 400 - 110 * k0[p][j] - 12,
                        f2(k0[p][j]), 13, INK)
        for i in range(4):
            a = ease(seg(t, 0.1 + 0.2 * i, 0.25 + 0.2 * i))
            p, j = i // 2, i % 2
            xc = self.bx(x0, i) + self.BW / 2
            st.line(x0 + 90 + 110 * p, 240, xc, 300, mix(BG, RED, a), 3, arrow=True)
            val = alpha * k1[p] * k0[p][j]
            st.bar(self.bx(x0, i), 640, self.BW, 150 * val, mix(BG, BLUE, a))
            st.text(xc, 640 - 150 * val - 12, f2(val), 14, mix(BG, INK, a))
            st.text(xc, 662, f"t={i}", 12, mix(BG, GREY, a))
            if seg(t, 0.1 + 0.2 * i, 0.3 + 0.2 * i) not in (0.0, 1.0) or (i == 3 and t > 0.75):
                st.text(1000, 450, f"t = {i}:  {f2(alpha)} · {f2(k1[p])} · {f2(k0[p][j])} = "
                        f"{f2(val)}", 20, RED, bold=True)
        st.narration("Каждое число замера — произведение по пути сверху вниз: α, затем доля "
                     "его пары в верхнем ядре, затем доля внутри пары. Получился ровно "
                     "исходный замер: разложение ничего не теряет.")

    def s_x2(self, st, t):
        a = ease(seg(t, 0.0, 0.25))
        self.bars(st, 80, 300, XA[1], a)
        st.text(80 + self.width4() / 2, 330, "x2", 16, mix(BG, GREY, a))
        b = ease(seg(t, 0.3, 0.6))
        for p in range(2):
            self.kernel_glyph(st, 520 + p * 130, 300, DEC2[1][p], PAIR_COL[p], b, 110)
            st.text(543 + p * 130, 340, f"θ0(·; {p})", 14, mix(BG, PAIR_COL[p], b), bold=True)
        self.kernel_glyph(st, 840, 300, DEC2[3], TOP_COL, b, 110)
        st.text(863, 340, "θ1", 14, mix(BG, TOP_COL, b), bold=True)
        c = ease(seg(t, 0.65, 0.9))
        st.text(W / 2, 470, "У x2 ядра пар поменялись местами: (0.80; 0.60) и (0.60; 0.80).",
                19, mix(BG, INK, c))
        st.text(W / 2, 505, "Верхнее ядро то же: (0.60; 0.80).", 19, mix(BG, INK, c))
        st.narration("Второй замер помещения A раскладываем так же. Получаем свои три ядра.")

    def s_same_name(self, st, t):
        rows = [("слой 0, пара u1 = 0", 0, PAIR_COL[0]), ("слой 0, пара u1 = 1", 1, PAIR_COL[1]),
                ("слой 1, верх", 2, TOP_COL)]
        a = ease(seg(t, 0.0, 0.2))
        st.text(560, 90, "x1", 20, mix(BG, INK, a), bold=True)
        st.text(760, 90, "x2", 20, mix(BG, INK, a), bold=True)
        for r, (name, idx, col) in enumerate(rows):
            y = 220 + r * 150
            b = ease(seg(t, 0.1 + 0.12 * r, 0.3 + 0.12 * r))
            hi = ease(seg(t, 0.55 + 0.12 * r, 0.65 + 0.12 * r)) * (1 - ease(seg(t, 0.67 + 0.12 * r, 0.75 + 0.12 * r)))
            st.c.create_rectangle(500, y - 100, 860, y + 30, fill=mix(BG, "#fff3d6", hi),
                                  outline=mix(BG, col, b * 0.6))
            st.text(470, y - 30, name, 17, mix(BG, col, b), anchor="e", bold=True)
            for j, d in enumerate((DEC1, DEC2)):
                v = d[1][idx] if idx < 2 else d[3]
                self.kernel_glyph(st, 540 + j * 200, y, v, col, b, 80)
            st.text(960, y - 30, "→  матрица B 2×2", 17, mix(BG, INK, b))
        st.narration("Одноимённые ядра — ядра одного и того же места у разных замеров. Для "
                     "каждого места ставим их столбцами рядом. Получаются три маленькие "
                     "матрицы B.")

    def s_svd_geom(self, st, t):
        cx, cy, R = 250, 560, 380
        self.plane(st, cx, cy, R, 1.0, "пара u1 = 0: ядра x1 и x2 как точки")
        ks = [DEC1[1][0], DEC2[1][0]]
        a = ease(seg(t, 0.0, 0.15))
        for v, nm in zip(ks, ("x1", "x2")):
            px, py = self.pt(cx, cy, R, v)
            st.line(cx, cy, px, py, mix(BG, BLUE, a), 3, arrow=True)
            st.text(px + 22, py - 8, f"{nm} ({f2(v[0])}; {f2(v[1])})", 14, mix(BG, BLUE, a))
        # вращающееся направление
        e1, e2, l1, l2 = KA[0]
        target = math.atan2(e1[1], e1[0])
        sweep = seg(t, 0.15, 0.6)
        settle = ease(seg(t, 0.6, 0.72))
        ang = lerp(0.0, math.pi / 2, sweep) if t < 0.6 else lerp(math.pi / 2, target, settle)
        d = (math.cos(ang), math.sin(ang))
        show = t >= 0.15
        if show:
            st.line(cx - R * 0.2 * d[0], cy + R * 0.2 * d[1], cx + R * 1.1 * d[0],
                    cy - R * 1.1 * d[1], GREY, 2, dash=(6, 4))
            energy = 0.0
            for v in ks:
                pr = v[0] * d[0] + v[1] * d[1]
                energy += pr * pr
                px, py = self.pt(cx, cy, R, v)
                qx, qy = self.pt(cx, cy, R, (pr * d[0], pr * d[1]))
                st.line(px, py, qx, qy, ORANGE, 2, dash=(3, 3))
                st.c.create_oval(qx - 5, qy - 5, qx + 5, qy + 5, fill=ORANGE, outline=ORANGE)
            # шкала энергии
            st.text(870, 120, "сумма квадратов теней", 17, INK, bold=True)
            st.c.create_rectangle(800, 150, 1180, 190, outline=GREY)
            st.c.create_rectangle(800, 150, 800 + 380 * energy / 2.0, 190, fill=ORANGE,
                                  outline=ORANGE)
            st.text(990, 215, f"{energy:.3f}  (наибольшее 1,96)", 15, INK)
            st.text(990, 250, f"угол {math.degrees(ang):.0f}°", 15, GREY)
        b = ease(seg(t, 0.72, 0.85))
        if b > 0:
            for col, v, lam, nm in ((RED, e1, l1, "столбец 0"), (GREEN, e2, l2, "столбец 1")):
                L = math.sqrt(lam) / math.sqrt(l1)
                px, py = self.pt(cx, cy, R * 0.8, (v[0] * L, v[1] * L))
                st.line(cx, cy, px, py, mix(BG, col, b), 5, arrow=True)
            st.text(990, 330, f"столбец 0 = ({f4(e1[0])}; {f4(e1[1])})", 17, mix(BG, RED, b), bold=True)
            st.text(990, 365, f"σ0² = {l1:.2f}", 17, mix(BG, RED, b))
            st.text(990, 410, f"столбец 1 = ({f4(e2[0])}; {f4(e2[1])})", 17, mix(BG, GREEN, b), bold=True)
            st.text(990, 445, f"σ1² = {l2:.2f}", 17, mix(BG, GREEN, b))
            st.text(990, 500, f"доля главного: {l1 / (l1 + l2) * 100:.0f} %", 19,
                    mix(BG, INK, b), bold=True)
        if t < 0.6:
            txt = ("Ищем направление, вдоль которого ядра «вытянуты» сильнее всего. Крутим "
                   "прямую и следим за суммой квадратов теней — проекций ядер на неё.")
        elif t < 0.75:
            txt = "Сумма квадратов теней наибольшая под углом 45°. Это и находит SVD."
        else:
            txt = ("Главное направление — «типичная форма» ядра в помещении, на него 98 % "
                   "энергии. Перпендикуляр к нему — направление различий, 2 %.")
        st.narration(txt)

    def s_svd_others(self, st, t):
        for i, (title, ks, kern, col) in enumerate((
                ("пара u1 = 1", [DEC1[1][1], DEC2[1][1]], KA[1], PAIR_COL[1]),
                ("верхнее ядро", [DEC1[3], DEC2[3]], KA[2], TOP_COL))):
            a = ease(seg(t, 0.05 + 0.4 * i, 0.3 + 0.4 * i))
            cx, cy, R = 140 + i * 600, 560, 330
            self.plane(st, cx, cy, R, a, title)
            for v in ks:
                px, py = self.pt(cx, cy, R, v)
                st.c.create_oval(px - 7, py - 7, px + 7, py + 7, fill=mix(BG, col, a),
                                 outline=mix(BG, col, a))
            e1, e2, l1, l2 = kern
            b = ease(seg(t, 0.2 + 0.4 * i, 0.4 + 0.4 * i))
            px, py = self.pt(cx, cy, R * 0.8, e1)
            st.line(cx, cy, px, py, mix(BG, RED, b), 5, arrow=True)
            L = math.sqrt(l2 / l1) if l1 > 0 else 0
            if L > 1e-6:
                px, py = self.pt(cx, cy, R * 0.8, (e2[0] * L, e2[1] * L))
                st.line(cx, cy, px, py, mix(BG, GREEN, b), 5, arrow=True)
            st.text(cx + R * 0.55, cy + 45, f"главный ({f2(e1[0])}; {f2(e1[1])}), "
                    f"доля {l1 / (l1 + l2) * 100:.0f} %", 15, mix(BG, INK, b))
        st.narration("Вторая пара даёт то же главное направление 45°. У верхнего ядра оба "
                     "замера совпадают: главное направление проходит прямо через них, "
                     "различий нет, доля 100 %.")

    def s_ortho_kernels(self, st, t):
        items = [("U0 при u1 = 0", KA[0], PAIR_COL[0]), ("U0 при u1 = 1", KA[1], PAIR_COL[1]),
                 ("U1 (верх)", KA[2], TOP_COL)]
        for i, (name, (e1, e2, _, _), col) in enumerate(items):
            a = ease(seg(t, 0.05 + 0.2 * i, 0.25 + 0.2 * i))
            x = 160 + i * 360
            st.text(x + 100, 170, name, 20, mix(BG, col, a), bold=True)
            st.c.create_rectangle(x, 200, x + 200, 360, outline=mix(BG, INK, a), width=2)
            for j, (v, cc) in enumerate(((e1, RED), (e2, GREEN))):
                st.c.create_rectangle(x + 8 + j * 96, 208, x + 96 + j * 96, 352,
                                      outline=mix(BG, cc, a), width=2)
                for r in range(2):
                    st.text(x + 52 + j * 96, 250 + r * 60, f4(v[r]), 16, mix(BG, INK, a))
            st.text(x + 52, 380, "главный", 13, mix(BG, RED, a))
            st.text(x + 148, 380, "второй", 13, mix(BG, GREEN, a))
        b = ease(seg(t, 0.7, 0.9))
        st.text(W / 2, 480, "В каждой таблице столбцы длины 1 и перпендикулярны друг другу.", 19,
                mix(BG, INK, b))
        st.narration("Итог SVD — три ортогональных ядра помещения A. Слева в каждом — главный "
                     "столбец, справа — второй.")

    def s_build_h(self, st, t):
        e1, e2, _, _ = KA[2]
        top = (e1, e2)
        bot = [(KA[0][0], KA[0][1]), (KA[1][0], KA[1][1])]
        st.text(W / 2, 50, "H[(k1,k0), (u1,u0)] = U1[u1, k1] · U0,u1[u0, k0]", 22, INK, bold=True)
        steps = len(ORDER)
        for r, lab in enumerate(ORDER):
            k1, k0 = int(lab[0]), int(lab[1])
            a = ease(seg(t, r / steps, r / steps + 0.12))
            if a <= 0:
                continue
            y = 150 + r * 125
            st.text(80, y, f"строка {lab}", 18, mix(BG, INK, a), bold=True, anchor="w")
            cur = seg(t, r / steps, (r + 1) / steps) not in (0.0, 1.0)
            for p in range(2):
                factor = top[k1][p]
                col = bot[p][k0]
                st.text(240 + p * 330, y, f"{f4(factor)} · ({f4(col[0])}; {f4(col[1])})", 15,
                        mix(BG, RED if cur else INK, a), anchor="w")
            row = HA[lab]
            for i in range(4):
                xb = 920 + i * 70
                v = row[i]
                hgt = 70 * v
                colr = PAIR_COL[i // 2]
                if hgt >= 0:
                    st.bar(xb, y + 10, 44, hgt, mix(BG, colr, a))
                else:
                    st.c.create_rectangle(xb, y + 10, xb + 44, y + 10 - hgt,
                                          fill=mix(BG, colr, a * 0.5), outline=mix(BG, colr, a))
                st.text(xb + 22, y + 10 - hgt + (-10 if hgt >= 0 else 10), f2(v), 11,
                        mix(BG, INK, a))
                st.line(xb - 4, y + 10, xb + 48, y + 10, mix(BG, GREY, a), 1)
        if t < 0.25:
            txt = ("Строка 00: берём главные столбцы всех ядер. Верхнее число умножает "
                   "главный столбец своей пары. Это «типичный замер» помещения A.")
        elif t < 0.75:
            txt = ("Строки 10 и 01: в одном из слоёв берём второй столбец. Это «типичный "
                   "замер» плюс одно отклонение.")
        else:
            txt = "Строка 11: вторые столбцы в обоих слоях. Матрица H помещения A собрана."
        st.narration(txt)

    def s_orth(self, st, t):
        r0, r1 = HA["00"], HA["01"]
        a = ease(seg(t, 0.0, 0.15))
        st.text(330, 90, "строка 00 × строка 01, по позициям", 19, mix(BG, INK, a), bold=True)
        prods = [x * y for x, y in zip(r0, r1)]
        for i in range(4):
            b = ease(seg(t, 0.1 + 0.08 * i, 0.2 + 0.08 * i))
            y = 160 + i * 55
            st.text(120, y, f"{f4(r0[i])} · {f4(r1[i])} = {prods[i]:+.4f}", 18,
                    mix(BG, INK, b), anchor="w")
        c = ease(seg(t, 0.45, 0.55))
        st.text(120, 400, f"сумма = {sum(prods):+.4f}  → перпендикулярны", 20, mix(BG, RED, c),
                bold=True, anchor="w")
        d = ease(seg(t, 0.55, 0.8))
        st.text(900, 90, "все пары строк: H · Hᵀ", 19, mix(BG, INK, d), bold=True)
        for i, li in enumerate(ORDER):
            st.text(745, 160 + i * 70, li, 15, mix(BG, GREY, d))
            st.text(800 + i * 90, 125, li, 15, mix(BG, GREY, d))
            for j, lj in enumerate(ORDER):
                v = dot(HA[li], HA[lj])
                cell = ease(seg(t, 0.55 + 0.012 * (4 * i + j), 0.62 + 0.012 * (4 * i + j)))
                st.c.create_rectangle(760 + j * 90, 135 + i * 70, 840 + j * 90, 195 + i * 70,
                                      fill=mix(BG, "#d7e6f5" if i == j else BG, cell),
                                      outline=mix(BG, GREY, cell))
                st.text(800 + j * 90, 165 + i * 70, f"{abs(v):.0f}" if abs(v) < 1e-9 or abs(v - 1) < 1e-9 else f"{v:.2f}",
                        18, mix(BG, INK, cell), bold=i == j)
        st.narration("Перемножаем две строки по позициям и складываем — получается 0: строки "
                     "перпендикулярны. Так для любых двух разных строк, а длина каждой строки "
                     "равна 1. Причина — перпендикулярность столбцов в каждом маленьком ядре.")

    def s_order(self, st, t):
        a = ease(seg(t, 0.0, 0.2))
        st.text(W / 2, 80, "Порядок строк: по сумме цифр |k| = k1 + k0", 24, mix(BG, INK, a),
                bold=True)
        groups = [("|k| = 0", ["00"], "типичный замер"), ("|k| = 1", ["10", "01"],
                  "одно отклонение"), ("|k| = 2", ["11"], "два отклонения")]
        for g, (name, labs, note) in enumerate(groups):
            b = ease(seg(t, 0.1 + 0.15 * g, 0.25 + 0.15 * g))
            y = 170 + g * 80
            st.text(250, y, name, 20, mix(BG, INK, b), anchor="w", bold=True)
            st.text(400, y, "   ".join(labs), 20, mix(BG, BLUE, b), anchor="w", bold=True)
            st.text(620, y, note, 18, mix(BG, GREY, b), anchor="w")
        c = ease(seg(t, 0.6, 0.8))
        st.text(W / 2, 470, "При 256 = 4·4·4·4 строки нумеруются четырьмя цифрами:", 19,
                mix(BG, INK, c))
        st.text(W / 2, 515, "0000 │ 1000 0100 0010 0001 │ 2000 1100 1010 … │ …", 20,
                mix(BG, BLUE, c), bold=True)
        st.text(W / 2, 560, "r = 1, 5, 15, 35 строк", 20, mix(BG, RED, c), bold=True)
        st.narration("Хорошие строки — с малой суммой цифр: сначала 00, потом строки с одним "
                     "отклонением. Первые r строк — базис помещения. Что они самые важные — "
                     "предположение метода.")

    def s_room_b(self, st, t):
        a = ease(seg(t, 0.0, 0.3))
        b = ease(seg(t, 0.35, 0.65))
        st.text(330, 120, "строка 00 помещения A", 20, mix(BG, BLUE, a), bold=True)
        self.bars(st, 200, 380, HA["00"], a, colors=[BLUE] * 4, fmt=f4, scale=330)
        st.text(950, 120, "строка 00 помещения B", 20, mix(BG, RED, b), bold=True)
        self.bars(st, 820, 380, HB["00"], b, colors=[RED] * 4, fmt=f4, scale=330)
        st.narration("Для помещения B всё то же самое. Его типичный замер — зеркальный: "
                     "сильнее первая половина позиций.")

    def s_recognize(self, st, t):
        x0 = 80
        a = ease(seg(t, 0.0, 0.1))
        self.bars(st, x0, 250, PHI, a, colors=[INK] * 4, scale=220)
        st.text(x0 + self.width4() / 2, 280, "φ", 20, mix(BG, INK, a), bold=True)
        for i, (name, row, col) in enumerate((("A", HA["00"], BLUE), ("B", HB["00"], RED))):
            b = ease(seg(t, 0.1 + 0.25 * i, 0.3 + 0.25 * i))
            y = 160 + i * 230
            prods = [p * h for p, h in zip(PHI, row)]
            st.text(470, y - 70, f"φ × строка 00 ({name}), по позициям", 17, mix(BG, col, b),
                    bold=True, anchor="w")
            for j in range(4):
                st.text(470, y - 35 + j * 30, f"{f2(PHI[j])} · {f4(row[j])} = {f4(prods[j])}", 15,
                        mix(BG, INK, b), anchor="w")
            s = sum(prods)
            c = ease(seg(t, 0.2 + 0.25 * i, 0.35 + 0.25 * i))
            st.text(790, y + 15, f"сумма {f4(s)},  E_{name} = {f4(s)}² = {f4(s * s)}", 17,
                    mix(BG, col, c), anchor="w", bold=True)
        d = ease(seg(t, 0.65, 0.85))
        EA, EB = dot(PHI, HA["00"]) ** 2, dot(PHI, HB["00"]) ** 2
        for i, (name, e, col) in enumerate((("A", EA, BLUE), ("B", EB, RED))):
            st.bar(160 + i * 120, 640, 70, 220 * e * d, col)
            st.text(195 + i * 120, 662, f"E_{name}", 16, INK, bold=True)
            st.text(195 + i * 120, 640 - 220 * e * d - 14, f4(e) if d > 0.9 else "", 14, INK)
        win = ease(seg(t, 0.85, 0.95))
        st.text(800, 600, "Ответ: помещение A", 30, mix(BG, BLUE, win), bold=True)
        st.narration("Скалярное произведение отпечатка с базисной строкой — длина «тени» "
                     "отпечатка на неё. Её квадрат — энергия E. У помещения A энергия больше: "
                     "отпечаток ближе к его подпространству.")

    def s_network(self, st, t):
        st.text(W / 2, 50, "Тот же ответ без матрицы H: два слоя маленьких ядер", 22, INK, bold=True)
        xin, xl0, xl1 = 200, 600, 1000
        ys = [180, 280, 430, 530]
        y0 = [230, 480]
        y1 = 355
        U00, U01, U1 = KA[0][0], KA[1][0], KA[2][0]
        g0 = [PHI[0] * U00[0] + PHI[1] * U00[1], PHI[2] * U01[0] + PHI[3] * U01[1]]
        out = g0[0] * U1[0] + g0[1] * U1[1]
        a = ease(seg(t, 0.0, 0.15))
        for i, y in enumerate(ys):
            st.c.create_oval(xin - 26, y - 26, xin + 26, y + 26, outline=mix(BG, INK, a), width=2)
            st.text(xin, y, f2(PHI[i]), 15, mix(BG, INK, a), bold=True)
            st.text(xin - 60, y, f"φ{i}", 15, mix(BG, GREY, a))
        b = ease(seg(t, 0.15, 0.45))
        for p in range(2):
            ker = (U00, U01)[p]
            for j in range(2):
                yi = ys[2 * p + j]
                st.line(xin + 26, yi, xl0 - 40, y0[p], mix(BG, PAIR_COL[p], b), 3)
                st.text((xin + xl0) / 2, (yi + y0[p]) / 2 - 12, f"× {f4(ker[j])}", 14,
                        mix(BG, PAIR_COL[p], b))
            c = ease(seg(t, 0.35, 0.5))
            st.c.create_oval(xl0 - 40, y0[p] - 40, xl0 + 40, y0[p] + 40,
                             outline=mix(BG, PAIR_COL[p], b), width=3)
            st.text(xl0, y0[p], f4(g0[p]), 14, mix(BG, INK, c), bold=True)
        d = ease(seg(t, 0.5, 0.75))
        for p in range(2):
            st.line(xl0 + 40, y0[p], xl1 - 42, y1, mix(BG, TOP_COL, d), 3)
            st.text((xl0 + xl1) / 2, (y0[p] + y1) / 2 - 12, f"× {f4(U1[p])}", 14,
                    mix(BG, TOP_COL, d))
        e = ease(seg(t, 0.7, 0.85))
        st.c.create_oval(xl1 - 42, y1 - 42, xl1 + 42, y1 + 42, outline=mix(BG, TOP_COL, d), width=3)
        st.text(xl1, y1, f4(out), 15, mix(BG, INK, e), bold=True)
        st.text(xl1, y1 + 70, f"= φ · строка 00 = {f4(dot(PHI, HA['00']))}", 16, mix(BG, RED, e), bold=True)
        st.text(xin, 620, "вход", 16, mix(BG, GREY, a))
        st.text(xl0, 620, "слой 0: ядра пар", 16, mix(BG, GREY, b))
        st.text(xl1, 620, "слой 1: верхнее ядро", 16, mix(BG, GREY, d))
        if t < 0.5:
            txt = ("Каждую пару отпечатка умножаем на главный столбец ядра своей пары и "
                   "складываем. Четыре числа превращаются в два.")
        elif t < 0.8:
            txt = "Два числа умножаем на главный столбец верхнего ядра и складываем — одно число."
        else:
            txt = ("Получилось то же число, что через строку 00. Слои с маленькими ядрами — "
                   "это и есть быстрая нейронная сеть (БНС).")
        st.narration(txt)

    def s_too_many(self, st, t):
        a = ease(seg(t, 0.0, 0.2))
        e2a = dot(PHI, HA["00"]) ** 2 + dot(PHI, HA["10"]) ** 2
        e2b = dot(PHI, HB["00"]) ** 2 + dot(PHI, HB["10"]) ** 2
        st.text(W / 2, 90, "Берём r = 2 строки: 00 и 10", 24, mix(BG, INK, a), bold=True)
        for i, (name, e, col) in enumerate((("A", e2a, BLUE), ("B", e2b, RED))):
            st.bar(470 + i * 220, 400, 90, 250 * e * a, col)
            st.text(515 + i * 220, 425, f"E_{name} = {f4(e)}", 17, INK, bold=True)
        b = ease(seg(t, 0.3, 0.55))
        st.text(W / 2, 480, "Энергии равны — помещения больше не различаются.", 21,
                mix(BG, RED, b), bold=True)
        c = ease(seg(t, 0.55, 0.8))
        st.text(W / 2, 530, "Строки 00 и 10 обоих помещений задают одно и то же: «внутри каждой "
                "пары числа равны».", 18, mix(BG, INK, c))
        d = ease(seg(t, 0.8, 0.95))
        st.text(W / 2, 580, f"При r = 4 энергия у всех = ‖φ‖² = {f4(dot(PHI, PHI))}.", 18,
                mix(BG, INK, d))
        st.narration("Лишние строки расширяют подпространства, и они начинают совпадать. "
                     "Поэтому r берут много меньше длины вектора.")

    def s_scale(self, st, t):
        a = ease(seg(t, 0.05, 0.25))
        st.text(W / 2, 100, "В UJIApp", 30, mix(BG, INK, a), bold=True)
        lines = [("4 числа, пары (2 · 2)", "256 точек доступа: 4 · 4 · 4 · 4"),
                 ("3 ядра 2 × 2", "85 ядер 4 × 4 на помещение (1360 чисел)"),
                 ("строки 00, 10, 01, 11", "строки по сумме цифр: r = 1, 5, 15, 35"),
                 ("2 замера в помещении", "около 20 замеров"),
                 ("6 умножений", "r = 5: 793 по слоям против 1285 напрямую")]
        for i, (l, r) in enumerate(lines):
            b = ease(seg(t, 0.2 + i * 0.13, 0.33 + i * 0.13))
            y = 190 + i * 70
            st.text(W / 2 - 30, y, l, 19, mix(BG, GREY, b), anchor="e")
            st.line(W / 2 - 15, y, W / 2 + 15, y, mix(BG, RED, b), 3, arrow=True)
            st.text(W / 2 + 30, y, r, 19, mix(BG, INK, b), anchor="w", bold=True)
        st.narration("В программе всё то же самое, только длиннее: вместо пар — четвёрки, "
                     "вместо трёх ядер — восемьдесят пять на каждое помещение.")

    def s_assumptions(self, st, t):
        a = ease(seg(t, 0.05, 0.25))
        st.text(W / 2, 110, "Что в методе предположено", 28, mix(BG, INK, a), bold=True)
        items = ["Ядра делятся на длину, а не на сумму (шаг «norm» из доклада Дорогова).",
                 "Хорошие строки — с наименьшей суммой цифр |k|.",
                 "Нули (точка доступа не детектируется) заменяются на 0.001.",
                 "Порядок точек доступа: соседние позиции попадают в одно ядро."]
        for i, s in enumerate(items):
            b = ease(seg(t, 0.2 + i * 0.15, 0.35 + i * 0.15))
            st.text(180, 210 + i * 70, f"{i + 1}. {s}", 19, mix(BG, INK, b), anchor="w")
        st.narration("Эти четыре пункта в разговоре не были определены однозначно. Их стоит "
                     "уточнить у А. Ю. Дорогова.")

    def s_end(self, st, t):
        a = ease(seg(t, 0, 0.3))
        st.text(W / 2, 170, "Коротко", 34, mix(BG, INK, a), bold=True)
        items = ["1. Каждый замер раскладываем на ядра — «формы» пар длины 1.",
                 "2. Одноимённые ядра всех замеров → SVD → главное направление и отклонения.",
                 "3. Из ортогональных ядер собираем матрицу H: её строки перпендикулярны.",
                 "4. Строки с малой суммой цифр — базис помещения.",
                 "5. Ответ — помещение с наибольшей энергией проекции.",
                 "6. Проекции можно считать слоями маленьких ядер — это БНС."]
        for i, s in enumerate(items):
            b = ease(seg(t, 0.15 + i * 0.12, 0.3 + i * 0.12))
            st.text(150, 250 + i * 52, s, 19, mix(BG, INK, b), anchor="w")
        st.narration("Конец. Кнопка «Сначала» или клавиша Home — посмотреть ещё раз.")


def main():
    """! @brief Точка входа. """
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    player = Player(Story())
    player.root.title("Помещение через ортогональные ядра")
    if "--frames" in sys.argv:
        player.save_frames(args[0] if args else "room_kernels_frames")
        return
    player.run()


if __name__ == "__main__":
    main()
