# -*- coding: utf-8 -*-
"""!
@file decomposition_story.py
@brief Анимированный рассказ «на палочках»: мультипликативное разложение
отпечатка RSSI и как из него получается быстрая нейронная сеть.

@details Запуск:
    python3 decomposition_story.py                 — данные из ./data/trainingData.csv
    python3 decomposition_story.py путь/к/trainingData.csv
    python3 decomposition_story.py --demo          — встроенный пример без файла
    python3 decomposition_story.py [файл] --frames папка — кадры всех сцен в PNG
Управление: пробел — пауза, → — следующая сцена, ← — предыдущая,
Home — сначала. Внизу окна те же кнопки и скорость.

Пример: 8 самых сильных точек доступа одного измерения, 8 = 2·2·2.
В UJIApp то же самое делается для 256 = 4·4·4·4 точек доступа этажа.
"""

import csv
import os
import sys
import tkinter as tk
from tkinter import ttk

W, H = 1280, 800
FPS = 30
## @brief Нижняя граница RSSI, дБм (как в UJIApp).
RSSI_FLOOR = -105.0

BG = "#ffffff"
INK = "#1f2a36"
GREY = "#9aa5b1"
LIGHT = "#e6ebf0"
BLUE = "#3b78c2"
ORANGE = "#e8892c"
GREEN = "#3a9a5b"
RED = "#c8453b"
PURPLE = "#7b5ea7"
LEVEL_COLORS = (BLUE, ORANGE, GREEN, PURPLE)
FONT = "Helvetica"
## @brief Левый край правой колонки пояснений, px.
PANEL_X = 820

# ------------------------------------------------------------------ данные


def to_unit(rssi):
    """!
    @brief RSSI, дБм, в [0, 1]: 100 (не слышно) -> 0, −105 -> 0, 0 дБм -> 1.
    @param rssi Значение RSSI.
    @return Число в [0, 1].
    """
    if rssi == 100:
        return 0.0
    return (max(min(rssi, 0.0), RSSI_FLOOR) - RSSI_FLOOR) / -RSSI_FLOOR


def load_example(path):
    """!
    @brief Измерение с 12 и более видимыми точками доступа и до 4 других
    измерений той же комнаты.
    @param path Путь к trainingData.csv или None.
    @return (rssi 520 измерения, список rssi 520 других измерений, подпись).
    """
    if path and os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.reader(f)
            head = next(rd)
            ib, ifl, isp = head.index("BUILDINGID"), head.index("FLOOR"), head.index("SPACEID")
            rows = [r for r in rd]
        for r in rows:
            v = [float(x) for x in r[:520]]
            if sum(1 for x in v if x != 100) >= 12:
                key = (r[ib], r[ifl], r[isp])
                others = []
                for r2 in rows:
                    if r2 is not r and (r2[ib], r2[ifl], r2[isp]) == key:
                        v2 = [float(x) for x in r2[:520]]
                        if sum(1 for x in v2 if x != 100) >= 8:
                            others.append(v2)
                    if len(others) == 4:
                        break
                if others:
                    return v, others, (f"здание {key[0]}, этаж {key[1]}, "
                                       f"комната {key[2]}")
    base = [100.0] * 520
    demo = {11: -62, 37: -75, 52: -48, 90: -91, 140: -70, 141: -55, 300: -83, 411: -66,
            15: -95, 200: -97}
    others = [[100.0] * 520 for _ in range(4)]
    for k, x in demo.items():
        base[k] = x
        for i, o in enumerate(others):
            o[k] = x + ((k * 7 + i * 5) % 9) - 4
    return base, others, "встроенный пример"


def decompose(f):
    """!
    @brief Разложение вектора длины 2^n по парам.
    @param f Список чисел длины 2^n.
    @return (levels, shares): levels[0] = f, levels[m+1] — суммы пар уровня m;
    shares[m][k] — доля элемента k уровня m в своей паре.
    """
    levels, shares = [list(f)], []
    while len(levels[-1]) > 1:
        cur = levels[-1]
        nxt, sh = [], []
        for i in range(0, len(cur), 2):
            s = cur[i] + cur[i + 1]
            nxt.append(s)
            if s == 0:
                sh += [1.0, 0.0]
            else:
                sh += [cur[i] / s, cur[i + 1] / s]
        levels.append(nxt)
        shares.append(sh)
    return levels, shares


# ------------------------------------------------------------------ рисование


def ease(t):
    """!
    @brief Плавное начало и конец движения.
    @param t Время 0..1.
    @return 0..1.
    """
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def seg(t, a, b):
    """!
    @brief Доля прохождения отрезка времени [a, b].
    @param t Текущее время сцены 0..1.
    @param a Начало.
    @param b Конец.
    @return 0..1.
    """
    if t <= a:
        return 0.0
    if t >= b:
        return 1.0
    return (t - a) / (b - a)


def lerp(a, b, t):
    """!
    @brief Линейная интерполяция.
    @param a Начало.
    @param b Конец.
    @param t Доля 0..1.
    @return Значение.
    """
    return a + (b - a) * t


def mix(c1, c2, t):
    """!
    @brief Смешение цветов «#rrggbb».
    @param c1 Первый цвет.
    @param c2 Второй цвет.
    @param t Доля второго.
    @return Цвет.
    """
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{int(round(lerp(x, y, t))):02x}" for x, y in zip(a, b))


class Stage:
    """!
    @brief Полотно и мелкие функции рисования.
    """

    def __init__(self, canvas):
        """!
        @brief Создаёт сцену.
        @param canvas Холст Tk.
        """
        self.c = canvas

    def text(self, x, y, s, size=16, color=INK, anchor="center", bold=False, width=0):
        """!
        @brief Надпись.
        """
        self.c.create_text(x, y, text=s, fill=color, anchor=anchor, width=width or None,
                           font=(FONT, size, "bold" if bold else "normal"))

    def bar(self, x, base, w, h, color, outline=None):
        """!
        @brief Палочка: прямоугольник от base вверх на h.
        """
        if h <= 0.5:
            self.c.create_line(x, base, x + w, base, fill=outline or color, width=2)
            return
        self.c.create_rectangle(x, base - h, x + w, base, fill=color,
                                outline=outline or color, width=1)

    def box(self, x, y, w, h, color, fill=BG, width=2):
        """!
        @brief Квадратик с рамкой.
        """
        self.c.create_rectangle(x, y, x + w, y + h, outline=color, fill=fill, width=width)

    def line(self, x1, y1, x2, y2, color=GREY, width=2, arrow=False, dash=None):
        """!
        @brief Линия или стрелка.
        """
        self.c.create_line(x1, y1, x2, y2, fill=color, width=width,
                           arrow=tk.LAST if arrow else None, dash=dash)

    def narration(self, s, alpha=1.0):
        """!
        @brief Текст рассказчика внизу экрана.
        """
        self.c.create_rectangle(0, H - 120, W, H, fill="#f4f6f8", outline="")
        self.text(W / 2, H - 60, s, size=19, color=mix(BG, INK, alpha), width=W - 120)


# ------------------------------------------------------------------ рассказ


class Story:
    """!
    @brief Сцены рассказа и их рисование по времени.
    """

    ## @brief Число палочек в примере.
    N = 8
    ## @brief Нижняя линия каждого уровня (y) в сценах разложения.
    ROW_BASE = (185, 345, 495, 640)
    ## @brief Наибольшая высота палочки на уровне, px.
    ROW_H = 95

    def __init__(self, raw, others, label):
        """!
        @brief Готовит числа рассказа.
        @param raw RSSI 520 первого измерения.
        @param others RSSI 520 других измерений той же комнаты.
        @param label Подпись источника.
        """
        self.raw = raw
        self.label = label
        self.unit = [to_unit(x) for x in raw]
        vis = sorted(range(520), key=lambda k: -self.unit[k])[:self.N]
        ## @brief Номера выбранных точек доступа (по возрастанию номера).
        self.waps = sorted(vis)
        self.rssi = [raw[k] for k in self.waps]
        self.f = [self.unit[k] for k in self.waps]
        self.levels, self.shares = decompose(self.f)
        self.total = self.levels[-1][0]
        ## @brief Второе измерение (вход сети).
        self.x = [to_unit(others[0][k]) for k in self.waps]
        ## @brief Доли θ0 измерений комнаты (нули заменены на 0,001).
        room = [self.f] + [[to_unit(o[k]) for k in self.waps] for o in others]
        self.room_shares = [decompose([max(v, 0.001) for v in m])[1][0] for m in room]
        self.scenes = [
            ("Начало", 6, self.s_title),
            ("Отпечаток", 12, self.s_fingerprint),
            ("Берём 8 палочек", 9, self.s_pick),
            ("Числа", 12, self.s_numbers),
            ("Номер из трёх разрядов", 14, self.s_digits),
        ]
        for m in range(3):
            self.scenes.append((f"Шаг {m + 1}: пары уровня {m}", 16,
                                (lambda mm: (lambda st, t: self.s_step(st, t, mm)))(m)))
        self.scenes += [
            ("Дерево долей", 10, self.s_tree),
            ("Собираем обратно", 22, self.s_rebuild),
            ("Пустые пары", 13, self.s_zero),
            ("Много измерений комнаты", 14, self.s_median),
            ("Доли = слои сети", 26, self.s_network),
            ("В программе", 14, self.s_program),
            ("Итог", 10, self.s_end),
        ]

    # ------------------------------------------------ геометрия
    def bar_x(self, k, n=None):
        """!
        @brief Левый край палочки k на уровне из n палочек.
        @param k Номер палочки.
        @param n Число палочек уровня (8, 4, 2, 1).
        @return x, px.
        """
        n = n or self.N
        group = self.N // n
        bw = self.bar_w()
        # центр палочки уровня — центр её группы на нижнем уровне
        centres = [110 + bw / 2 + i * 68 + (i // 2) * 26 + (i // 4) * 46
                   for i in range(self.N)]
        c = sum(centres[k * group:(k + 1) * group]) / group
        return c - bw / 2

    @staticmethod
    def bar_w():
        """!
        @brief Ширина палочки.
        @return px.
        """
        return 40

    def h(self, value, level):
        """!
        @brief Высота палочки: на каждом уровне свой масштаб.
        @param value Значение.
        @param level Уровень 0..3.
        @return px.
        """
        top = max(self.levels[level]) or 1.0
        return self.ROW_H * value / top

    def draw_level(self, st, level, upto=None, alpha=1.0, labels=True, color=None):
        """!
        @brief Палочки одного уровня с числами над ними.
        """
        vals = self.levels[level]
        n = len(vals)
        base = self.ROW_BASE[level]
        col = mix(BG, color or LEVEL_COLORS[level], alpha)
        for k in range(n if upto is None else upto):
            x = self.bar_x(k, n)
            hh = self.h(vals[k], level)
            st.bar(x, base, self.bar_w(), hh, col)
            if labels:
                st.text(x + self.bar_w() / 2, base - hh - 12, f"{vals[k]:.2f}", 12,
                        mix(BG, INK, alpha))
        st.text(12, base - 40, ["8 палочек", "4 суммы", "2 суммы", "1 сумма"][level],
                13, mix(BG, GREY, alpha), anchor="w")

    def draw_shares(self, st, level, alpha=1.0, highlight=None):
        """!
        @brief Доли элементов уровня в своей паре: квадратики под палочками.
        """
        n = len(self.levels[level])
        base = self.ROW_BASE[level]
        for k in range(n):
            x = self.bar_x(k, n)
            hl = highlight is not None and k in highlight
            colr = RED if hl else LEVEL_COLORS[level]
            st.box(x - 4, base + 8, self.bar_w() + 8, 26, mix(BG, colr, alpha),
                   fill=BG, width=3 if hl else 2)
            st.text(x + self.bar_w() / 2, base + 21, f"{self.shares[level][k]:.2f}", 12,
                    mix(BG, INK, alpha))

    # ------------------------------------------------ сцены
    def s_title(self, st, t):
        a = ease(seg(t, 0, 0.3))
        st.text(W / 2, 250, "Мультипликативное разложение", 40, mix(BG, INK, a), bold=True)
        st.text(W / 2, 310, "отпечатка Wi-Fi на палочках и квадратиках", 26, mix(BG, INK, a))
        st.text(W / 2, 380, f"Данные: {self.label}", 16, mix(BG, GREY, a))
        st.narration("Сейчас мы разберём один отпечаток сигнала Wi-Fi на части, "
                     "а потом соберём его обратно. Из этих частей и получается быстрая "
                     "нейронная сеть.", a)

    def s_fingerprint(self, st, t):
        shown = int(520 * ease(seg(t, 0.05, 0.55)))
        x0, base, top = 70, 450, 330
        st.line(x0, base, x0 + 520 * 2.2, base, GREY, 1)
        for k in range(shown):
            v = self.unit[k]
            if v > 0:
                st.bar(x0 + k * 2.2, base, 2, top * v, BLUE)
        st.text(x0, base + 20, "точка доступа №1", 12, GREY, anchor="w")
        st.text(x0 + 520 * 2.2, base + 20, "№520", 12, GREY, anchor="e")
        if t > 0.6:
            vis = sum(1 for v in self.unit if v > 0)
            st.text(W / 2, 80, f"Слышно {vis} точек доступа из 520", 22,
                    mix(BG, INK, ease(seg(t, 0.6, 0.75))), bold=True)
        st.narration("Телефон в комнате слышит точки доступа Wi-Fi. Каждая точка — "
                     "палочка. Чем сильнее сигнал, тем выше палочка. Почти все 520 точек "
                     "не слышны — у них палочки нет совсем.")

    def s_pick(self, st, t):
        a = ease(seg(t, 0.1, 0.8))
        x0, base, top = 70, 450, 330
        for k in range(520):
            v = self.unit[k]
            if v <= 0:
                continue
            if k in self.waps:
                i = self.waps.index(k)
                tx = self.bar_x(i)
                x = lerp(x0 + k * 2.2, tx, a)
                w = lerp(2, self.bar_w(), a)
                b = lerp(base, self.ROW_BASE[0], a)
                hh = lerp(top * v, self.h(v, 0), a)
                st.bar(x, b, w, hh, BLUE)
            else:
                st.bar(x0 + k * 2.2, base, 2, top * v, mix(BLUE, BG, a))
        st.narration("Чтобы было видно глазами, возьмём 8 самых сильных точек доступа. "
                     "Все остальные шаги для 520 точек точно такие же, только палочек "
                     "больше.")

    def s_numbers(self, st, t):
        self.draw_level(st, 0, labels=t > 0.55)
        a = ease(seg(t, 0.05, 0.3))
        for k in range(self.N):
            x = self.bar_x(k) + self.bar_w() / 2
            st.text(x, self.ROW_BASE[0] + 18, f"WAP {self.waps[k] + 1}", 11, mix(BG, GREY, a))
            st.text(x, self.ROW_BASE[0] + 38, f"{self.rssi[k]:.0f} дБм", 12, mix(BG, INK, a))
        b = ease(seg(t, 0.35, 0.55))
        st.text(W / 2, 290, "высота = (RSSI + 105) / 105", 22, mix(BG, RED, b), bold=True)
        st.text(W / 2, 330, "−105 дБм → 0 (не слышно),   0 дБм → 1 (очень громко)", 16,
                mix(BG, INK, b))
        st.narration("Под палочкой — номер точки доступа и сила сигнала в дБм. "
                     "Переводим силу в число от 0 до 1: это высота палочки. "
                     "Числа над палочками — наш вектор f.")

    def s_digits(self, st, t):
        self.draw_level(st, 0)
        a = ease(seg(t, 0.05, 0.25))
        for k in range(self.N):
            x = self.bar_x(k) + self.bar_w() / 2
            st.text(x, self.ROW_BASE[0] + 18, f"№{k}", 13, mix(BG, INK, a))
            u = (k % 2, (k // 2) % 2, k // 4)
            for j, d in enumerate(reversed(u)):
                st.box(x - 33 + j * 22, self.ROW_BASE[0] + 32, 22, 22,
                       mix(BG, LEVEL_COLORS[2 - j], a))
                st.text(x - 22 + j * 22, self.ROW_BASE[0] + 43, str(d), 12, mix(BG, INK, a))
        st.text(self.bar_x(0) - 40, self.ROW_BASE[0] + 43, "u2 u1 u0", 12, mix(BG, GREY, a),
                anchor="e")
        b = ease(seg(t, 0.3, 0.5))
        y = self.ROW_BASE[0] + 75
        for p in range(4):
            x1, x2 = self.bar_x(2 * p), self.bar_x(2 * p + 1) + self.bar_w()
            st.line(x1, y, x2, y, mix(BG, BLUE, b), 4)
        c = ease(seg(t, 0.5, 0.7))
        for q in range(2):
            x1, x2 = self.bar_x(4 * q), self.bar_x(4 * q + 3) + self.bar_w()
            st.line(x1, y + 14, x2, y + 14, mix(BG, ORANGE, c), 4)
        d = ease(seg(t, 0.7, 0.85))
        st.line(self.bar_x(0), y + 28, self.bar_x(7) + self.bar_w(), y + 28, mix(BG, GREEN, d), 4)
        st.text(W / 2, y + 70, "8 = 2 · 2 · 2", 30, mix(BG, INK, d), bold=True)
        st.narration("Номер палочки запишем тремя цифрами-разрядами: u0 — левая или правая в "
                     "паре (синие скобки), u1 — какая пара в четвёрке (оранжевые), u2 — какая "
                     "четвёрка (зелёная). Поэтому 8 = 2 · 2 · 2.")

    def s_step(self, st, t, m):
        for lv in range(m + 1):
            self.draw_level(st, lv)
        for lv in range(m):
            self.draw_shares(st, lv)
        n = len(self.levels[m])
        a = ease(seg(t, 0.05, 0.45))
        base_from, base_to = self.ROW_BASE[m], self.ROW_BASE[m + 1]
        col = LEVEL_COLORS[m]
        for p in range(n // 2):
            ka, kb = 2 * p, 2 * p + 1
            va, vb = self.levels[m][ka], self.levels[m][kb]
            s = va + vb
            ha, hb = self.h(va, m + 1), self.h(vb, m + 1)
            hs = self.h(s, m + 1)
            tx = self.bar_x(p, n // 2)
            xa = lerp(self.bar_x(ka, n), tx, a)
            xb = lerp(self.bar_x(kb, n), tx, a)
            ba = lerp(base_from, base_to, a)
            hfa = lerp(self.h(va, m), ha, a)
            hfb = lerp(self.h(vb, m), hb, a)
            if a < 1:
                st.bar(xa, ba, self.bar_w(), hfa, mix(col, BG, 0.3))
                st.bar(xb, lerp(base_from, base_to - ha, a), self.bar_w(), hfb,
                       mix(col, BG, 0.55))
            else:
                st.bar(tx, base_to, self.bar_w(), ha, mix(col, BG, 0.3))
                st.bar(tx, base_to - ha, self.bar_w(), hb, mix(col, BG, 0.55))
                b = ease(seg(t, 0.45, 0.6))
                st.bar(tx, base_to, self.bar_w(), hs, mix(BG, LEVEL_COLORS[m + 1], b * 0.9),
                       outline=mix(BG, LEVEL_COLORS[m + 1], b))
                st.text(tx + self.bar_w() / 2, base_to - hs - 12, f"{s:.2f}", 12,
                        mix(BG, INK, b))
        c = ease(seg(t, 0.62, 0.8))
        if c > 0:
            self.draw_shares(st, m, alpha=c, highlight={0, 1})
            ka = 0
            x = self.bar_x(ka, n) + self.bar_w() / 2
            va, vb = self.levels[m][0], self.levels[m][1]
            st.text(PANEL_X, self.ROW_BASE[m] - 60,
                    f"доля = палочка / сумма пары\n{va:.2f} / {va + vb:.2f} = "
                    f"{self.shares[m][0]:.2f}\n{vb:.2f} / {va + vb:.2f} = "
                    f"{self.shares[m][1]:.2f}\nв паре доли дают 1",
                    16, mix(BG, RED, c), anchor="w")
            st.line(x, self.ROW_BASE[m] + 36, x, self.ROW_BASE[m] + 50, mix(BG, RED, c), 2)
        if m == 0:
            txt = ("Шаг 1. В каждой паре ставим палочки одну на другую — получаем сумму пары "
                   "(ниже). Потом каждая палочка говорит, какую долю суммы она составляет. "
                   "Доли — в квадратиках. Это сомножитель θ0.")
        elif m == 1:
            txt = ("Шаг 2. С суммами делаем то же самое: пары сумм ставим друг на друга, "
                   "получаем 2 новые суммы, а в квадратиках — доли θ1.")
        else:
            txt = ("Шаг 3. Последняя пара: две суммы дают одну общую сумму всех палочек. "
                   "Их доли — θ2. Разложение закончено.")
        st.narration(txt)

    def s_tree(self, st, t):
        a = ease(seg(t, 0, 0.3))
        for lv in range(4):
            self.draw_level(st, lv, alpha=lerp(1, 0.25, a) if lv < 3 else 1)
        for lv in range(3):
            self.draw_shares(st, lv)
        b = ease(seg(t, 0.3, 0.6))
        st.text(PANEL_X, 600, f"общая сумма S = {self.total:.2f}", 20, mix(BG, PURPLE, b),
                anchor="w", bold=True)
        st.narration("Теперь сами палочки нам не нужны. Отпечаток записан так: одна общая "
                     "сумма внизу и квадратики-доли на каждом уровне. Это и есть "
                     "мультипликативное разложение.")

    def s_rebuild(self, st, t):
        for lv in range(4):
            self.draw_level(st, lv, alpha=0.2 if lv < 3 else 1, labels=lv == 3)
        k = min(self.N - 1, int(t * self.N))
        local = (t * self.N) - k
        path = [k, k // 2, k // 4]
        for lv in range(3):
            self.draw_shares(st, lv, highlight={path[lv]})
        # путь вверх
        pts = [(self.bar_x(0, 1) + self.bar_w() / 2, self.ROW_BASE[3])]
        for lv in (2, 1, 0):
            pts.append((self.bar_x(path[lv], len(self.levels[lv])) + self.bar_w() / 2,
                        self.ROW_BASE[lv] + 21))
        a = ease(seg(local, 0.0, 0.5))
        nseg = len(pts) - 1
        done = a * nseg
        for i in range(nseg):
            if done <= i:
                break
            f = min(1.0, done - i)
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            st.line(x1, y1, lerp(x1, x2, f), lerp(y1, y2, f), RED, 3)
        val = self.total * self.shares[2][path[2]] * self.shares[1][path[1]] * \
            self.shares[0][path[0]]
        b = ease(seg(local, 0.45, 0.7))
        eq = (f"f{k} = S · θ2 · θ1 · θ0 = {self.total:.2f} · {self.shares[2][path[2]]:.2f} · "
              f"{self.shares[1][path[1]]:.2f} · {self.shares[0][path[0]]:.2f} = {val:.3f}")
        st.text(W / 2, 60, eq, 18, mix(BG, RED, b), bold=True)
        for j in range(k + (1 if b > 0.9 else 0)):
            x = self.bar_x(j)
            st.bar(x, self.ROW_BASE[0], self.bar_w(), self.h(self.f[j], 0), BLUE)
            st.text(x + self.bar_w() / 2, self.ROW_BASE[0] - self.h(self.f[j], 0) - 12,
                    f"{self.f[j]:.2f}", 12, INK)
        st.narration("Собираем обратно: идём от общей суммы вверх по своему пути и "
                     "перемножаем доли в квадратиках. Получается ровно та палочка, что была. "
                     "Отпечаток = произведение долей — поэтому разложение «мультипликативное».")

    def s_zero(self, st, t):
        st.text(W / 2, 70, "А если точка доступа не слышна?", 26, INK, bold=True)
        xs = (420, 520)
        base = 330
        a = ease(seg(t, 0.1, 0.3))
        for x in xs:
            st.bar(x, base, 60, 0, BLUE)
            st.text(x + 30, base + 22, "0", 18, INK)
        st.text(470, base - 60, "пара из двух нулей", 16, mix(BG, GREY, a))
        b = ease(seg(t, 0.3, 0.5))
        st.text(470, base + 80, "сумма = 0,  доля = 0 / 0 = ?", 20, mix(BG, RED, b), bold=True)
        c = ease(seg(t, 0.5, 0.7))
        st.text(860, 250, "Правило 1 (одно измерение):", 18, mix(BG, INK, c), anchor="w",
                bold=True)
        st.text(860, 285, "доли пары = 1 и 0, сумма = 0", 18, mix(BG, INK, c), anchor="w")
        st.text(860, 315, "при сборке всё равно выйдет 0", 16, mix(BG, GREY, c), anchor="w")
        d = ease(seg(t, 0.72, 0.9))
        st.text(860, 380, "Правило 2 (много измерений):", 18, mix(BG, INK, d), anchor="w",
                bold=True)
        st.text(860, 415, "ноль заменяем на 0,001", 18, mix(BG, INK, d), anchor="w")
        st.text(860, 445, "тогда доли всегда есть", 16, mix(BG, GREY, d), anchor="w")
        st.narration("Делить на ноль нельзя. Если в паре обе палочки нулевые, договариваемся: "
                     "доли 1 и 0, сумма 0. А когда складываем доли многих измерений, "
                     "нули заменяем очень маленьким числом.")

    def s_median(self, st, t):
        st.text(W / 2, 60, "В комнате не одно измерение, а 15–20", 26, INK, bold=True)
        st.text(W / 2, 95, "доли θ0 первых двух пар у нескольких измерений этой комнаты",
                15, GREY)
        rs = self.room_shares
        cols = len(rs)
        a = ease(seg(t, 0.05, 0.4))
        x_first = W / 2 - (cols * 220 - 70) / 2
        for i in range(cols):
            x0 = x_first + i * 220
            st.text(x0 + 70, 130, f"измерение {i + 1}", 13, mix(BG, GREY, a))
            for k in range(4):
                st.box(x0 + k * 36, 150, 30, 30, mix(BG, BLUE, a))
                st.text(x0 + k * 36 + 15, 165, f"{rs[i][k]:.2f}", 10, mix(BG, INK, a))
        b = ease(seg(t, 0.45, 0.7))
        st.line(W / 2, 210, W / 2, 290, mix(BG, RED, b), 3, arrow=True)
        st.text(W / 2 + 20, 250, "у каждого квадратика берём медиану", 16, mix(BG, RED, b),
                anchor="w")
        c = ease(seg(t, 0.7, 0.9))
        for k in range(4):
            st.box(W / 2 - 72 + k * 36, 310, 30, 30, mix(BG, RED, c), width=3)
            med = sorted(r[k] for r in rs)
            mid = len(med) // 2
            mv = med[mid] if len(med) % 2 else (med[mid - 1] + med[mid]) / 2
            st.text(W / 2 - 57 + k * 36, 325, f"{mv:.2f}", 10, mix(BG, INK, c))
        st.text(W / 2, 380, "доли «типичного» измерения комнаты = её эталон", 18,
                mix(BG, INK, c), bold=True)
        st.narration("Каждое измерение комнаты раскладываем отдельно. Потом у каждого "
                     "квадратика-доли берём медиану по всем измерениям. Из медианных долей "
                     "собирается эталон комнаты или зоны. Другой вариант — сначала усреднить "
                     "измерения, а потом разложить.")

    def s_network(self, st, t):
        """Новый отпечаток x проходит через слои: умножаем на доли и складываем пары."""
        x = self.x
        lv_vals = [list(x)]
        cur = list(x)
        for m in range(3):
            prod = [cur[i] * self.shares[m][i] for i in range(len(cur))]
            cur = [prod[i] + prod[i + 1] for i in range(0, len(prod), 2)]
            lv_vals.append(cur)
        out = cur[0] * self.total
        direct = sum(a * b for a, b in zip(x, self.f))
        top = max(x) or 1
        phase = t * 4
        st.text(W / 2, 40, "Быстрая нейронная сеть: новое измерение x той же комнаты",
                20, INK, bold=True)
        for m in range(4):
            vals = lv_vals[m]
            n = len(vals)
            base = self.ROW_BASE[m]
            a = ease(seg(phase, m - 0.6, m)) if m > 0 else 1.0
            if a <= 0:
                continue
            vmax = max(vals) or 1
            for k in range(n):
                xx = self.bar_x(k, n)
                hh = self.ROW_H * vals[k] / (top if m == 0 else vmax)
                st.bar(xx, base, self.bar_w(), hh, mix(BG, LEVEL_COLORS[m], a))
                st.text(xx + self.bar_w() / 2, base - hh - 12, f"{vals[k]:.2f}", 12,
                        mix(BG, INK, a))
            if m < 3:
                b = ease(seg(phase, m + 0.1, m + 0.4))
                if b > 0:
                    self.draw_shares(st, m, alpha=b)
                    st.text(12, base + 21, f"× θ{m}", 15, mix(BG, RED, b), anchor="w",
                            bold=True)
        st.text(12, self.ROW_BASE[0] - 40, "вход x", 13, GREY, anchor="w")
        c = ease(seg(phase, 3.2, 3.6))
        st.text(PANEL_X, 560, f"выход = {cur[0]:.3f} · S = {out:.3f}", 20, mix(BG, PURPLE, c),
                anchor="w", bold=True)
        st.text(PANEL_X, 595, f"проверка: x · f = {direct:.3f}", 18, mix(BG, PURPLE, c),
                anchor="w")
        if phase < 1:
            txt = ("Слой 1: каждую палочку нового измерения умножаем на её долю θ0 и "
                   "складываем пары. Восемь чисел превращаются в четыре.")
        elif phase < 2:
            txt = "Слой 2: четыре числа умножаем на доли θ1 и складываем пары — остаётся два."
        elif phase < 3:
            txt = "Слой 3: два числа умножаем на доли θ2 и складываем — остаётся одно число."
        else:
            txt = ("Это одно число, умноженное на общую сумму S, равно «похожести» нового "
                   "измерения на эталон (скалярному произведению). Доли — это веса слоёв "
                   "сети, а слои — наши уровни пар.")
        st.narration(txt)

    def s_program(self, st, t):
        a = ease(seg(t, 0.05, 0.3))
        st.text(W / 2, 110, "В UJIApp (окно «БНС»)", 28, mix(BG, INK, a), bold=True)
        lines = [
            ("вместо 8 палочек", "256 точек доступа этажа"),
            ("вместо пар (2 · 2 · 2)", "четвёрки: 256 = 4 · 4 · 4 · 4"),
            ("один эталон", "по эталону на каждую зону — по выходу сети на зону"),
            ("ответ", "зона, у которой выход сети больше всех"),
        ]
        for i, (l, r) in enumerate(lines):
            b = ease(seg(t, 0.25 + i * 0.15, 0.4 + i * 0.15))
            y = 200 + i * 70
            st.text(W / 2 - 30, y, l, 20, mix(BG, GREY, b), anchor="e")
            st.line(W / 2 - 15, y, W / 2 + 15, y, mix(BG, RED, b), 3, arrow=True)
            st.text(W / 2 + 30, y, r, 20, mix(BG, INK, b), anchor="w", bold=True)
        st.narration("В программе всё то же самое, только палочек 256, а складываем не пары, "
                     "а четвёрки. Для каждой зоны есть свои доли, и сеть сразу считает "
                     "похожесть на все зоны этажа.")

    def s_end(self, st, t):
        a = ease(seg(t, 0, 0.3))
        st.text(W / 2, 200, "Коротко", 34, mix(BG, INK, a), bold=True)
        items = ["1. Палочки складываем парами снизу вверх — получаем суммы.",
                 "2. Каждая палочка запоминает свою долю в паре — квадратики θ.",
                 "3. Отпечаток = общая сумма × доли по пути. Это разложение.",
                 "4. Доли комнаты — веса слоёв быстрой нейронной сети."]
        for i, s in enumerate(items):
            b = ease(seg(t, 0.15 + i * 0.12, 0.3 + i * 0.12))
            st.text(250, 290 + i * 55, s, 20, mix(BG, INK, b), anchor="w")
        st.narration("Конец. Кнопка «Сначала» или клавиша Home — посмотреть ещё раз.")


# ------------------------------------------------------------------ плеер


class Player:
    """!
    @brief Окно с холстом и кнопками; рисует текущую сцену 30 раз в секунду.
    """

    def __init__(self, story):
        """!
        @brief Создаёт окно.
        @param story Рассказ.
        """
        self.story = story
        self.root = tk.Tk()
        self.root.title("Мультипликативное разложение отпечатка RSSI")
        self.canvas = tk.Canvas(self.root, width=W, height=H, bg=BG, highlightthickness=0)
        self.canvas.pack(side=tk.TOP)
        bar = ttk.Frame(self.root, padding=6)
        bar.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Button(bar, text="⏮ Сначала", command=self.restart).pack(side=tk.LEFT, padx=3)
        ttk.Button(bar, text="◀ Назад", command=self.prev).pack(side=tk.LEFT, padx=3)
        self.btn_play = ttk.Button(bar, text="⏸ Пауза", command=self.toggle)
        self.btn_play.pack(side=tk.LEFT, padx=3)
        ttk.Button(bar, text="Далее ▶", command=self.next).pack(side=tk.LEFT, padx=3)
        ttk.Label(bar, text="Скорость:").pack(side=tk.LEFT, padx=(16, 2))
        self.speed = tk.DoubleVar(value=1.0)
        ttk.Combobox(bar, textvariable=self.speed, values=[0.5, 0.75, 1.0, 1.5, 2.0],
                     width=5, state="readonly").pack(side=tk.LEFT)
        self.info = tk.StringVar()
        ttk.Label(bar, textvariable=self.info).pack(side=tk.RIGHT, padx=6)
        self.root.bind("<space>", lambda e: self.toggle())
        self.root.bind("<Right>", lambda e: self.next())
        self.root.bind("<Left>", lambda e: self.prev())
        self.root.bind("<Home>", lambda e: self.restart())
        self.stage = Stage(self.canvas)
        self.i = 0
        self.t = 0.0
        self.playing = True

    def toggle(self):
        """! @brief Пауза / пуск. """
        self.playing = not self.playing
        self.btn_play.configure(text="⏸ Пауза" if self.playing else "▶ Пуск")

    def next(self):
        """! @brief Следующая сцена. """
        self.i = min(self.i + 1, len(self.story.scenes) - 1)
        self.t = 0.0

    def prev(self):
        """! @brief Предыдущая сцена. """
        self.i = max(self.i - 1, 0)
        self.t = 0.0

    def restart(self):
        """! @brief С начала. """
        self.i, self.t = 0, 0.0
        if not self.playing:
            self.toggle()

    def draw(self, i, t):
        """!
        @brief Нарисовать сцену i в момент t (0..1).
        """
        title, _, fn = self.story.scenes[i]
        self.canvas.delete("all")
        fn(self.stage, t)
        self.info.set(f"Сцена {i + 1}/{len(self.story.scenes)}: {title}")

    def tick(self):
        """! @brief Один кадр. """
        title, dur, _ = self.story.scenes[self.i]
        if self.playing:
            self.t += float(self.speed.get()) / (FPS * dur)
            if self.t >= 1.0:
                if self.i < len(self.story.scenes) - 1:
                    self.i += 1
                    self.t = 0.0
                else:
                    self.t = 1.0
                    self.toggle()
        self.draw(self.i, min(self.t, 1.0))
        self.root.after(int(1000 / FPS), self.tick)

    def run(self):
        """! @brief Запуск. """
        self.tick()
        self.root.mainloop()

    def save_frames(self, out_dir, moments=(0.5, 0.97)):
        """!
        @brief Сохранить кадры всех сцен в PNG (нужна утилита import из ImageMagick).
        @param out_dir Папка.
        @param moments Моменты сцены.
        """
        import subprocess
        os.makedirs(out_dir, exist_ok=True)
        for i in range(len(self.story.scenes)):
            for t in moments:
                self.draw(i, t)
                self.root.update()
                subprocess.run(["import", "-window", str(self.canvas.winfo_id()),
                                os.path.join(out_dir, f"scene_{i + 1:02d}_{int(t * 100):02d}.png")])
        self.root.destroy()


def main():
    """! @brief Точка входа. """
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    demo = "--demo" in sys.argv
    if not demo and args:
        path = args.pop(0)
    else:
        path = None if demo else os.path.join("data", "trainingData.csv")
    raw, others, label = load_example(path)
    player = Player(Story(raw, others, label))
    if "--frames" in sys.argv:
        player.save_frames(args[0] if args else "story_frames")
        return
    player.run()


if __name__ == "__main__":
    main()
