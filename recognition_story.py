# -*- coding: utf-8 -*-
"""!
@file recognition_story.py
@brief Анимированный рассказ «на палочках»: как быстрая нейронная сеть
узнаёт комнату по новому отпечатку RSSI.

@details Запуск:
    python3 recognition_story.py                  — данные из ./data/trainingData.csv
    python3 recognition_story.py путь/к/trainingData.csv
    python3 recognition_story.py --demo           — встроенный пример без файла
    python3 recognition_story.py [файл] --frames папка — кадры всех сцен в PNG
Управление то же, что в decomposition_story.py: пробел, ← →, Home.

Пример: три комнаты одного этажа, 8 точек доступа, 8 = 2·2·2. Эталон
комнаты — среднее её измерений (без измерений человека, чей отпечаток
распознаётся), длина 1. Каждый эталон раскладывается на доли; доли —
веса своего канала сети. Новый отпечаток проходит через три канала сразу,
ответ — канал с наибольшим выходом.
"""

import csv
import math
import os
import sys

from decomposition_story import (BG, BLUE, GREEN, GREY, INK, ORANGE, PURPLE, RED, W,
                                 Player, decompose, ease, lerp, mix, seg, to_unit)

## @brief Цвета каналов (комнат).
LANE_COLORS = (BLUE, GREEN, ORANGE)
## @brief Буквы комнат.
LETTERS = ("А", "Б", "В")
## @brief Число палочек.
N = 8


def unit_len(v):
    """!
    @brief Вектор единичной длины.
    @param v Список чисел.
    @return Новый список.
    """
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def dot(a, b):
    """!
    @brief Скалярное произведение.
    """
    return sum(x * y for x, y in zip(a, b))


def load_rooms(path):
    """!
    @brief Три соседние по номеру комнаты этажа, 8 точек доступа, эталоны и
    распознаваемое измерение.
    @details Для каждой тройки комнат, где мерили не меньше двух человек:
    эталон комнаты — среднее её измерений в [0, 1] без измерений одного
    человека; точки доступа — по 2–3 на комнату, где эта комната слышна
    сильнее остальных двух; одно измерение этого человека распознаётся.
    Из всех верно распознанных берётся пример с самым заметным отрывом
    победителя: так разницу видно глазами. Сеть ошибается тоже, об этом
    говорится в рассказе.
    @param path Путь к trainingData.csv или None.
    @return Словарь с полями rooms, waps, templates, x, rssi_x, truth, label.
    """
    if not (path and os.path.exists(path)):
        return demo_rooms()
    import numpy as np
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        head = next(rd)
        ib, ifl, isp, iu = (head.index(c) for c in ("BUILDINGID", "FLOOR", "SPACEID", "USERID"))
        rows = [r for r in rd]
    raw = np.array([[float(v) for v in r[:520]] for r in rows])
    unit = np.where(raw == 100, 0.0, (np.clip(raw, -105, 0) + 105) / 105)
    key = [(int(r[ib]), int(r[ifl]), int(r[isp])) for r in rows]
    user = np.array([int(r[iu]) for r in rows])
    groups = {}
    for i, k in enumerate(key):
        groups.setdefault(k, []).append(i)
    keys = sorted(groups)
    best = None
    for i in range(len(keys) - 2):
        trio = keys[i:i + 3]
        if len({k[:2] for k in trio}) != 1:
            continue
        idx = [np.array(groups[k]) for k in trio]
        if any(len(set(user[ix])) < 2 for ix in idx):
            continue
        for t in range(3):
            for u in sorted(set(user[idx[t]])):
                means = [unit[ix[(user[ix] != u) if q == t else slice(None)]].mean(0)
                         for q, ix in enumerate(idx)]
                means = np.array(means)
                chosen = []
                for q in range(3):
                    gain = means[q] - np.delete(means, q, 0).max(0)
                    for j in np.argsort(-gain):
                        if j not in chosen and means[q, j] > 0:
                            chosen.append(int(j))
                            if len([c for c in chosen if means[:, c].argmax() == q]) >= 3:
                                break
                waps = sorted(chosen[:N]) if len(chosen) >= N else None
                if waps is None:
                    continue
                tm = means[:, waps]
                norms = np.linalg.norm(tm, axis=1, keepdims=True)
                if (norms == 0).any():
                    continue
                tm = tm / norms
                for r in idx[t][user[idx[t]] == u]:
                    x = unit[r, waps]
                    if (x > 0).sum() < 5:
                        continue
                    x = x / np.linalg.norm(x)
                    sc = tm @ x
                    order = np.argsort(-sc)
                    if order[0] != t:
                        continue
                    margin = (sc[order[0]] - sc[order[1]]) / sc[order[0]]
                    if best is None or margin > best[0]:
                        best = (margin, trio, waps, tm, x, raw[r, waps], t)
    if best is None:
        return demo_rooms()
    _, trio, waps, tm, x, rx, t = best
    return {"rooms": [str(k[2]) for k in trio], "waps": waps,
            "templates": [list(map(float, v)) for v in tm], "x": list(map(float, x)),
            "rssi_x": list(map(float, rx)), "truth": t,
            "label": f"здание {trio[0][0]}, этаж {trio[0][1]}"}


def demo_rooms():
    """!
    @brief Встроенный пример из трёх комнат.
    @return Словарь как у load_rooms().
    """
    base = [[-60, -65, -80, -85, -90, -95, -70, -75],
            [-85, -80, -62, -60, -75, -90, -88, -70],
            [-95, -92, -85, -78, -58, -61, -66, -90]]
    templates = [unit_len([to_unit(v) for v in b]) for b in base]
    rx = [-88, -83, -65, -63, -72, -93, -85, -74]
    return {"rooms": ["101", "102", "103"], "waps": list(range(10, 18)),
            "templates": templates, "x": unit_len([to_unit(v) for v in rx]),
            "rssi_x": rx, "truth": 1, "label": "встроенный пример"}


class RecognitionStory:
    """!
    @brief Сцены рассказа о распознавании.
    """

    ## @brief Левые края трёх каналов, px.
    LANE_X = (30, 450, 870)
    ## @brief Нижние линии уровней: вход, после слоя 1, 2, 3.
    ROW_BASE = (210, 355, 480, 605)
    ## @brief Наибольшая высота палочки, px.
    ROW_H = 60
    ## @brief Ширина палочки, px.
    BW = 22

    def __init__(self, data):
        """!
        @brief Готовит числа.
        @param data Словарь load_rooms().
        """
        self.d = data
        self.x = data["x"]
        self.trees = []
        for tm in data["templates"]:
            levels, shares = decompose(tm)
            self.trees.append((levels[-1][0], shares))
        # значения каналов по слоям: lane[q][m] — список чисел после слоя m
        self.lanes = []
        for total, shares in self.trees:
            cur, rows = list(self.x), [list(self.x)]
            for m in range(3):
                prod = [cur[i] * shares[m][i] for i in range(len(cur))]
                cur = [prod[i] + prod[i + 1] for i in range(0, len(prod), 2)]
                rows.append(cur)
            self.lanes.append((rows, cur[0] * total))
        self.out = [o for _, o in self.lanes]
        self.win = max(range(3), key=lambda q: self.out[q])
        self.level_max = [max(max(rows[m]) for rows, _ in self.lanes) or 1.0 for m in range(4)]
        self.scenes = [
            ("Начало", 6, self.s_title),
            ("Задача", 12, self.s_task),
            ("Эталоны комнат", 14, self.s_templates),
            ("Эталоны → доли → веса", 14, self.s_weights),
            ("Отпечаток входит в сеть", 10, self.s_input),
            ("Слой 1", 12, lambda st, t: self.s_layer(st, t, 0)),
            ("Слой 2", 11, lambda st, t: self.s_layer(st, t, 1)),
            ("Слой 3", 11, lambda st, t: self.s_layer(st, t, 2)),
            ("Кто больше?", 14, self.s_compare),
            ("Почему сеть быстрая", 16, self.s_fast),
            ("В программе", 14, self.s_program),
            ("Итог", 10, self.s_end),
        ]

    # ------------------------------------------------ геометрия
    def cx(self, q, k, n):
        """!
        @brief Левый край палочки k уровня из n палочек в канале q.
        """
        group = N // n
        centres = [self.LANE_X[q] + 40 + self.BW / 2 + i * 40 + (i // 2) * 12 + (i // 4) * 22
                   for i in range(N)]
        return sum(centres[k * group:(k + 1) * group]) / group - self.BW / 2

    def lane_title(self, st, q, alpha=1.0):
        """!
        @brief Заголовок канала.
        """
        col = LANE_COLORS[q]
        st.text(self.LANE_X[q] + 190, 70,
                f"Комната {LETTERS[q]}  (SPACEID {self.d['rooms'][q]})", 16,
                mix(BG, col, alpha), bold=True)

    def draw_row(self, st, q, m, vals, alpha=1.0, labels=True, color=None):
        """!
        @brief Палочки уровня m канала q.
        """
        n = len(vals)
        col = mix(BG, color or LANE_COLORS[q], alpha)
        for k in range(n):
            x = self.cx(q, k, n)
            hh = self.ROW_H * vals[k] / self.level_max[m]
            st.bar(x, self.ROW_BASE[m], self.BW, hh, col)
            if labels:
                st.text(x + self.BW / 2, self.ROW_BASE[m] - hh - 9, f"{vals[k]:.2f}", 9,
                        mix(BG, INK, alpha))

    def draw_weights(self, st, q, m, alpha=1.0):
        """!
        @brief Доли θm канала q — квадратики под уровнем m.
        """
        shares = self.trees[q][1][m]
        n = len(shares)
        for k in range(n):
            x = self.cx(q, k, n)
            st.box(x - 6, self.ROW_BASE[m] + 6, self.BW + 12, 20,
                   mix(BG, LANE_COLORS[q], alpha), width=2)
            st.text(x + self.BW / 2, self.ROW_BASE[m] + 16, f"{shares[k]:.2f}", 9,
                    mix(BG, INK, alpha))

    def draw_template(self, st, q, alpha=1.0, base=230, height=110):
        """!
        @brief Эталон комнаты q палочками.
        """
        tm = self.d["templates"][q]
        top = max(max(t) for t in self.d["templates"])
        for k in range(N):
            x = self.cx(q, k, N)
            hh = height * tm[k] / top
            st.bar(x, base, self.BW, hh, mix(BG, LANE_COLORS[q], alpha))
            st.text(x + self.BW / 2, base - hh - 9, f"{tm[k]:.2f}", 9, mix(BG, INK, alpha))

    # ------------------------------------------------ сцены
    def s_title(self, st, t):
        a = ease(seg(t, 0, 0.3))
        st.text(W / 2, 250, "Как быстрая нейронная сеть", 40, mix(BG, INK, a), bold=True)
        st.text(W / 2, 305, "узнаёт комнату по отпечатку Wi-Fi", 28, mix(BG, INK, a))
        st.text(W / 2, 370, f"Данные: {self.d['label']}", 16, mix(BG, GREY, a))
        st.narration("В прошлом рассказе мы разложили отпечаток на доли. Теперь посмотрим, "
                     "как из долей нескольких комнат получается сеть, которая отвечает на "
                     "вопрос: «В какой я комнате?»", a)

    def s_task(self, st, t):
        a = ease(seg(t, 0.05, 0.3))
        for q in range(3):
            x0 = 230 + q * 300
            st.box(x0, 170, 220, 170, mix(BG, LANE_COLORS[q], a), width=4)
            st.text(x0 + 110, 235, f"Комната {LETTERS[q]}", 22, mix(BG, LANE_COLORS[q], a),
                    bold=True)
            st.text(x0 + 110, 270, f"SPACEID {self.d['rooms'][q]}", 14, mix(BG, GREY, a))
        b = ease(seg(t, 0.35, 0.6))
        st.text(W / 2, 420, "Телефон где-то здесь и прислал новый отпечаток:", 18,
                mix(BG, INK, b))
        xs = [W / 2 - 4 * 40 + k * 40 for k in range(N)]
        for k in range(N):
            hh = 90 * self.x[k] / (max(self.x) or 1)
            st.bar(xs[k], 560, 24, hh, mix(BG, PURPLE, b))
            st.text(xs[k] + 12, 578, f"{self.d['rssi_x'][k]:.0f}", 10, mix(BG, GREY, b))
        c = ease(seg(t, 0.65, 0.85))
        st.text(W / 2, 610, "В какой он комнате?", 26, mix(BG, RED, c), bold=True)
        st.narration("Задача: на этаже есть комнаты А, Б и В. Пришло новое измерение — восемь "
                     "палочек (под ними сила сигнала в дБм). Нужно сказать, в какой комнате "
                     "стоит телефон.")

    def s_templates(self, st, t):
        for q in range(3):
            a = ease(seg(t, 0.05 + q * 0.2, 0.25 + q * 0.2))
            self.lane_title(st, q, a)
            self.draw_template(st, q, a)
        b = ease(seg(t, 0.7, 0.85))
        st.text(W / 2, 330, "эталон = среднее всех измерений комнаты, длина вектора = 1", 18,
                mix(BG, INK, b), bold=True)
        st.text(W / 2, 365, "(измерения человека, чей отпечаток распознаём, в эталон не "
                            "входят)", 14, mix(BG, GREY, b))
        st.narration("Заранее, ещё до распознавания, для каждой комнаты готовим эталон: "
                     "средний отпечаток комнаты. Это три набора палочек — по одному на "
                     "комнату.")

    def s_weights(self, st, t):
        for q in range(3):
            self.lane_title(st, q)
        a = ease(seg(t, 0.05, 0.4))
        for q in range(3):
            if a < 1:
                self.draw_template(st, q, 1 - a)
            for m in range(3):
                b = ease(seg(t, 0.15 + m * 0.15, 0.35 + m * 0.15))
                self.draw_weights(st, q, m, b)
                if q == 0 and b > 0:
                    st.text(12, self.ROW_BASE[m] + 16, f"θ{m}", 15, mix(BG, RED, b), anchor="w",
                            bold=True)
            c = ease(seg(t, 0.65, 0.8))
            total = self.trees[q][0]
            st.text(self.cx(q, 0, 1) + self.BW / 2, self.ROW_BASE[3] + 16, f"S = {total:.2f}",
                    13, mix(BG, LANE_COLORS[q], c), bold=True)
        st.narration("Каждый эталон раскладываем на доли, как в прошлом рассказе: θ0 для пар, "
                     "θ1 для пар сумм, θ2 для последней пары и общая сумма S. Доли комнаты — "
                     "это веса её канала сети. Получилось три канала.")

    def s_input(self, st, t):
        for q in range(3):
            self.lane_title(st, q)
            for m in range(3):
                self.draw_weights(st, q, m)
        a = ease(seg(t, 0.1, 0.7))
        xs = [W / 2 - 4 * 40 + k * 40 for k in range(N)]
        for q in range(3):
            for k in range(N):
                x = lerp(xs[k], self.cx(q, k, N), a)
                b = lerp(560, self.ROW_BASE[0], a)
                hh = lerp(90 * self.x[k] / (max(self.x) or 1),
                          self.ROW_H * self.x[k] / self.level_max[0], a)
                st.bar(x, b, lerp(24, self.BW, a), hh, PURPLE)
        if a >= 1:
            for q in range(3):
                self.draw_row(st, q, 0, self.x, color=PURPLE)
        st.narration("Новый отпечаток копируется во все три канала сразу. Каналы одинаковые "
                     "по устройству, разные только веса — доли своей комнаты.")

    def s_layer(self, st, t, m):
        for q in range(3):
            self.lane_title(st, q)
            for lv in range(3):
                self.draw_weights(st, q, lv)
            rows, _ = self.lanes[q]
            for lv in range(m + 1):
                self.draw_row(st, q, lv, rows[lv], color=PURPLE if lv == 0 else None)
        a = ease(seg(t, 0.1, 0.35))
        b = ease(seg(t, 0.4, 0.75))
        for q in range(3):
            rows, _ = self.lanes[q]
            shares = self.trees[q][1][m]
            cur = rows[m]
            n = len(cur)
            if a > 0:
                for k in range(n):
                    x = self.cx(q, k, n)
                    st.line(x + self.BW / 2, self.ROW_BASE[m] + 28, x + self.BW / 2,
                            self.ROW_BASE[m] + 34, mix(BG, RED, a), 2)
                    st.text(x + self.BW / 2, self.ROW_BASE[m] + 42, f"{cur[k] * shares[k]:.2f}",
                            9, mix(BG, RED, a))
            if b > 0:
                self.draw_row(st, q, m + 1, rows[m + 1], alpha=b)
        names = ["пары", "пары сумм", "последнюю пару"]
        st.text(12, self.ROW_BASE[m] + 16, f"× θ{m}", 15, RED, anchor="w", bold=True)
        st.narration(f"Слой {m + 1}: в каждом канале палочку умножаем на её долю θ{m} "
                     f"(красные числа) и складываем {names[m]}. Все три канала работают "
                     f"одновременно, каждый со своими долями.")

    def s_compare(self, st, t):
        a = ease(seg(t, 0.05, 0.35))
        top = max(self.out) or 1.0
        for q in range(3):
            x0 = 260 + q * 270
            hh = 260 * self.out[q] / top * a
            col = LANE_COLORS[q]
            st.bar(x0, 560, 120, hh, col)
            st.text(x0 + 60, 560 - hh - 18, f"{self.out[q]:.3f}", 18, INK, bold=True)
            st.text(x0 + 60, 585, f"Комната {LETTERS[q]}", 18, col, bold=True)
        st.text(W / 2, 80, "выход канала = (число после слоя 3) × S = похожесть на эталон", 18,
                mix(BG, INK, a))
        b = ease(seg(t, 0.45, 0.6))
        if b > 0:
            x0 = 260 + self.win * 270
            st.box(x0 - 10, 560 - 260 - 50, 140, 260 + 60, mix(BG, RED, b), fill="", width=4)
        c = ease(seg(t, 0.65, 0.8))
        truth = self.d["truth"]
        ok = self.win == truth
        st.text(W / 2, 140, f"Ответ сети: комната {LETTERS[self.win]}", 28, mix(BG, RED, c),
                bold=True)
        st.text(W / 2, 180, f"на самом деле: комната {LETTERS[truth]} — "
                            f"{'верно' if ok else 'ошибка'}", 18, mix(BG, INK, c))
        st.text(W / 2, 640, "пример подобран так, чтобы разницу было видно глазами; "
                            "точки доступа — те, где комнаты различаются сильнее всего", 13,
                mix(BG, GREY, c))
        st.narration("У каждого канала на выходе одно число — насколько отпечаток похож на "
                     "эталон комнаты. Побеждает самое большое число. Ошибается сеть, когда "
                     "отпечаток почти одинаково похож на две соседние комнаты.")

    def s_fast(self, st, t):
        st.text(W / 2, 60, "Почему «быстрая»", 28, INK, bold=True)
        a = ease(seg(t, 0.05, 0.3))
        rows = [("Слой 1", "каждый узел — 2 умножения и 1 сложение"),
                ("Слой 2", "то же, узлов вдвое меньше"),
                ("Слой 3", "то же, узлов ещё вдвое меньше")]
        for i, (l, r) in enumerate(rows):
            y = 150 + i * 50
            st.text(330, y, l, 20, mix(BG, INK, a), anchor="e", bold=True)
            st.text(350, y, r, 18, mix(BG, INK, a), anchor="w")
        b = ease(seg(t, 0.35, 0.6))
        st.text(W / 2, 340, "Все узлы одного слоя считаются одновременно, все каналы — тоже.",
                20, mix(BG, PURPLE, b), bold=True)
        st.text(W / 2, 380, "На параллельной схеме время = число слоёв: 3 шага для 8 палочек, "
                            "4 шага для 256.", 18, mix(BG, INK, b))
        c = ease(seg(t, 0.65, 0.85))
        st.text(W / 2, 450, "Честно: если считать на обычном процессоре по одному умножению,", 16,
                mix(BG, GREY, c))
        st.text(W / 2, 478, "пирамида умножает чуть больше, чем прямое скалярное "
                            "произведение (8 + 4 + 2 против 8).", 16, mix(BG, GREY, c))
        st.text(W / 2, 506, "Выигрыш — в параллельности и в том, что веса — простые доли.", 16,
                mix(BG, GREY, c))
        st.narration("Сеть быстрая, потому что каждый узел делает крошечную работу с парой "
                     "чисел, а все узлы слоя можно считать одновременно. Тогда время ответа "
                     "равно числу слоёв, а не числу точек доступа.")

    def s_program(self, st, t):
        a = ease(seg(t, 0.05, 0.3))
        st.text(W / 2, 110, "В UJIApp (окно «БНС»)", 28, mix(BG, INK, a), bold=True)
        lines = [("сначала", "этаж определяет SVD (верно в 96 % случаев)"),
                 ("вместо 3 комнат", "все зоны этажа: 8–23 канала"),
                 ("вместо 8 палочек", "256 = 4 · 4 · 4 · 4 точки доступа этажа"),
                 ("ответ", "зона с самым большим выходом"),
                 ("результат", "зона из 4 комнат верна примерно в 70 % случаев")]
        for i, (l, r) in enumerate(lines):
            b = ease(seg(t, 0.2 + i * 0.13, 0.35 + i * 0.13))
            y = 190 + i * 62
            st.text(W / 2 - 30, y, l, 19, mix(BG, GREY, b), anchor="e")
            st.line(W / 2 - 15, y, W / 2 + 15, y, mix(BG, RED, b), 3, arrow=True)
            st.text(W / 2 + 30, y, r, 19, mix(BG, INK, b), anchor="w", bold=True)
        st.narration("В программе всё так же, только каналов столько, сколько зон на этаже, "
                     "а точек доступа 256. Цифры — из окна «БНС» при делении по людям.")

    def s_end(self, st, t):
        a = ease(seg(t, 0, 0.3))
        st.text(W / 2, 200, "Коротко", 34, mix(BG, INK, a), bold=True)
        items = ["1. Эталон каждой комнаты раскладываем на доли — это веса её канала.",
                 "2. Новый отпечаток идёт во все каналы: × доли, + пары, слой за слоем.",
                 "3. Выход канала = похожесть на эталон комнаты.",
                 "4. Ответ — комната с самым большим выходом."]
        for i, s in enumerate(items):
            b = ease(seg(t, 0.15 + i * 0.12, 0.3 + i * 0.12))
            st.text(200, 290 + i * 55, s, 20, mix(BG, INK, b), anchor="w")
        st.narration("Конец. Кнопка «Сначала» или клавиша Home — посмотреть ещё раз.")


def main():
    """! @brief Точка входа. """
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    demo = "--demo" in sys.argv
    if not demo and args:
        path = args.pop(0)
    else:
        path = None if demo else os.path.join("data", "trainingData.csv")
    story = RecognitionStory(load_rooms(path))
    player = Player(story)
    player.root.title("Как БНС узнаёт комнату")
    if "--frames" in sys.argv:
        player.save_frames(args[0] if args else "story_frames")
        return
    player.run()


if __name__ == "__main__":
    main()
