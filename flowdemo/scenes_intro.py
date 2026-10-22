# -*- coding: utf-8 -*-
"""!
@file scenes_intro.py
@brief Вступительная сцена: из чего состоит программа и как по ней бегут данные.
"""

from .engine import (Arrow, Box, Cursor, Dot, INK, MUTED, Rect, Scene, Text, Token, W)


class ProgramMap(Scene):
    """!
    @brief Карта модулей: окна, контроллеры, модели, библиотеки, math_core, файлы.

    @details Плашки появляются группами с пояснением ролей простыми словами
    (театр: сцена, режиссёры, память, мастерские, калькулятор). Затем один
    клик пользователя прогоняется по цепочке «окно → контроллер → модель и
    библиотеки → math_core → окно», а посылка с данными едет по стрелкам.
    """
    chapter = "Введение"
    title = "Из чего сделана программа"

    def build(self) -> None:
        """!
        @brief Раскладка карты и анимация.
        """
        ex = self.ex
        col_v, col_c, col_m, col_f = 3.0, 6.75, 10.35, 13.9
        rows = [6.75, 5.95, 5.15, 4.35, 3.55]

        # --- подписи столбцов
        heads = [(col_v, "Окна (View)", "views/"), (col_c, "Контроллеры", "controllers/"),
                 (col_m, "Модели", "models.py"), (col_f, "Файлы с данными", "data/")]
        head_actors = []
        for x, name, path in heads:
            head_actors.append((self.add(Text(x, 7.55, name, size=13, weight="bold")),
                                self.add(Text(x, 7.22, path, size=9.5, mono=True, color=MUTED))))

        views = ["MainView", "HeatmapView", "DetailView", "PrototypeView", "ResearchView"]
        ctrls = ["MainController", "HeatmapController", "DetailController",
                 "PrototypeController", "ResearchController"]
        v_boxes = [self.add(Box(col_v, y, 2.9, 0.62, n, kind="view", size=12))
                   for n, y in zip(views, rows)]
        c_boxes = [self.add(Box(col_c, y, 3.3, 0.62, n, kind="controller", size=12))
                   for n, y in zip(ctrls, rows)]
        m_view = self.add(Box(col_m, 6.35, 2.9, 0.75, "ViewerModel", sub="выбор, выборка точек",
                              kind="model", size=12))
        m_res = self.add(Box(col_m, 4.75, 2.9, 0.75, "ResearchModel", sub="поток расчёта, отчёт",
                             kind="model", size=12))
        f_tr = self.add(Box(col_f, 6.35, 2.9, 0.75, ex.train_file,
                            sub=f"{ex.n_train} строк x {ex.n_wap} WAP", kind="data", size=11.5))
        f_va = self.add(Box(col_f, 5.35, 2.9, 0.75, ex.val_file,
                            sub=f"{ex.n_val} строк", kind="data", size=11.5))
        mvc = self.add(Box(col_m + 1.75, 3.55, 6.4, 0.62, "mvc.py: Observable · Model · View · "
                           "Controller · FigurePanel", kind="plain", size=10.5, weight="normal"))

        libs = [("data.py", "чтение CSV"), ("points.py", "карта точек"),
                ("heatmap.py", "тепловая карта"), ("prototype.py", "эталон класса"),
                ("research.py", "исследование"), ("research_plots.py", "графики")]
        l_boxes = []
        x0, step = 1.55, 2.58
        for k, (n, what) in enumerate(libs):
            l_boxes.append(self.add(Box(x0 + k * step, 2.45, 2.42, 0.72, n, sub=what, kind="lib",
                                        size=11.5, sub_mono=False)))
        math = self.add(Box(W / 2, 1.58, 15.0, 0.5, "math_core.py — все формулы: нормировка RSSI, "
                            "статистика, SVD, критерий Фишера, эталоны, метрики", kind="math",
                            size=11, weight="normal"))

        # --- появление по группам
        t = 0.4
        self.say(t, 4.6, "Программа устроена как театр. Окна — это сцена: их видит пользователь, "
                         "на них нажимают кнопки.")
        for h in head_actors[0]:
            h.show(t)
        for k, b in enumerate(v_boxes):
            b.show(t + 0.3 + 0.18 * k, 0.45)
        t = 4.8
        self.say(t, 9.0, "Контроллеры — режиссёры: слышат нажатия и решают, кого позвать "
                         "и что перерисовать.")
        for h in head_actors[1]:
            h.show(t)
        for k, b in enumerate(c_boxes):
            b.show(t + 0.3 + 0.18 * k, 0.45)
        for k in range(5):
            self.add(Arrow([(col_v + 1.5, rows[k]), (col_c - 1.7, rows[k])], color="#9aa3ad",
                           lw=1.4, head=0.14)).draw(t + 1.4 + 0.15 * k, 0.5)
        t = 9.2
        self.say(t, 13.2, "Модели — память программы: что сейчас выбрано и как идёт расчёт. "
                          "Когда в модели что-то меняется, она рассылает событие.")
        for h in head_actors[2]:
            h.show(t)
        m_view.show(t + 0.3)
        m_res.show(t + 0.5)
        mvc.show(t + 1.2)
        t = 13.4
        self.say(t, 18.2, "Библиотеки — мастерские: в одной читают таблицу, в другой рисуют "
                          "точки, в третьей строят тепловую карту или считают исследование.")
        for k, b in enumerate(l_boxes):
            b.show(t + 0.2 + 0.2 * k, 0.45)
        t = 18.4
        self.say(t, 22.4, "А math_core — калькулятор. Все формулы живут только в нём, "
                          "библиотеки лишь подают в него числа.")
        math.show(t + 0.2)
        math.pulse(t + 1.0, 0.8)
        t = 22.6
        self.say(t, 27.0, f"Сырьё — две таблицы замеров Wi‑Fi: {ex.n_train} строк для обучения "
                          f"и {ex.n_val} для проверки. В каждой строке {ex.n_wap} чисел RSSI.")
        for h in head_actors[3]:
            h.show(t)
        f_tr.show(t + 0.3)
        f_va.show(t + 0.5)

        # --- один клик по цепочке
        t = 27.4
        self.say(t, 37.6, "Один клик запускает цепочку: окно → контроллер → модель и "
                          "библиотеки → math_core → и обратно в окно. Дальше разберём каждую "
                          "такую цепочку на настоящих данных.")
        cur = self.add(Cursor(1.2, 7.3))
        cur.show(t, 0.3)
        cur.go(t + 0.3, 0.8, v_boxes[0].p0["x"] - 0.6, rows[0] - 0.05)
        cur.click(t + 1.2)
        v_boxes[0].lit(t + 1.2, t + 2.4)
        lx = l_boxes[1].p0["x"]
        hops = [
            ([(col_v + 1.45, rows[0] + 0.12), (col_c - 1.65, rows[0] + 0.12)], "клик", c_boxes[0]),
            ([(col_c + 1.65, rows[0] + 0.05), (col_m - 1.45, 6.4)], "здание 0, этаж 0", m_view),
            ([(col_m - 1.0, 5.97), (8.65, 5.55), (8.65, 3.02), (lx + 0.5, 3.02), (lx + 0.5, 2.83)],
             "300 строк", l_boxes[1]),
            ([(lx, 2.09), (lx, 1.84)], "", math),
            ([(lx - 0.6, 2.83), (lx - 0.6, 3.02), (1.3, 3.02), (1.3, rows[0]), (1.55, rows[0])],
             "цвета точек", v_boxes[0]),
        ]
        tt = t + 1.6
        for k, (pts, lab, target) in enumerate(hops):
            curve = 0.18 if k == 1 else 0.0
            arr = self.add(Arrow(pts, color="#e07b00", lw=2.4, curve=curve, head=0.2, z=7))
            arr.draw(tt, 0.6)
            if lab:
                tok = self.add(Token(pts[0][0], pts[0][1], lab, size=10))
                tok.show(tt, 0.25)
                tok.along(tt + 0.15, 1.0, arr.points())
                tok.hide(tt + 1.25, 0.3)
            target.lit(tt + 0.9, tt + 1.9)
            arr.hide(tt + 6.5 - k * 0.6, 0.6)
            tt += 1.45
        cur.hide(tt + 0.2)

        legend = self.legend(0.4, 7.62, t=37.8)
        for h in (h for pair in head_actors for h in pair):
            h.hide(37.5, 0.4)
        legend.hide(41.5, 0.4)
        self.say(37.8, 41.8, "Цвет плашки подсказывает роль. Запомните цвета — они будут во всех "
                             "сценах.")
        self.duration = 42.4


## @brief Сцены модуля по порядку.
SCENES = [ProgramMap]
