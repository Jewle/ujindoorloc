# -*- coding: utf-8 -*-
"""!
@file scenes_outro.py
@brief Заключительная сцена: три дороги данных коротко, на настоящих числах.
"""

from typing import List, Sequence, Tuple

from .engine import Arrow, Box, MUTED, Scene, Text, Token, W, measure


class WholePicture(Scene):
    """!
    @brief Итоговая карта: запуск и точки, heatmap класса, исследование.

    @details Каждая «дорога» — цепочка плашек слева направо (окно ->
    контроллер -> модель -> библиотека -> math_core -> окно). Посылки с
    настоящими данными едут по стрелкам и показывают, как меняется их
    «форма»: вся таблица -> строки этажа -> 300 точек -> цвет и т.д.
    """
    chapter = "Итог"
    title = "Вся дорога данных — коротко"

    def _lane(self, y: float, name: str, steps: Sequence[Tuple[str, str, str]],
              tokens: Sequence[str], t0: float) -> float:
        """!
        @brief Рисует одну дорогу данных и запускает по ней посылки.
        @param y Высота дороги.
        @param name Подпись дороги слева.
        @param steps Плашки: (заголовок, подпись, роль).
        @param tokens Подписи посылок между соседними плашками (len(steps) - 1).
        @param t0 Момент начала.
        @return Момент окончания анимации дороги.
        """
        self.add(Text(0.4, y + 0.62, name, size=12.5, weight="bold", ha="left")).show(t0)
        x_left, x_right = 0.45, W - 0.35
        size, sub_size = 10.5, 9.0
        widths = [max(measure(a, size, weight="bold")[0], measure(b, sub_size, mono=True)[0]) + 0.3
                  for a, b, _ in steps]
        gap = (x_right - x_left - sum(widths)) / (len(steps) - 1)
        boxes: List[Box] = []
        x = x_left
        for (title, sub, kind), w in zip(steps, widths):
            boxes.append(self.add(Box(x + w / 2, y - 0.05, w, 0.78, title, sub=sub, kind=kind,
                                      size=size, sub_size=sub_size)))
            x += w + gap
        t = t0 + 0.3
        for k, b in enumerate(boxes):
            b.show(t, 0.4)
            if k == 0:
                b.lit(t + 0.2, t + 1.0)
            if k + 1 < len(boxes):
                a = (b.p0["x"] + widths[k] / 2 + 0.04, y - 0.05)
                c = (boxes[k + 1].p0["x"] - widths[k + 1] / 2 - 0.04, y - 0.05)
                arr = self.add(Arrow([a, c], color="#9aa3ad", lw=1.8, head=0.15))
                arr.draw(t + 0.35, 0.35)
            t += 0.55
        t += 0.2
        for k, label in enumerate(tokens):
            b0, b1 = boxes[k], boxes[k + 1]
            p0 = (b0.p0["x"], y - 0.62)
            p1 = (b1.p0["x"], y - 0.62)
            tok = self.add(Token(p0[0], p0[1], label, size=9.5))
            tok.show(t, 0.2)
            tok.along(t + 0.1, 0.85, [p0, p1])
            tok.hide(t + 0.95, 0.15)
            b1.lit(t + 0.8, t + 1.4)
            t += 1.15
        return t

    def build(self) -> None:
        """!
        @brief Три дороги и финальная фраза.
        """
        ex = self.ex
        sel = ex.report.selection
        demo = sel.best_by_m[ex.demo_m]

        t = 0.4
        self.say(t, 9.6, "Дорога первая: открыли программу. Таблица читается, модель выбирает 300 "
                         "точек этажа, math_core считает для каждой, сколько роутеров слышно, "
                         "и точки окрашиваются.")
        t_end = self._lane(6.75, "1. Открыли программу — карта точек", [
            (ex.train_file, "data/", "data"),
            ("UjiDataLoader", "load()", "lib"),
            ("ViewerModel", "sample_points()", "model"),
            ("FloorPointsPlotter", "draw()", "lib"),
            ("math_core", "detected_counts()", "math"),
            ("MainView", "карта точек", "view"),
        ], [f"{ex.n_train} строк", f"{ex.floor_idx.size} строк этажа",
            f"{ex.shown.size} точек", f"P: {ex.p_count} WAP", "цвета точек"], t)
        t = max(t_end, 9.8)
        self.say(t, t + 9.2, "Дорога вторая: кнопка «Heatmap класса». Контроллер берёт у модели "
                             "точки класса, библиотека строит матрицу, math_core считает маску, "
                             "доли и средние, окно рисует картинку.")
        t_end = self._lane(4.55, "2. Heatmap класса", [
            ("MainView", "Heatmap класса", "view"),
            ("HeatmapController", "refresh()", "controller"),
            ("ViewerModel", "class_subset()", "model"),
            ("ClassHeatmapBuilder", "build()", "lib"),
            ("math_core", "маска, доля, среднее", "math"),
            ("HeatmapView", "imshow", "view"),
        ], ["клик", f"здание {ex.b0}, этаж {ex.f0}", f"{ex.hm_n_rows} строк",
            f"{ex.hm_n_rows} x {ex.hm_n_cols}", "картинка"], t)
        t = max(t_end, t + 9.4)
        self.say(t, t + 9.4, "Дорога третья: «Запустить» в окне исследования. Расчёт идёт в "
                             "отдельном потоке: Фишер выбирает роутеры, SVD учит классы, "
                             "отпечатки распознаются, а окно получает отчёт и 9 графиков.")
        t_end = self._lane(2.35, "3. Исследование", [
            ("ResearchView", "Запустить", "view"),
            ("ResearchController", "run()", "controller"),
            ("ResearchModel", "start()", "model"),
            ("ExperimentRunner", "run()", "lib"),
            ("math_core", "Фишер, SVD, эталоны", "math"),
            ("ResearchView", "отчёт и графики", "view"),
        ], ["ExperimentConfig", "поток", f"{ex.n_train} x {ex.n_wap}",
            f"M = {ex.demo_m}, r = {demo.r}", f"точность {demo.acc * 100:.1f}%"], t)
        t = max(t_end, t + 9.6)
        self.say(t, t + 6.5, "Каждый раз одно и то же: окно ловит действие, контроллер зовёт модель "
                             "и библиотеки, math_core считает, окно показывает результат.")
        note = self.add(Text(W / 2, 1.4, "Любую сцену можно открыть снова: список «Сцена» внизу, "
                                          "перемотка ползунком, скорость — от 0.25× до 3×.",
                             size=11, color=MUTED))
        note.show(t + 1.0, 0.6)
        self.duration = t + 7.2


## @brief Сцены модуля по порядку.
SCENES = [WholePicture]
