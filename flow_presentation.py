#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""!
@file flow_presentation.py
@brief Анимированная презентация «Как текут данные в программе UJIndoorLoc».

@details Показывает по шагам, какие классы и функции программы вызываются,
когда пользователь открывает приложение, смотрит точки, кликает по точке,
открывает heatmap класса и эталон, запускает исследование, — и как при этом
меняются настоящие кусочки данных из trainingData.csv и ValidationData.csv.

Запуск окна с пультом (пуск/пауза, стоп, перемотка, скорость):
@code
python3 flow_presentation.py
python3 flow_presentation.py --train data/trainingData.csv --val data/ValidationData.csv
python3 flow_presentation.py --demo        # синтетические данные того же формата
@endcode

Без окна (для проверки):
@code
python3 flow_presentation.py --list                       # сцены и длительности
python3 flow_presentation.py --check                      # наложения, края, формулы
python3 flow_presentation.py --check --scene 5            # одна сцена
python3 flow_presentation.py --png out --scene 5 --every 0.5   # кадры в PNG
python3 flow_presentation.py --png out --scene 5 --at 3.2      # один кадр
python3 flow_presentation.py --check --module scenes_heatmap   # только сцены одного модуля
python3 flow_presentation.py --verify --scene 5 --fps 10       # быстрая отрисовка = полной?
@endcode
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib                                    # noqa: E402

from ujiapp import config                            # noqa: E402


def _parse_scenes(text, count):
    """!
    @brief Разбор номеров сцен: «5», «3-6», «1,4,7» (с 1).
    @param text Строка или None.
    @param count Всего сцен.
    @return Список номеров с 0 или None (все).
    """
    if not text:
        return None
    out = set()
    for part in text.replace(" ", "").split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return sorted(i - 1 for i in out if 1 <= i <= count)


def main(argv=None) -> None:
    """!
    @brief Разбор аргументов и запуск презентации или проверки.
    @param argv Аргументы (None — sys.argv).
    """
    p = argparse.ArgumentParser(description="Анимированная презентация потока данных UJIndoorLoc")
    p.add_argument("--train", default=config.CSV_PATH, help="путь к trainingData.csv")
    p.add_argument("--val", default=config.VAL_CSV_PATH, help="путь к ValidationData.csv")
    p.add_argument("--demo", action="store_true", help="синтетические данные вместо файлов")
    p.add_argument("--list", action="store_true", help="список сцен и длительностей")
    p.add_argument("--check", action="store_true", help="проверка раскладки без окна")
    p.add_argument("--png", metavar="DIR", help="сохранить кадры в PNG без окна")
    p.add_argument("--scene", help="номера сцен для --check/--png: 5, 3-6, 1,4")
    p.add_argument("--at", type=float, help="для --png: один кадр в момент T сцены")
    p.add_argument("--every", type=float, default=1.0, help="для --png: шаг кадров, с")
    p.add_argument("--fps", type=float, default=4.0, help="для --check/--verify: кадров в секунду")
    p.add_argument("--module", help="только сцены из модулей flowdemo, через запятую "
                                    "(например scenes_heatmap)")
    p.add_argument("--verify", action="store_true",
                   help="сравнить быструю послойную отрисовку плеера с полной (медленно)")
    args = p.parse_args(argv)

    headless = args.list or args.check or args.png or args.verify
    if headless:
        matplotlib.use("Agg")
    from flowdemo import engine, samples, story
    engine.setup_matplotlib()

    def prepare(report):
        return samples.prepare(args.train, args.val, args.demo, report)

    if not headless:
        player = engine.Player("UJIndoorLoc — как текут данные (анимированная презентация)",
                               prepare, story.build_scenes)
        player.run()
        return

    ex = prepare(lambda s: print("  " + s, file=sys.stderr))
    modules = [m.strip() for m in args.module.split(",")] if args.module else None
    count = len(story.scene_classes(modules))
    only = _parse_scenes(args.scene, count)
    scenes = story.build_scenes(ex, only, modules)
    if args.list:
        total = 0.0
        for i, s in enumerate(scenes):
            total += s.duration
            print(f"{i + 1:2d}. [{engine.fmt_time(total - s.duration)}] {s.duration:5.1f} с  "
                  f"{s.chapter} — {s.title}")
        print(f"Всего: {engine.fmt_time(total)}{'  (демо-данные)' if ex.demo else ''}")
    if args.png:
        os.makedirs(args.png, exist_ok=True)
        idxs = only if only is not None else range(len(scenes))
        for i in idxs:
            sc = scenes[i]
            times = [args.at] if args.at is not None else \
                [round(k * args.every, 3) for k in range(int(sc.duration / args.every) + 1)]
            for t in times:
                path = os.path.join(args.png, f"s{i + 1:02d}_t{t:06.2f}.png")
                engine.render_png(scenes, i, min(t, sc.duration), path)
            print(f"сцена {i + 1}: {len(times)} кадр(ов) -> {args.png}")
    if args.verify:
        print("\n".join(engine.verify_layered(scenes, only, fps=args.fps)))
    if args.check:
        issues = engine.check(scenes, fps=args.fps, only=only)
        if issues:
            print("\n".join(issues))
            print(f"Замечаний: {len(issues)}")
        else:
            print("Замечаний нет.")


if __name__ == "__main__":
    main()
