#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""!
@file make_test_data.py
@brief Синтетические trainingData.csv и ValidationData.csv для проверки сборки.

@details Данные того же формата, что UJIndoorLoc (3 здания, 13 классов,
520 WAP), строит flowdemo.samples.make_demo_frames. Нужны сценарию GitHub
Actions, чтобы прогнать собранный exe, не кладя настоящие данные в
репозиторий. В сборку эти файлы не попадают.
@code
python build_tools/make_test_data.py ПАПКА
@endcode
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None) -> None:
    """!
    @brief Пишет два CSV в указанную папку.
    @param argv Аргументы (None — sys.argv): единственный — папка вывода.
    """
    argv = sys.argv[1:] if argv is None else argv
    out = argv[0] if argv else "testdata"
    os.makedirs(out, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    from flowdemo.samples import make_demo_frames
    train, val = make_demo_frames()
    train.to_csv(os.path.join(out, "trainingData.csv"), index=False)
    val.to_csv(os.path.join(out, "ValidationData.csv"), index=False)
    print(f"train {len(train)} строк, val {len(val)} строк -> {out}")


if __name__ == "__main__":
    main()
