#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""!
@file main.py
@brief Точка входа исследовательской программы UJIndoorLoc.

@details Запуск окна (как раньше floor_point_viewer.py):
@code
python3 main.py
@endcode
Консольный прогон исследования без окон (вывод как у
uji_svd_ap_selection.py без проверки по USERID плюс раздел эталонов):
@code
python3 main.py --cli
@endcode
Устройство для параллельного распознавания (по умолчанию auto: CUDA, затем
Apple MPS, затем CPU):
@code
python3 main.py --cli --device mps
@endcode
Данные: ./data/trainingData.csv и ./data/ValidationData.csv относительно
текущего каталога или каталога с main.py (см. ujiapp/config.py). В собранной
под Windows программе папка data ищется рядом с UJIApp.exe.
"""

import argparse
import sys

from ujiapp import config
from ujiapp.data import UjiDataLoader


def run_gui(train_path: str) -> None:
    """!
    @brief Открывает главное окно.
    @param train_path Путь к обучающей выборке.
    """
    from ujiapp.controllers.main_controller import MainController
    from ujiapp.models import ViewerModel
    from ujiapp.views.main_view import MainView

    ds = UjiDataLoader().load(train_path)
    model = ViewerModel(ds)
    view = MainView(ds.buildings())
    MainController(model, view)
    view.mainloop()


def run_cli(train_path: str, val_path: str) -> None:
    """!
    @brief Выполняет исследование в консоли.
    @param train_path Путь к обучающей выборке.
    @param val_path Путь к валидационной выборке.
    """
    from ujiapp.research import ExperimentRunner

    loader = UjiDataLoader()
    ExperimentRunner(loader.load(train_path), loader.load(val_path)).run()


def show_error(text: str) -> None:
    """!
    @brief Показывает ошибку в окне сообщения.
    @details Нужна собранной оконной программе: у неё нет консоли, и текст
    sys.exit() никто бы не увидел.
    @param text Текст ошибки.
    """
    try:
        import tkinter as tk
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("UJIApp", text)
        root.destroy()
    except Exception:                     # нет Tk — остаётся только выход с текстом
        pass


def main(argv=None) -> None:
    """!
    @brief Разбор аргументов командной строки и запуск.
    @param argv Аргументы (None — sys.argv).
    """
    p = argparse.ArgumentParser(description="UJIndoorLoc: точки, heatmap, SVD/Фишер")
    p.add_argument("--cli", action="store_true", help="исследование в консоли, без окон")
    p.add_argument("--train", default=config.CSV_PATH, help="путь к trainingData.csv")
    p.add_argument("--val", default=config.VAL_CSV_PATH, help="путь к ValidationData.csv")
    p.add_argument("--device", default=config.PARALLEL_DEVICE,
                   choices=["auto", "cuda", "mps", "cpu"],
                   help="устройство PyTorch для параллельного распознавания")
    args = p.parse_args(argv)
    config.PARALLEL_DEVICE = args.device
    try:
        if args.cli:
            run_cli(args.train, args.val)
        else:
            run_gui(args.train)
    except FileNotFoundError as exc:
        if config.is_frozen() and not args.cli:
            show_error(f"{exc}\n\nПапка data ищется здесь:\n{config.app_dir()}")
            sys.exit(1)
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
