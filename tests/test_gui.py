# -*- coding: utf-8 -*-
"""!
@file test_gui.py
@brief Окна «БНС», «Проверка отпечатка» и «Справка»: открытие, расчёт,
проверка записи.

@details Пропускается без tkinter или без дисплея.
"""

import os
import time

import pytest

tk = pytest.importorskip("tkinter")
import matplotlib  # noqa: E402

matplotlib.use("TkAgg")


@pytest.fixture
def root():
    """!
    @brief Скрытое главное окно Tk.
    """
    if os.name != "nt" and not os.environ.get("DISPLAY") and os.uname().sysname != "Darwin":
        pytest.skip("нет дисплея")
    try:
        r = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk недоступен: {exc}")
    r.withdraw()
    yield r
    r.destroy()


def wait(root, cond, timeout=120.0):
    """!
    @brief Обрабатывает события Tk, пока cond() не станет истинным.
    """
    t0 = time.time()
    while not cond():
        root.update()
        time.sleep(0.02)
        assert time.time() - t0 < timeout, "истекло время ожидания"


def test_fnn_window_and_check(root):
    """!
    @brief «Запустить» строит отчёт и графики; окно проверки находит комнату.
    """
    from ujiapp.controllers.fnn_controller import FnnController
    from ujiapp.fnn_plots import FnnPlotter
    from ujiapp.data import UjiDataset
    from ujiapp.models import FnnModel
    from conftest import synthetic_frame

    model = FnnModel(UjiDataset(synthetic_frame(0)))
    ctl = FnnController.open(model, root)
    assert ctl.view.degree_var.get() == 1
    assert ctl.view.kernel_norm == "len"
    ctl.view.norm_var.set("сумма 1")
    ctl.view.degree_var.set(2)
    ctl.run()
    wait(root, lambda: model.report is not None and not model.running)
    root.update()
    assert model.cfg.kernel_norm == "sum" and model.cfg.degree == 2
    assert "Ядра Дорогова" in ctl.view.log_text()
    assert set(ctl.view.panels) == set(FnnPlotter.TITLES)
    for panel in ctl.view.panels.values():
        assert panel.fig.axes
    ctl.open_check()
    chk = ctl.checker
    chk.check()
    root.update()
    assert "Комната:" in chk.view.info.get()
    assert chk.view.panel.fig.axes
    ctl.close()
    ctl.view.window.destroy()


def test_help_window(root):
    """!
    @brief Справка строится, в разделе 16 нет зон, есть ядра и «направление 0».
    """
    from ujiapp import help_text
    text = help_text.plain_text()
    assert "зона" not in text.lower().replace("горизонтал", "")
    assert "направление 0" in text
    from ujiapp.controllers.help_controller import HelpController
    ctl = HelpController.open(root)
    root.update()
    ctl.view.window.destroy()
