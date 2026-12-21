# -*- coding: utf-8 -*-
"""!
@file test_gui.py
@brief Окна «БНС» и «Справка»: открытие, расчёт, графики.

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


def test_fnn_window(root):
    """!
    @brief Поля r = 5, p = 4, d = 1 по умолчанию; «Запустить» строит отчёт и графики.
    """
    from conftest import synthetic_frame
    from ujiapp.controllers.fnn_controller import FnnController
    from ujiapp.data import UjiDataset
    from ujiapp.fnn_plots import FnnPlotter
    from ujiapp.models import FnnModel

    model = FnnModel(UjiDataset(synthetic_frame(0)))
    ctl = FnnController.open(model, root)
    assert ctl.view.rank_var.get() == 5
    assert ctl.view.degree_var.get() == 1
    ctl.view.rank_var.set(4)
    ctl.view.base_var.set(2)
    ctl.view.selection_var.set("t")
    ctl.view.degree_var.set(2)
    ctl.run()
    wait(root, lambda: model.report is not None and not model.running)
    root.update()
    assert (model.cfg.rank, model.cfg.base, model.cfg.selection, model.cfg.degree) == \
        (4, 2, "t", 2)
    assert "Комната при верном классе" in ctl.view.log_text()
    assert set(ctl.view.panels) == set(FnnPlotter.TITLES)
    for panel in ctl.view.panels.values():
        assert panel.fig.axes
    ctl.close()
    ctl.view.window.destroy()


def test_help_window(root):
    """!
    @brief Справка строится: нет зон и проверки отпечатка, есть «направление 0».
    """
    from ujiapp import help_text
    from ujiapp.controllers.help_controller import HelpController
    text = help_text.plain_text()
    assert " зон" not in text and "Проверка отпечатка" not in text
    assert "направление 0" in text
    ctl = HelpController.open(root)
    root.update()
    ctl.view.window.destroy()
