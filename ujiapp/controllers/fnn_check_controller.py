# -*- coding: utf-8 -*-
"""!
@file fnn_check_controller.py
@brief Контроллер окна «Проверка отпечатка».
"""

import tkinter as tk
from typing import Optional

from ..fnn_plots import FnnCheckPlotter
from ..fnn_research import FnnSystem
from ..models import FnnModel
from ..mvc import Controller
from ..views.fnn_check_view import FnnCheckView


class FnnCheckController(Controller):
    """!
    @brief Связывает обученную систему из FnnModel с окном «Проверка отпечатка».

    @details Списки строятся по последнему расчёту окна «БНС»; после нового
    расчёта они обновляются. В списке отпечатков — записи проверочной
    выборки выбранного класса.
    """

    def __init__(self, model: FnnModel, view: FnnCheckView):
        """!
        @brief Создаёт контроллер.
        @param model Модель окна «БНС».
        @param view Окно.
        """
        super().__init__(model, view)
        self._system: Optional[FnnSystem] = None
        view.bind_commands(self.select_class, self.check)
        view.on_close(self.detach)
        self.listen("finished", lambda report: self.reload())
        self.reload()

    @classmethod
    def open(cls, model: FnnModel, master: tk.Misc) -> "FnnCheckController":
        """!
        @brief Создаёт окно и контроллер.
        @param model Модель окна «БНС».
        @param master Родительское окно.
        @return Контроллер.
        """
        return cls(model, FnnCheckView(master))

    @staticmethod
    def _class_text(c: int) -> str:
        """!
        @brief Подпись класса.
        @param c Метка класса.
        @return «здание/этаж».
        """
        return f"{c // 10}/{c % 10}"

    def _class(self) -> int:
        """!
        @brief Выбранный класс.
        @return Метка класса.
        """
        b, f = self.view.class_var.get().split("/")
        return int(b) * 10 + int(f)

    def reload(self) -> None:
        """!
        @brief Заполняет списки по последнему расчёту.
        """
        rep = self.model.report
        self._system = None if rep is None else rep.system
        sysm = self._system
        if sysm is None:
            self.view.set_status("Сначала нажмите «Запустить» в окне «БНС».")
            return
        self.view.set_classes([self._class_text(c) for c in sysm.classes])
        self.view.set_variants(sysm.variants)
        if self.view.class_var.get() not in [self._class_text(c) for c in sysm.classes]:
            self.view.class_var.set(self._class_text(sysm.classes[0]))
        if self.view.variant_var.get() not in sysm.variants:
            self.view.variant_var.set(sysm.variants[0])
        cfg = rep.cfg
        self.view.set_status(f"Расчёт: зона из {cfg.rooms_per_zone} комн., ранг SVD {cfg.rank}. "
                             f"В списке — записи проверочной выборки класса.")
        self.select_class()

    def select_class(self) -> None:
        """!
        @brief Выбран класс: список его записей и пустая плоскость.
        """
        if self._system is None:
            return
        c = self._class()
        self.view.set_rows(self._system.test_rows(c))
        self.view.set_info("")
        FnnCheckPlotter.empty(self.view.panel.fig, self._system.class_extent(c), c)
        self.view.panel.draw_idle()

    def check(self) -> None:
        """!
        @brief «Проверить»: локализация выбранной записи и рисунок.
        """
        if self._system is None or not self.view.row_var.get():
            return
        c = self._class()
        res = self._system.check(int(self.view.row_var.get()), self.view.variant_var.get())
        FnnCheckPlotter.result(self.view.panel.fig, self._system.class_extent(c), res)
        self.view.panel.draw_idle()
        ok_cls = "верно" if res.pred_class == res.true_class else "неверно"
        ok_zone = "верно" if res.pred_zone == res.true_zone else "неверно"
        self.view.set_info(
            f"Класс:  истинный {self._class_text(res.true_class)}, "
            f"по SVD {self._class_text(res.pred_class)} ({ok_cls})\n"
            f"Зона:   истинная {res.true_zone % 1000}, по БНС {res.pred_zone % 1000} "
            f"в классе {self._class_text(res.pred_class)} ({ok_zone})\n"
            f"Точка:  истинная ({res.true_xy[0]:.1f}; {res.true_xy[1]:.1f}), "
            f"оценка ({res.est_xy[0]:.1f}; {res.est_xy[1]:.1f})\n"
            f"Ошибка: {res.error_m:.1f} м")
