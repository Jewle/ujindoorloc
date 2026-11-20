# -*- coding: utf-8 -*-
"""!
@file help_controller.py
@brief Контроллер окна «Справка».
"""

import tkinter as tk

from .. import help_text
from ..mvc import Controller
from ..views.help_view import HelpView


class HelpController(Controller):
    """!
    @brief Связывает текст справки (help_text) и HelpView.

    @details Модели у окна нет: текст справки неизменен. Выбор раздела в
    списке выводит его текст; «Сохранить в файл…» записывает всю справку в
    текстовый файл UTF-8.
    """

    def __init__(self, view: HelpView):
        """!
        @brief Связывает окно и текст справки, открывает первый раздел.
        @param view Окно справки.
        """
        super().__init__(None, view)
        view.bind_commands(self.show_section, self.save)
        view.select(0)
        self.show_section(0)

    @classmethod
    def open(cls, master: tk.Misc) -> "HelpController":
        """!
        @brief Создаёт окно и контроллер.
        @param master Главное окно.
        @return Контроллер.
        """
        titles = [title for title, _ in help_text.SECTIONS]
        return cls(HelpView(master, titles))

    def show_section(self, index: int) -> None:
        """!
        @brief Выводит раздел справки.
        @param index Номер раздела.
        """
        title, text = help_text.SECTIONS[index]
        self.view.show(title, help_text.blocks(text))

    def save(self) -> None:
        """!
        @brief Сохраняет всю справку в текстовый файл.
        """
        path = self.view.ask_save_path()
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(help_text.plain_text())
