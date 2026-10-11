# -*- coding: utf-8 -*-
"""!
@file mvc.py
@brief Простой MVC-фреймворк для всех окон программы (Tkinter + matplotlib).

@details Схема:
- Model хранит состояние и рассылает события подписчикам (Observable);
- View строит окно и виджеты, ничего не считает и не знает про модель;
  наружу отдаёт значения виджетов и «крючки» для команд;
- Controller связывает их: подписывается на события модели, вешает команды
  на кнопки вида, вызывает библиотеки отрисовки и вычислений.

Помощники View (панель, кнопки, списки, полотно matplotlib) создают ровно те
же ttk-виджеты с теми же параметрами, что и исходный floor_point_viewer.py,
поэтому внешний вид окон не меняется.
"""

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


class Observable:
    """!
    @brief Издатель событий: подписка по имени события и рассылка.
    """

    def __init__(self):
        """!
        @brief Создаёт пустой список подписчиков.
        """
        self._subscribers: Dict[str, List[Callable[..., None]]] = {}

    def subscribe(self, event: str, callback: Callable[..., None]) -> Callable[[], None]:
        """!
        @brief Подписывает функцию на событие.
        @param event Имя события, например "redrawn".
        @param callback Функция, вызываемая с именованными аргументами события.
        @return Функция без аргументов, которая отменяет подписку.
        """
        self._subscribers.setdefault(event, []).append(callback)

        def unsubscribe():
            subs = self._subscribers.get(event, [])
            if callback in subs:
                subs.remove(callback)
        return unsubscribe

    def emit(self, event: str, **payload: Any) -> None:
        """!
        @brief Рассылает событие всем подписчикам.
        @param event Имя события.
        @param payload Данные события, передаются подписчикам как kwargs.
        """
        for cb in list(self._subscribers.get(event, [])):
            cb(**payload)


class Model(Observable):
    """!
    @brief Базовый класс моделей. Наследует Observable.
    """


class FigurePanel:
    """!
    @brief Полотно matplotlib с панелью навигации внутри Tk-контейнера.

    @details Повторяет связку из исходного viewer: ttk.Frame, Figure,
    FigureCanvasTkAgg, NavigationToolbar2Tk снизу, полотно сверху.
    """

    def __init__(self, master: tk.Misc, figsize=(8, 6), dpi: int = 100,
                 pack_frame: bool = True):
        """!
        @brief Создаёт фрейм, фигуру, полотно и панель инструментов.
        @param master Родительский Tk-виджет.
        @param figsize Размер фигуры в дюймах.
        @param dpi Разрешение фигуры.
        @param pack_frame Упаковать ли фрейм сразу (side=TOP, fill=BOTH, expand).
        """
        ## @brief Контейнер панели.
        self.frame = ttk.Frame(master)
        if pack_frame:
            self.frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        ## @brief Фигура matplotlib.
        self.fig = Figure(figsize=figsize, dpi=dpi)
        ## @brief Полотно Tk.
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame)
        ## @brief Панель навигации (зум, панорама, сохранение).
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.frame, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def connect(self, event: str, callback: Callable) -> int:
        """!
        @brief Подписка на событие matplotlib (клик, движение мыши, pick).
        @param event Имя события matplotlib, например "button_press_event".
        @param callback Обработчик.
        @return Идентификатор подключения.
        """
        return self.canvas.mpl_connect(event, callback)

    def draw_idle(self) -> None:
        """!
        @brief Перерисовать полотно при ближайшей возможности.
        """
        self.canvas.draw_idle()

    def navigation_active(self) -> bool:
        """!
        @brief Включён ли режим зума или панорамы на панели навигации.
        @return True, если клики сейчас принадлежат панели навигации.
        """
        return bool(self.canvas.toolbar is not None and self.canvas.toolbar.mode)


class View:
    """!
    @brief Базовый класс окон.

    @details Без master создаётся корневое окно tk.Tk, с master — дочернее
    tk.Toplevel. Методы add_* добавляют стандартные ttk-виджеты на панель.
    """

    def __init__(self, master: Optional[tk.Misc] = None, title: str = "",
                 geometry: str = ""):
        """!
        @brief Создаёт окно.
        @param master Родительское окно или None для главного окна.
        @param title Заголовок окна.
        @param geometry Строка размера Tk, например "1100x820".
        """
        ## @brief Tk-окно (tk.Tk или tk.Toplevel).
        self.window = tk.Tk() if master is None else tk.Toplevel(master)
        if title:
            self.window.title(title)
        if geometry:
            self.window.geometry(geometry)

    # ---------------------------- жизненный цикл --------------------------
    def exists(self) -> bool:
        """!
        @brief Окно ещё открыто.
        @return True, если Tk-окно не уничтожено.
        """
        try:
            return bool(self.window.winfo_exists())
        except tk.TclError:
            return False

    def lift(self) -> None:
        """!
        @brief Поднять окно поверх остальных.
        """
        self.window.lift()

    def on_close(self, callback: Callable[[], None]) -> None:
        """!
        @brief Обработчик закрытия окна крестиком.
        @details callback вызывается до уничтожения окна; затем окно
        уничтожается.
        @param callback Функция без аргументов.
        """
        def handler():
            callback()
            self.window.destroy()
        self.window.protocol("WM_DELETE_WINDOW", handler)

    def after(self, ms: int, callback: Callable[[], None]) -> str:
        """!
        @brief Отложенный вызов в главном потоке Tk.
        @param ms Задержка, мс.
        @param callback Функция без аргументов.
        @return Идентификатор таймера Tk.
        """
        return self.window.after(ms, callback)

    def update_idletasks(self) -> None:
        """!
        @brief Обработать отложенные задачи Tk (перерисовка подписей).
        """
        self.window.update_idletasks()

    def mainloop(self) -> None:
        """!
        @brief Запуск цикла обработки событий Tk.
        """
        self.window.mainloop()

    # ---------------------------- виджеты ---------------------------------
    def make_bar(self, side=tk.TOP, padding=6, master: Optional[tk.Misc] = None) -> ttk.Frame:
        """!
        @brief Панель управления (ttk.Frame, растянутая по ширине).
        @param side Сторона упаковки.
        @param padding Внутренний отступ.
        @param master Родитель; по умолчанию само окно.
        @return Созданный фрейм.
        """
        bar = ttk.Frame(master or self.window, padding=padding)
        bar.pack(side=side, fill=tk.X)
        return bar

    @staticmethod
    def add_label(bar: tk.Misc, text: str = "", textvariable=None,
                  side=tk.LEFT, **pack) -> ttk.Label:
        """!
        @brief Подпись на панели.
        @param bar Панель.
        @param text Текст.
        @param textvariable Переменная Tk для изменяемого текста.
        @param side Сторона упаковки.
        @param pack Дополнительные параметры pack().
        @return Виджет.
        """
        kw = {"textvariable": textvariable} if textvariable is not None else {"text": text}
        lbl = ttk.Label(bar, **kw)
        lbl.pack(side=side, **pack)
        return lbl

    @staticmethod
    def add_button(bar: tk.Misc, text: str, command: Callable, side=tk.LEFT,
                   width: Optional[int] = None, **pack) -> ttk.Button:
        """!
        @brief Кнопка на панели.
        @param bar Панель.
        @param text Надпись.
        @param command Обработчик нажатия.
        @param side Сторона упаковки.
        @param width Ширина в символах (None — по тексту).
        @param pack Дополнительные параметры pack().
        @return Виджет.
        """
        kw = {"width": width} if width is not None else {}
        btn = ttk.Button(bar, text=text, command=command, **kw)
        btn.pack(side=side, **pack)
        return btn

    @staticmethod
    def add_combobox(bar: tk.Misc, variable: tk.Variable, width: int,
                     values: Sequence = (), on_select: Optional[Callable] = None,
                     side=tk.LEFT, **pack) -> ttk.Combobox:
        """!
        @brief Выпадающий список только для чтения.
        @param bar Панель.
        @param variable Переменная Tk со значением.
        @param width Ширина в символах.
        @param values Начальный список значений.
        @param on_select Обработчик выбора пункта (событие ComboboxSelected).
        @param side Сторона упаковки.
        @param pack Дополнительные параметры pack().
        @return Виджет.
        """
        kw = {"values": list(values)} if values else {}
        box = ttk.Combobox(bar, textvariable=variable, width=width, state="readonly", **kw)
        box.pack(side=side, **pack)
        if on_select is not None:
            box.bind("<<ComboboxSelected>>", on_select)
        return box

    @staticmethod
    def add_checkbutton(bar: tk.Misc, text: str, variable: tk.Variable,
                        command: Optional[Callable] = None, side=tk.LEFT,
                        **pack) -> ttk.Checkbutton:
        """!
        @brief Флажок.
        @param bar Панель.
        @param text Надпись.
        @param variable BooleanVar.
        @param command Обработчик переключения.
        @param side Сторона упаковки.
        @param pack Дополнительные параметры pack().
        @return Виджет.
        """
        kw = {"command": command} if command is not None else {}
        chk = ttk.Checkbutton(bar, text=text, variable=variable, **kw)
        chk.pack(side=side, **pack)
        return chk

    @staticmethod
    def add_spinbox(bar: tk.Misc, variable: tk.Variable, from_: int, to: int,
                    increment: int, width: int, side=tk.LEFT, **pack) -> ttk.Spinbox:
        """!
        @brief Числовое поле со стрелками.
        @param bar Панель.
        @param variable IntVar.
        @param from_ Минимум.
        @param to Максимум.
        @param increment Шаг стрелок.
        @param width Ширина в символах.
        @param side Сторона упаковки.
        @param pack Дополнительные параметры pack().
        @return Виджет.
        """
        sp = ttk.Spinbox(bar, from_=from_, to=to, increment=increment,
                         textvariable=variable, width=width)
        sp.pack(side=side, **pack)
        return sp

    @staticmethod
    def add_entry(bar: tk.Misc, variable: tk.Variable, width: int,
                  side=tk.LEFT, **pack) -> ttk.Entry:
        """!
        @brief Текстовое поле.
        @param bar Панель.
        @param variable StringVar.
        @param width Ширина в символах.
        @param side Сторона упаковки.
        @param pack Дополнительные параметры pack().
        @return Виджет.
        """
        e = ttk.Entry(bar, textvariable=variable, width=width)
        e.pack(side=side, **pack)
        return e

    def make_status(self, variable: tk.StringVar, padding=(8, 2)) -> ttk.Label:
        """!
        @brief Строка состояния внизу окна.
        @param variable Переменная с текстом.
        @param padding Отступы.
        @return Виджет.
        """
        lbl = ttk.Label(self.window, textvariable=variable, padding=padding)
        lbl.pack(side=tk.BOTTOM, fill=tk.X)
        return lbl

    def make_figure(self, figsize=(8, 6), dpi: int = 100,
                    master: Optional[tk.Misc] = None) -> FigurePanel:
        """!
        @brief Полотно matplotlib на всё оставшееся место окна.
        @param figsize Размер фигуры, дюймы.
        @param dpi Разрешение.
        @param master Родитель; по умолчанию само окно.
        @return FigurePanel.
        """
        return FigurePanel(master or self.window, figsize=figsize, dpi=dpi)


class Controller:
    """!
    @brief Базовый класс контроллеров: хранит модель и вид.
    """

    def __init__(self, model: Model, view: View):
        """!
        @brief Связывает модель и вид.
        @param model Модель.
        @param view Вид.
        """
        ## @brief Модель.
        self.model = model
        ## @brief Вид.
        self.view = view
        self._unsubscribers: List[Callable[[], None]] = []

    def listen(self, event: str, callback: Callable[..., None]) -> None:
        """!
        @brief Подписка на событие модели, снимаемая в detach().
        @param event Имя события.
        @param callback Обработчик.
        """
        self._unsubscribers.append(self.model.subscribe(event, callback))

    def detach(self) -> None:
        """!
        @brief Отписаться от всех событий модели (при закрытии окна).
        """
        for unsub in self._unsubscribers:
            unsub()
        self._unsubscribers.clear()
