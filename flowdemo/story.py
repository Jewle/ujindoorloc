# -*- coding: utf-8 -*-
"""!
@file story.py
@brief Порядок сцен презентации и сборка списка сцен.

@details Каждый модуль сцен (scenes_*.py) объявляет список SCENES —
классы сцен по порядку. Здесь модули перечислены в порядке показа. Если
модуль не импортируется или сцена падает при построении, вместо неё
показывается сцена с текстом ошибки — остальная презентация работает.
"""

import importlib
import traceback
from typing import List, Optional, Sequence, Type

from .engine import Box, Scene, Text, W

## @brief Модули сцен в порядке показа.
MODULES = [
    "scenes_intro",       # карта программы
    "scenes_start",       # часть 1: запуск, загрузка, карта точек, клик по точке
    "scenes_heatmap",     # часть 2: heatmap класса, наведение, сортировка, ◀ ▶
    "scenes_research1",   # часть 3: эталон класса, окно исследования, нормировка, Фишер
    "scenes_research2",   # часть 4: SVD, распознавание, итоги, эталоны, графики
    "scenes_outro",       # итоговая карта
]


def _error_scene(title: str, message: str) -> Type[Scene]:
    """!
    @brief Класс сцены-заглушки с текстом ошибки.
    @param title Заголовок.
    @param message Текст ошибки.
    @return Класс сцены.
    """
    class ErrorScene(Scene):
        """!
        @brief Сцена-заглушка: показывает, что сцена не построилась.
        """
        chapter = "Ошибка"

        def build(self) -> None:
            """!
            @brief Выводит текст ошибки.
            """
            self.add(Box(W / 2, 5.2, 12, 1.0, "Сцена не построилась", kind="math", size=16)).show(0.2)
            self.add(Text(W / 2, 3.6, message[-600:], size=10, mono=True)).show(0.4)
            self.duration = 4.0

    ErrorScene.title = title
    return ErrorScene


def scene_classes(modules: Optional[Sequence[str]] = None) -> List[Type[Scene]]:
    """!
    @brief Классы сцен из модулей по порядку.
    @param modules Имена модулей (None — все из MODULES).
    @return Список классов.
    """
    out: List[Type[Scene]] = []
    for name in (modules or MODULES):
        try:
            mod = importlib.import_module(f"{__package__}.{name}")
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.endswith(name):
                continue                       # модуль ещё не написан — пропустить
            out.append(_error_scene(name, traceback.format_exc()))
            continue
        except Exception:
            out.append(_error_scene(name, traceback.format_exc()))
            continue
        out.extend(getattr(mod, "SCENES", []))
    return out


def build_scenes(ex, only: Optional[Sequence[int]] = None,
                 modules: Optional[Sequence[str]] = None) -> List[Scene]:
    """!
    @brief Строит сцены по примерам данных.
    @param ex Examples.
    @param only Номера сцен (с 0), которые нужно построить по-настоящему;
           остальные заменяются короткими заглушками (для быстрой проверки).
    @param modules Имена модулей сцен (None — все).
    @return Список сцен.
    """
    classes = scene_classes(modules)
    count = len(classes)
    scenes: List[Scene] = []
    for i, cls in enumerate(classes):
        if only is not None and i not in only:
            scenes.append(_Stub(ex, i, count, cls))
            continue
        try:
            scenes.append(cls(ex, i, count))
        except Exception:
            err = _error_scene(getattr(cls, "title", cls.__name__), traceback.format_exc())
            scenes.append(err(ex, i, count))
    return scenes


class _Stub(Scene):
    """!
    @brief Пустая короткая сцена вместо непостроенной (режим проверки одной сцены).
    """

    def __init__(self, ex, index: int, count: int, cls):
        """!
        @brief Создаёт заглушку с заголовком настоящей сцены.
        @param ex Examples.
        @param index Номер.
        @param count Всего сцен.
        @param cls Класс настоящей сцены.
        """
        self.title = getattr(cls, "title", cls.__name__)
        self.chapter = getattr(cls, "chapter", "")
        super().__init__(ex, index, count)

    def build(self) -> None:
        """!
        @brief Ничего не строит.
        """
        self.duration = 1.0
