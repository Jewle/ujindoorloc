# -*- mode: python ; coding: utf-8 -*-
"""!
@file UJIApp.spec
@brief Настройки PyInstaller: сборка UJIApp под Windows одной папкой (onedir).

@details Сборка: @code pyinstaller --noconfirm --clean UJIApp.spec @endcode
Результат — папка dist/UJIApp с тремя программами, которые делят одни и те
же библиотеки (поэтому третья программа почти не добавляет размера):
- UJIApp.exe — главное окно (без консоли);
- UJIApp_console.exe — то же с консолью: для `--cli` и чтобы видеть ошибки;
- FlowPresentation.exe — анимированная презентация потока данных.

Папку data с trainingData.csv и ValidationData.csv кладут рядом с exe;
в сборку данные не входят. Из пакета torch выбрасываются заголовки C++ и
статические библиотеки .lib: для запуска они не нужны, а весят больше
гигабайта.
"""

import os
import sys

from PyInstaller.utils.hooks import collect_submodules

## @brief Каталог с этим файлом (корень research_app).
ROOT = os.path.abspath(SPECPATH)

# collect_submodules импортирует пакеты, поэтому корень должен быть в sys.path.
sys.path.insert(0, ROOT)

## @brief Модули, которые грузятся динамически (сцены презентации через
## importlib) или только внутри функций.
HIDDEN = collect_submodules("ujiapp") + collect_submodules("flowdemo") + [
    "matplotlib.backends.backend_tkagg",
    "matplotlib.backends.backend_agg",
    # Значки панели инструментов matplotlib в Tk рисуются через Pillow;
    # без этих двух модулей окно падает с «PyImagingPhoto».
    "PIL.ImageTk",
    "PIL._tkinter_finder",
]
if not any(m.startswith("flowdemo.scenes_") for m in HIDDEN):
    raise SystemExit("Не нашлись модули flowdemo.scenes_*: презентация собралась бы пустой.")

## @brief Пакеты, которые программе не нужны, но могут подтянуться.
EXCLUDES = ["torchvision", "torchaudio", "tensorboard", "torch.utils.tensorboard",
            "IPython", "jupyter", "notebook", "pytest", "PyQt5", "PySide6"]

## @brief Окончания путей, которые не нужны для запуска (заголовки C++,
## статические библиотеки, отладочные символы).
DROP_SUFFIXES = (".lib", ".h", ".hpp", ".cuh", ".pdb", ".a")


def _keep(entry):
    """!
    @brief Решает, оставлять ли файл в сборке.
    @param entry Запись PyInstaller (путь в сборке, путь источника, тип).
    @return False для заголовков и статических библиотек torch.
    """
    dest = entry[0].replace("\\", "/").lower()
    if dest.endswith(DROP_SUFFIXES):
        return False
    if dest.startswith("torch/include/") or "/include/torch/" in dest:
        return False
    return True


def _analysis(script):
    """!
    @brief Анализ зависимостей одного скрипта.
    @param script Имя скрипта в корне research_app.
    @return Объект Analysis с отфильтрованными файлами.
    """
    a = Analysis(
        [os.path.join(ROOT, script)],
        pathex=[ROOT],
        binaries=[],
        datas=[],
        hiddenimports=HIDDEN,
        hookspath=[],
        runtime_hooks=[],
        excludes=EXCLUDES,
        noarchive=False,
    )
    a.datas = [e for e in a.datas if _keep(e)]
    a.binaries = [e for e in a.binaries if _keep(e)]
    return a


def _exe(a, pyz, name, console):
    """!
    @brief Одна программа .exe внутри общей папки.
    @param a Analysis скрипта.
    @param pyz Архив модулей Python.
    @param name Имя exe без расширения.
    @param console True — с окном консоли.
    @return Объект EXE.
    """
    return EXE(
        pyz,
        a.scripts,
        # UTF-8 для print(): иначе русский текст в перенаправленном выводе
        # (лог GitHub Actions, файл) падает с UnicodeEncodeError.
        [("X utf8_mode=1", None, "OPTION")],
        exclude_binaries=True,
        name=name,
        debug=False,
        strip=False,
        upx=False,
        console=console,
    )


a_main = _analysis("main.py")
pyz_main = PYZ(a_main.pure)
exe_gui = _exe(a_main, pyz_main, "UJIApp", console=False)
exe_con = _exe(a_main, pyz_main, "UJIApp_console", console=True)

a_flow = _analysis("flow_presentation.py")
pyz_flow = PYZ(a_flow.pure)
exe_flow = _exe(a_flow, pyz_flow, "FlowPresentation", console=False)

coll = COLLECT(
    exe_gui, exe_con, exe_flow,
    a_main.binaries, a_main.datas,
    a_flow.binaries, a_flow.datas,
    strip=False,
    upx=False,
    name="UJIApp",
)
