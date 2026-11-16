# -*- coding: utf-8 -*-
"""!
@file samples.py
@brief Реальные примеры данных для презентации.

@details Модуль загружает trainingData.csv и ValidationData.csv теми же
классами, что и программа (UjiDataLoader, UjiDataset), и прогоняет их
через настоящие функции ujiapp: выборку точек ViewerModel, построение
heatmap ClassHeatmapBuilder, эталон ClassPrototypeBuilder и исследование
ExperimentRunner. Поэтому все числа в сценах — те же, что увидит
пользователь в окнах программы (кроме замеров времени).

Если файлов нет, строится синтетический набор того же формата
(make_demo_frames), и в сценах это отмечается (ex.demo = True).

Результат исследования (самая долгая часть) кэшируется в файл рядом с
системной временной папкой; ключ — пути, размеры и даты изменения CSV.
"""

import os
import pickle
import tempfile
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib

from ujiapp import config
from ujiapp.controllers.detail_controller import DetailController
from ujiapp.data import RssiNormalizer, UjiDataLoader, UjiDataset
from ujiapp.heatmap import ClassHeatmapBuilder
from ujiapp.math_core import (ClassificationMetrics, FisherCriterion, PrototypeClassifier,
                              RssiMath, RssiStatistics, SvdSubspace)
from ujiapp.prototype import ClassPrototypeBuilder
from ujiapp.research import ExperimentConfig, ExperimentRunner, parse_int_list

## @brief Версия формата кэша (менять при изменении расчёта).
CACHE_VERSION = 4


class Examples:
    """!
    @brief Все примеры данных, которые используют сцены.

    @details Поля (заполняются в prepare()):

    <b>Общее</b>
    - demo — True, если данные синтетические (реальных CSV не нашлось);
    - train, val — UjiDataset обучающей и валидационной выборок;
    - train_file, val_file — имена файлов для подписей;
    - n_train, n_val, n_wap — число строк и WAP;
    - header — все имена столбцов CSV; meta_names — столбцы, кроме WAP;
    - buildings — список зданий; classes — пары (здание, этаж) по порядку;
    - class_labels — метки классов здание*10+этаж в том же порядке;
    - class_counts, val_counts — число точек каждого класса (train / val).

    <b>Запуск и карта точек</b> (класс b0, f0 — первый, как при запуске)
    - b0, f0, floors_b0 (этажи здания b0), spaces0 (SPACEID этажа);
    - floor_idx — номера строк этажа (UjiDataset.floor_indices);
    - shown — номера показанных строк: ровно та выборка, что рисует
      программа при запуске (ViewerModel с зерном 42, первый вызов);
    - shown_x, shown_y — координаты (м); shown_counts — обнаружено WAP;
    - title0, info0 — заголовок карты и строка информации главного окна;
    - points_limit — лимит точек (config.POINTS_PER_VIEW).

    <b>Точка P</b> (по ней «кликают» в сценах)
    - p_pos — её номер в shown (это event.ind[0] при клике);
    - p_row — номер строки датасета; p_raw — 520 значений RSSI (int);
    - p_count — сколько WAP обнаружено; p_det — номера обнаруженных WAP по
      убыванию RSSI (RssiMath.detected_order); p_items — [(имя WAP, RSSI)];
    - p_meta — [(поле, значение)] как в окне вектора RSSI;
    - p_win — 8 подряд идущих номеров WAP вокруг сильного сигнала P
      (в окне есть и «100», и настоящие значения);
    - p_unit — P после to_unit_range; p_energy — после normalize_energy;
      p_unit_norm — длина p_unit; p_space, p_relpos — SPACEID и
      RELATIVEPOSITION точки P.

    <b>Heatmap класса (b0, f0)</b>
    - hm_title — «Класс 1/13: здание 0, этаж 0»;
    - hm — ClassHeatmapData (по умолчанию: только видимые WAP, сортировка
      по среднему); hm_n_rows, hm_n_cols;
    - hm_rgba — та же тепловая карта картинкой (RGBA);
    - hm_variants — {(only_seen, sort_mode): (ClassHeatmapData, rgba)} для
      (True,'mean'), (False,'mean'), (True,'freq'), (True,'index');
    - hm_groups — [(SPACEID, начало, конец)] — полосы строк по помещениям;
    - малый блок для анимации (6 строк x 7 WAP):
      hm_demo_rows_orig — строки в порядке этажа (как пришли),
      hm_demo_rows_sorted — те же строки после row_order,
      hm_demo_space, hm_demo_relpos — SPACEID и RELATIVEPOSITION по
      hm_demo_rows_orig; hm_demo_cols — 7 номеров WAP по возрастанию;
      hm_demo_raw — 6 x 7 сырых значений (строки как в hm_demo_rows_orig);
      hm_demo_freq, hm_demo_mean — доля обнаружений и средний RSSI этих
      WAP по всему классу; hm_demo_order — порядок этих 7 столбцов после
      сортировки по среднему (column_order);
    - hover — пример наведения: dict(row, col, df_idx, space, relpos, wap,
      value, status) — status ровно как в строке состояния окна;
    - next_bf, next_title, next_n, next_rgba — следующий класс (кнопка ▶).

    <b>Эталон класса (b0, f0)</b>
    - proto — ClassPrototype (energy), proto_unit — ClassPrototype (unit);
    - proto_nonzero, proto_norm, proto_title (как заголовок графика);
    - proto_top — 5 WAP с наибольшим значением эталона.

    <b>Исследование</b>
    - report — ExperimentReport настоящего прогона (повторов замера 1);
      log_lines — строки отчёта; cfg — ExperimentConfig;
    - ranks_text, m_text — тексты полей окна по умолчанию;
      ranks_parsed, m_parsed — результат parse_int_list;
    - ytr, yva — метки; label_examples — [(строка, здание, этаж, метка)];
    - classes_lab — метки классов (np.unique(ytr));
    - fisher — критерий Фишера всех WAP; fisher_nonzero — сколько > 0;
      fisher_rank — номера WAP по убыванию; fisher_top — [(j, F)] 10 лучших;
    - fisher_best, fisher_weak — dict(j, name, F, between, within, mu,
      class_mu (по classes_lab), n_c) для сильного и слабого WAP;
    - demo_m — M для примеров; demo_cols — выбранные WAP (select_columns);
      best_by_m — {M: GridResult}; demo_r — лучший r при demo_m;
      full — лучший результат на полной матрице;
    - svd_label, svd_n — класс для примера SVD и его размер;
      svd_s — первые сингулярные числа; svd_share — доля «энергии» первых
      r_k компонент (svd_share[k] для r = k+1);
    - v_row — пример валидационного отпечатка (распознан верно);
      v_raw, v_true, v_count, v_unit, v_sel (demo_m значений),
      v_z (после normalize_rows), v_energy (13 энергий проекций при
      demo_r), v_pred; v_dot, v_cos — скалярные произведения и косинусы
      с эталонами, v_dot_pred, v_cos_pred;
    - proto_norms — длины 13 эталонов исследования;
    - mac_demo, mac_full — умножений на один отпечаток (online_mac).
    """

    def __repr__(self) -> str:
        """!
        @brief Короткое описание для отладки.
        @return Строка.
        """
        return f"<Examples demo={getattr(self, 'demo', None)} n_train={getattr(self, 'n_train', None)}>"


# ----------------------------------------------------------------------------
# Синтетические данные (если реальных нет)
# ----------------------------------------------------------------------------

def make_demo_frames(seed: int = 7, n_train: int = 5200,
                     n_val: int = 600) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """!
    @brief Синтетический набор в формате UJIndoorLoc.
    @details 3 здания (4, 4 и 5 этажей — 13 классов), 520 WAP с
    координатами, комнаты SPACEID на каждом этаже, RELATIVEPOSITION 1/2.
    Сигнал затухает с расстоянием и числом этажей; в одной точке видно
    примерно 15–35 WAP, остальные — 100 («не обнаружен»), как в настоящих
    данных. В валидации SPACEID, RELATIVEPOSITION и USERID равны 0.
    @param seed Зерно генератора.
    @param n_train Строк обучающей выборки.
    @param n_val Строк валидации.
    @return (train, val) — таблицы pandas.
    """
    rng = np.random.default_rng(seed)
    nw = 520
    floors = {0: 4, 1: 4, 2: 5}
    origin = {0: (-7660.0, 4864960.0), 1: (-7500.0, 4864880.0), 2: (-7380.0, 4864790.0)}
    size = {0: (90.0, 60.0), 1: (100.0, 70.0), 2: (120.0, 90.0)}
    wb = rng.integers(0, 3, nw)
    wf = np.array([rng.integers(0, floors[b]) for b in wb])
    wx = np.array([origin[b][0] + rng.uniform(0, size[b][0]) for b in wb])
    wy = np.array([origin[b][1] + rng.uniform(0, size[b][1]) for b in wb])
    never = rng.random(nw) < 0.07
    rooms: Dict[Tuple[int, int], List[Tuple[int, float, float]]] = {}
    for b, nf in floors.items():
        for f in range(nf):
            k = int(rng.integers(14, 30))
            ids = np.sort(rng.choice(np.arange(101, 260), size=k, replace=False))
            rooms[(b, f)] = [(int(i), origin[b][0] + rng.uniform(4, size[b][0] - 4),
                              origin[b][1] + rng.uniform(4, size[b][1] - 4)) for i in ids]
    cols = [f"WAP{i:03d}" for i in range(1, nw + 1)] + [
        "LONGITUDE", "LATITUDE", "FLOOR", "BUILDINGID", "SPACEID", "RELATIVEPOSITION",
        "USERID", "PHONEID", "TIMESTAMP"]

    def make(n: int, train: bool) -> pd.DataFrame:
        rows = []
        for _ in range(n):
            b = int(rng.integers(0, 3))
            f = int(rng.integers(0, floors[b]))
            sp, cx, cy = rooms[(b, f)][int(rng.integers(0, len(rooms[(b, f)])))]
            rel = int(rng.integers(1, 3))
            x = cx + rng.normal(0, 1.5) + (3.0 if rel == 2 else 0.0)
            y = cy + rng.normal(0, 1.5)
            if not train:
                x += rng.normal(0, 3.0)
                y += rng.normal(0, 3.0)
            d = np.hypot(wx - x, wy - y)
            sig = -30.0 - 40.0 * np.log10(1.0 + d) - 9.0 * np.abs(wf - f) + rng.normal(0, 3.5, nw)
            det = (wb == b) & (sig > -95.0) & (rng.random(nw) < 0.8)
            if train:
                det &= ~never
            r = np.where(det, np.clip(np.round(sig), -104, -30), 100).astype(int)
            meta = [round(float(x), 4), round(float(y), 4), f, b,
                    sp if train else 0, rel if train else 0,
                    int(rng.integers(1, 19)) if train else 0, int(rng.integers(1, 25)),
                    1371700000 + int(rng.integers(0, 1_000_000))]
            rows.append(list(r) + meta)
        return pd.DataFrame(rows, columns=cols)

    return make(n_train, True), make(n_val, False)


# ----------------------------------------------------------------------------
# Вспомогательное
# ----------------------------------------------------------------------------

def heat_rgba(mat: np.ma.MaskedArray, cmap: str = config.HEAT_CMAP,
              rng: Tuple[int, int] = config.HEAT_RSSI_RANGE, bad: str = "#e6e6e6") -> np.ndarray:
    """!
    @brief Тепловая карта как картинка RGBA — те же цвета, что в окне heatmap.
    @param mat Матрица RSSI с маской «не обнаружен».
    @param cmap Палитра.
    @param rng Диапазон шкалы, дБм.
    @param bad Цвет «не обнаружен».
    @return Массив (строки x столбцы x 4).
    """
    cm = matplotlib.colormaps[cmap].copy()
    cm.set_bad(bad)
    norm = matplotlib.colors.Normalize(vmin=rng[0], vmax=rng[1])
    return cm(norm(mat))


def _file_key(path: Optional[str]) -> Tuple:
    """!
    @brief Ключ файла для кэша: путь, размер, время изменения.
    @param path Путь или None.
    @return Кортеж.
    """
    if not path or not os.path.isfile(path):
        return (path,)
    st = os.stat(path)
    return (os.path.abspath(path), st.st_size, int(st.st_mtime))


def _cache_path() -> str:
    """!
    @brief Путь файла кэша результата исследования.
    @return Путь.
    """
    return os.path.join(tempfile.gettempdir(), "ujiapp_flowdemo_cache.pkl")


def run_research(train: UjiDataset, val: UjiDataset, demo: bool,
                 progress: Callable[[str], None]):
    """!
    @brief Настоящий прогон ExperimentRunner (с кэшем на диске).
    @param train Обучающая выборка.
    @param val Валидация.
    @param demo Синтетические ли данные (их не кэшируем).
    @param progress Сообщения о ходе работы.
    @return (ExperimentConfig, ExperimentReport).
    """
    # Параллельное распознавание (CPU/GPU) в презентацию не входит.
    cfg = ExperimentConfig(timing_repeats=1, parallel=False)
    key = (CACHE_VERSION, _file_key(train.path), _file_key(val.path), tuple(cfg.m_grid),
           tuple(cfg.ranks))
    path = _cache_path()
    if not demo and os.path.isfile(path):
        try:
            with open(path, "rb") as f:
                saved_key, report = pickle.load(f)
            if saved_key == key:
                progress("Результат исследования взят из кэша")
                return cfg, report
        except Exception:
            pass
    lines: List[str] = []

    def log(line: str) -> None:
        lines.append(line)
        s = line.strip()
        if s.startswith("M ="):
            progress("Исследование: " + s[:60])

    progress("Исследование: критерий Фишера и SVD по всем M и r…")
    report = ExperimentRunner(train, val, cfg, log=log).run()
    if not demo:
        try:
            with open(path, "wb") as f:
                pickle.dump((key, report), f)
        except Exception:
            pass
    return cfg, report


def _pick_point(ds: UjiDataset, shown: np.ndarray, counts: np.ndarray) -> int:
    """!
    @brief Выбирает «типичную» точку P среди показанных (около медианы по числу WAP).
    @param ds Датасет.
    @param shown Показанные строки.
    @param counts Число обнаруженных WAP по ним.
    @return Позиция в shown.
    """
    med = float(np.median(counts))
    ok = np.where(counts >= max(6, med * 0.8))[0]
    if ok.size == 0:
        ok = np.arange(shown.size)
    return int(ok[np.argmin(np.abs(counts[ok] - med) + 0.001 * ok)])


def _wap_window(raw: np.ndarray, nd: int, width: int = 8) -> List[int]:
    """!
    @brief Окно из width соседних WAP, где есть и «100», и настоящие значения.
    @param raw Вектор RSSI.
    @param nd Значение «не обнаружен».
    @param width Ширина окна.
    @return Номера WAP.
    """
    det = raw != nd
    best, best_score = 0, -1e9
    for s in range(0, raw.size - width + 1):
        k = int(det[s:s + width].sum())
        if k == 0 or k == width:
            continue
        strongest = float(raw[s:s + width][det[s:s + width]].max())
        score = -abs(k - 3) * 10 + strongest / 10.0
        if score > best_score:
            best, best_score = s, score
    return list(range(best, best + width))


def _fisher_stats(xs: np.ndarray, y: np.ndarray, classes: np.ndarray, j: int,
                  scores: np.ndarray, names: Sequence[str]) -> Dict:
    """!
    @brief Разбор критерия Фишера для одного WAP (числитель, знаменатель, средние).
    @param xs Матрица в [0, 1] (обучающая).
    @param y Метки.
    @param classes Метки классов по порядку.
    @param j Номер WAP.
    @param scores Критерий всех WAP.
    @param names Имена WAP.
    @return Словарь.
    """
    col = xs[:, j]
    mu = float(col.mean())
    class_mu, n_c = [], []
    between = within = 0.0
    for c in classes:
        v = col[y == c]
        m = float(v.mean()) if v.size else 0.0
        class_mu.append(m)
        n_c.append(int(v.size))
        between += v.size * (m - mu) ** 2
        within += float(((v - m) ** 2).sum())
    return dict(j=int(j), name=names[j], F=float(scores[j]), between=float(between),
                within=float(within), mu=mu, class_mu=class_mu, n_c=n_c)


# ----------------------------------------------------------------------------
# Главная функция
# ----------------------------------------------------------------------------

def prepare(train_path: str = config.CSV_PATH, val_path: str = config.VAL_CSV_PATH,
            force_demo: bool = False,
            progress: Callable[[str], None] = lambda s: None) -> Examples:
    """!
    @brief Загружает данные и считает все примеры для сцен.
    @param train_path Путь к trainingData.csv.
    @param val_path Путь к ValidationData.csv.
    @param force_demo Использовать синтетические данные даже при наличии файлов.
    @param progress Функция для сообщений о ходе подготовки.
    @return Examples.
    """
    ex = Examples()
    app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        base_dirs = [os.getcwd(), app_dir]
    except OSError:                       # текущая папка могла исчезнуть
        base_dirs = [app_dir]
    loader = UjiDataLoader(base_dirs)
    demo = force_demo
    train = val = None
    if not demo:
        try:
            progress(f"Читаю {train_path}…")
            train = loader.load(train_path)
            progress(f"Читаю {val_path}…")
            val = loader.load(val_path)
        except FileNotFoundError:
            demo = True
    if demo:
        progress("Реальных файлов нет — строю синтетические данные того же формата…")
        df_tr, df_va = make_demo_frames()
        train = UjiDataset(df_tr, "демо/trainingData.csv")
        val = UjiDataset(df_va, "демо/ValidationData.csv")
    ex.demo = demo
    ex.train, ex.val = train, val
    ex.train_file = os.path.basename(train.path) or "trainingData.csv"
    ex.val_file = os.path.basename(val.path) or "ValidationData.csv"
    ex.n_train, ex.n_val, ex.n_wap = len(train), len(val), len(train.wap_cols)
    ex.header = list(train.df.columns)
    ex.meta_names = [c for c in ex.header if c not in train.wap_cols]
    ex.buildings = train.buildings()
    ex.classes = train.classes()
    ex.class_labels = [b * 10 + f for b, f in ex.classes]
    ex.class_counts = [int(train.floor_indices(b, f).size) for b, f in ex.classes]
    ex.val_counts = [int(val.floor_indices(b, f).size) for b, f in ex.classes]

    _viewer_part(ex)
    _heatmap_part(ex)
    _prototype_part(ex)
    cfg, report = run_research(train, val, demo, progress)
    progress("Готовлю примеры исследования…")
    _research_part(ex, cfg, report)
    progress("Готово")
    return ex


def _viewer_part(ex: Examples) -> None:
    """!
    @brief Примеры главного окна: первая выборка точек и точка P.
    @param ex Examples (дополняется).
    """
    from ujiapp.models import ViewerModel
    ds = ex.train
    vm = ViewerModel(ds)
    ex.b0, ex.f0 = ex.classes[0]
    ex.floors_b0 = ds.floors_of(ex.b0)
    ex.spaces0 = ds.spaces_of(ex.b0, ex.f0)
    vm.select(ex.b0, ex.f0, None)
    ex.floor_idx = vm.floor_subset()
    ex.points_limit = config.POINTS_PER_VIEW
    ex.shown = vm.sample_points(ex.floor_idx, config.POINTS_PER_VIEW, vm.room_subset())
    ex.shown_x, ex.shown_y = ds.coords(ex.shown)
    ex.shown_counts = RssiMath.detected_counts(ds.df.loc[ex.shown, ds.wap_cols].to_numpy(),
                                               config.NOT_DETECTED)
    ex.title0 = f"Здание {ex.b0}, этаж {ex.f0}"
    ex.info0 = " | ".join([f"Этаж: {ex.floor_idx.size} точек", f"показано: {ex.shown.size}",
                           "клик -> вектор RSSI, «Heatmap класса» -> RSSI по WAP"])
    ex.p_pos = _pick_point(ds, ex.shown, ex.shown_counts)
    ex.p_row = int(ex.shown[ex.p_pos])
    row = ds.row(ex.p_row)
    ex.p_raw = row[ds.wap_cols].to_numpy(dtype=np.int64)
    ex.p_count = int((ex.p_raw != config.NOT_DETECTED).sum())
    ex.p_det = [int(j) for j in RssiMath.detected_order(ex.p_raw, config.NOT_DETECTED, False)]
    ex.p_items = [(ds.wap_cols[j], int(ex.p_raw[j])) for j in ex.p_det]
    ex.p_meta = DetailController.meta_of(ds, row)
    ex.p_win = _wap_window(ex.p_raw, config.NOT_DETECTED)
    norm = RssiNormalizer()
    ex.p_unit = norm.unit(ex.p_raw[None, :].astype(float))[0]
    ex.p_energy = norm.full(ex.p_raw[None, :].astype(float))[0]
    ex.p_unit_norm = float(np.linalg.norm(ex.p_unit))
    ex.p_space = int(row[ds.cols.space]) if ds.cols.space else None
    ex.p_relpos = int(row[ds.cols.relpos]) if ds.cols.relpos else None


def _heatmap_part(ex: Examples) -> None:
    """!
    @brief Примеры окна heatmap: данные, картинки, малый блок и наведение.
    @param ex Examples (дополняется).
    """
    from ujiapp.models import ViewerModel
    ds = ex.train
    b = ClassHeatmapBuilder(ds)
    vm = ViewerModel(ds)
    ex.hm_title = vm.class_title(ex.b0, ex.f0)
    ex.hm_variants = {}
    for only_seen, mode in ((True, "mean"), (False, "mean"), (True, "freq"), (True, "index")):
        d = b.build(ex.floor_idx, only_seen, mode)
        ex.hm_variants[(only_seen, mode)] = (d, heat_rgba(d.mat))
    ex.hm, ex.hm_rgba = ex.hm_variants[(True, "mean")]
    ex.hm_n_rows, ex.hm_n_cols = int(ex.hm.rows.size), int(ex.hm.cols.size)
    groups = []
    if ds.cols.space is not None:
        g = ds.column_values(ex.hm.rows, ds.cols.space)
        starts, ends = RssiStatistics.group_runs(g)
        groups = [(int(g[a]), int(a), int(e)) for a, e in zip(starts, ends)]
    ex.hm_groups = groups

    # малый блок 6 x 7: по 2 строки из трёх помещений, 7 WAP разной «силы»
    rows_sorted = ex.hm.rows
    pick: List[int] = []
    if groups:
        sizes = sorted(groups, key=lambda g: -(g[2] - g[1]))
        chosen = sorted(sizes[:3], key=lambda g: g[1])
        for _sp, a, e in chosen:
            pick.extend(int(r) for r in rows_sorted[a:min(e, a + 2)])
    for r in rows_sorted:
        if len(pick) >= 6:
            break
        if int(r) not in pick:
            pick.append(int(r))
    pick = pick[:6]
    sorted_pos = {int(r): k for k, r in enumerate(rows_sorted)}
    ex.hm_demo_rows_sorted = sorted(pick, key=lambda r: sorted_pos[r])
    ex.hm_demo_rows_orig = sorted(pick)                         # floor_idx идёт по возрастанию
    vals = ds.rssi(np.array(ex.hm_demo_rows_orig))
    det = vals != config.NOT_DETECTED
    seen_here = np.where(det.any(axis=0))[0]
    cls_vals = ds.rssi(ex.floor_idx)
    cls_det = RssiMath.detected_mask(cls_vals, config.NOT_DETECTED)
    freq_all = RssiStatistics.detection_frequency(cls_det)
    mean_all = RssiStatistics.mean_detected(cls_vals, cls_det)
    cand = seen_here[np.argsort(-mean_all[seen_here])]
    cols: List[int] = []
    for q in (0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0):
        j = int(cand[min(len(cand) - 1, int(round(q * (len(cand) - 1))))])
        if j not in cols:
            cols.append(j)
    for j in cand:
        if len(cols) >= 7:
            break
        if int(j) not in cols:
            cols.append(int(j))
    ex.hm_demo_cols = sorted(cols)[:7]
    cidx = np.array(ex.hm_demo_cols)
    ex.hm_demo_raw = vals[:, cidx].astype(int)
    ex.hm_demo_freq = freq_all[cidx]
    ex.hm_demo_mean = mean_all[cidx]
    ex.hm_demo_order = [int(k) for k in RssiStatistics.column_order(ex.hm_demo_mean,
                                                                     ex.hm_demo_freq, "mean")]
    if ds.cols.space is not None:
        ex.hm_demo_space = [int(v) for v in ds.column_values(np.array(ex.hm_demo_rows_orig),
                                                             ds.cols.space)]
    else:
        ex.hm_demo_space = [0] * len(ex.hm_demo_rows_orig)
    if ds.cols.relpos is not None:
        ex.hm_demo_relpos = [int(v) for v in ds.column_values(np.array(ex.hm_demo_rows_orig),
                                                              ds.cols.relpos)]
    else:
        ex.hm_demo_relpos = [0] * len(ex.hm_demo_rows_orig)

    # пример наведения: первая обнаруженная ячейка в средней строке
    r = ex.hm_n_rows // 2
    rowmask = ~np.ma.getmaskarray(ex.hm.mat[r])
    c = int(np.where(rowmask)[0][min(2, int(rowmask.sum()) - 1)]) if rowmask.any() else 0
    df_idx = int(ex.hm.rows[r])
    val = ex.hm.mat[r, c]
    rssi = "не обнаружен" if np.ma.is_masked(val) else f"{int(val)} дБм"
    parts = [f"точка #{df_idx}"]
    space = relpos = None
    if ds.cols.space is not None:
        space = int(ds.value(df_idx, ds.cols.space))
        parts.append(f"SpaceID {space}")
    if ds.cols.relpos is not None:
        relpos = int(ds.value(df_idx, ds.cols.relpos))
        parts.append(config.RELPOS_SHORT.get(relpos, f"relpos {relpos}"))
    wap = ds.wap_cols[int(ex.hm.cols[c])]
    parts.append(f"{wap}: {rssi}")
    ex.hover = dict(row=r, col=c, df_idx=df_idx, space=space, relpos=relpos, wap=wap,
                    value=None if np.ma.is_masked(val) else int(val), status=" | ".join(parts))

    vm.select(ex.b0, ex.f0, None)
    ex.next_bf = vm.neighbour_class(+1)
    ex.next_title = vm.class_title(*ex.next_bf)
    nidx = ds.floor_indices(*ex.next_bf)
    ex.next_n = int(nidx.size)
    ex.next_rgba = heat_rgba(b.build(nidx).mat)


def _prototype_part(ex: Examples) -> None:
    """!
    @brief Примеры окна эталона класса.
    @param ex Examples (дополняется).
    """
    from ujiapp.models import ViewerModel
    ds = ex.train
    pb = ClassPrototypeBuilder(ds)
    ex.proto = pb.build(ex.floor_idx, "energy")
    ex.proto_unit = pb.build(ex.floor_idx, "unit")
    v = ex.proto.vector
    ex.proto_nonzero = int((v > 0).sum())
    ex.proto_norm = float(np.linalg.norm(v))
    title = ViewerModel(ds).class_title(ex.b0, ex.f0)
    ex.proto_title = (f"Эталон. {title}: усреднено {ex.proto.count} векторов, "
                      f"ненулевых WAP {ex.proto_nonzero}, ||эталон|| = {ex.proto_norm:.3f}")
    ex.proto_top = [int(j) for j in np.argsort(-v)[:5]]


def _research_part(ex: Examples, cfg: ExperimentConfig, report) -> None:
    """!
    @brief Примеры исследования: Фишер, отбор WAP, SVD, распознавание, эталоны.
    @param ex Examples (дополняется).
    @param cfg Параметры прогона.
    @param report ExperimentReport.
    """
    ds, val = ex.train, ex.val
    norm = RssiNormalizer()
    ex.cfg = cfg
    ex.report = report
    ex.log_lines = list(report.log_lines)
    ex.ranks_text = ", ".join(str(r) for r in config.RANKS)
    ex.m_text = ", ".join(str(m) for m in config.M_GRID)
    ex.ranks_parsed = parse_int_list(ex.ranks_text)
    ex.m_parsed = parse_int_list(ex.m_text)
    ex.ytr = ds.labels()
    ex.yva = val.labels()
    ex.classes_lab = np.unique(ex.ytr)
    ex.label_examples = []
    for b, f in (ex.classes[0], ex.classes[len(ex.classes) // 2], ex.classes[-1]):
        r = int(ds.floor_indices(b, f)[0])
        ex.label_examples.append((r, b, f, b * 10 + f))

    sel = report.selection
    ex.fisher = sel.scores
    ex.fisher_nonzero = int(np.sum(sel.scores > 0))
    ex.fisher_rank = [int(j) for j in np.argsort(sel.scores)[::-1]]
    ex.fisher_top = [(j, float(sel.scores[j])) for j in ex.fisher_rank[:10]]
    xtr = norm.unit(ds.wap_matrix())
    names = ds.wap_cols
    ex.fisher_best = _fisher_stats(xtr, ex.ytr, ex.classes_lab, ex.fisher_rank[0], sel.scores, names)
    pos = [j for j in ex.fisher_rank if sel.scores[j] > 0]
    weak = pos[int(len(pos) * 0.75)] if pos else ex.fisher_rank[-1]
    ex.fisher_weak = _fisher_stats(xtr, ex.ytr, ex.classes_lab, weak, sel.scores, names)

    ex.best_by_m = sel.best_by_m
    reduced = [m for m in sel.m_grid if m != sel.n_features]
    ex.demo_m = 32 if 32 in sel.best_by_m else (reduced[len(reduced) // 3] if reduced
                                                else sel.n_features)
    ex.demo_cols = sel.columns_by_m[ex.demo_m]
    ex.demo_r = int(sel.best_by_m[ex.demo_m].r)
    ex.full = sel.full

    # SVD одного класса при demo_m
    xsel = norm.normalize_rows(xtr[:, ex.demo_cols])
    lab0 = ex.class_labels[0]
    xc = xsel[ex.ytr == lab0]
    ex.svd_label, ex.svd_n = int(lab0), int(xc.shape[0])
    s_all = np.linalg.svd(xc, compute_uv=False)
    ex.svd_s = [float(v) for v in s_all[:10]]
    e = s_all ** 2
    ex.svd_share = [float(v) for v in np.cumsum(e)[:30] / e.sum()]
    sub = SvdSubspace.fit(xc, max(cfg.ranks))
    ex.svd_basis_shape = tuple(sub.basis.shape)

    # пример валидационного отпечатка
    xva_raw = val.wap_matrix()
    xva = norm.unit(xva_raw)
    zva = norm.normalize_rows(xva[:, ex.demo_cols])
    subspaces = {int(c): SvdSubspace.fit(xsel[ex.ytr == c], max(cfg.ranks))
                 for c in ex.classes_lab}
    energies = np.column_stack([subspaces[int(c)].projection_energy(zva, ex.demo_r)
                                for c in ex.classes_lab])
    pred = ex.classes_lab[energies.argmax(axis=1)]
    pc = PrototypeClassifier(normalize=False).fit(norm.full(ds.wap_matrix()), ex.ytr)
    xfull = norm.full(xva_raw)
    dot = pc.scores(xfull)
    dot_pred = pc.predict(xfull)
    counts = RssiMath.detected_counts(xva_raw, config.NOT_DETECTED)
    med = float(np.median(counts))
    good = np.where((pred == ex.yva) & (dot_pred == ex.yva) & (counts >= 6))[0]
    if good.size == 0:
        good = np.where(pred == ex.yva)[0]
    if good.size == 0:
        good = np.arange(len(ex.yva))
    srt = np.sort(energies, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    k = good[np.argsort(np.abs(counts[good] - med) - 0.5 * margin[good] / (margin.max() + 1e-12))[0]]
    ex.v_row = int(k)
    ex.v_raw = xva_raw[k].astype(int)
    ex.v_true = int(ex.yva[k])
    ex.v_count = int(counts[k])
    ex.v_unit = xva[k]
    ex.v_sel = xva[k, ex.demo_cols]
    ex.v_z = zva[k]
    ex.v_energy = [float(v) for v in energies[k]]
    ex.v_pred = int(pred[k])
    ex.v_dot = [float(v) for v in dot[k]]
    ex.v_dot_pred = int(dot_pred[k])
    pcn = PrototypeClassifier(normalize=True).fit(norm.full(ds.wap_matrix()), ex.ytr)
    cos = pcn.scores(xfull[k:k + 1])[0]
    ex.v_cos = [float(v) for v in cos]
    ex.v_cos_pred = int(pcn.classes[int(np.argmax(cos))])
    ex.proto_norms = ([float(v) for v in np.linalg.norm(report.prototypes.prototypes, axis=1)]
                      if report.prototypes is not None else [])
    n_cls = len(ex.classes_lab)
    ex.mac_demo = ClassificationMetrics.online_mac(ex.demo_m, ex.demo_r, n_cls)
    ex.mac_full = ClassificationMetrics.online_mac(sel.n_features, int(ex.full.r), n_cls)
    ex.fisher_eps = FisherCriterion.EPS
