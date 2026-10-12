# -*- coding: utf-8 -*-
"""!
@file prototype.py
@brief Библиотека эталонов классов: расчёт эталона и его график по 520 WAP.

@details Эталон класса (здание, этаж) — среднее арифметическое
нормированных векторов RSSI всех его точек (сумма векторов, делённая на их
количество; формула — math_core.PrototypeClassifier.class_mean).
- ClassPrototypeBuilder — считает эталон для набора строк датасета в
  выбранной нормировке;
- ClassPrototypePlotter — рисует эталон: по X все 520 WAP, по Y
  нормированный RSSI.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from matplotlib.figure import Figure

from .data import RssiNormalizer, UjiDataset
from .math_core import PrototypeClassifier

## @brief Нормировки эталона: ключ -> подпись в интерфейсе.
NORM_LABELS = {
    "energy": "[0, 1] и длина вектора 1 (как в исследовании)",
    "unit": "[0, 1] без нормирования длины",
}


@dataclass
class ClassPrototype:
    """!
    @brief Эталон одного класса.
    """
    ## @brief Значения по всем WAP (длина 520).
    vector: np.ndarray
    ## @brief Сколько векторов усреднено.
    count: int
    ## @brief Ключ нормировки ("energy" | "unit").
    norm: str


class ClassPrototypeBuilder:
    """!
    @brief Расчёт эталонов классов с кэшем.
    """

    def __init__(self, dataset: UjiDataset, normalizer: Optional[RssiNormalizer] = None):
        """!
        @brief Создаёт построитель.
        @param dataset Датасет UJIndoorLoc.
        @param normalizer Нормализатор RSSI.
        """
        ## @brief Датасет.
        self.ds = dataset
        ## @brief Нормализатор.
        self.norm = normalizer or RssiNormalizer()
        self._cache: Dict[Tuple[bytes, str], ClassPrototype] = {}

    def vectors(self, idx: np.ndarray, norm: str) -> np.ndarray:
        """!
        @brief Нормированные векторы точек.
        @param idx Номера строк.
        @param norm "energy" — [0, 1] и единичная длина; "unit" — только [0, 1].
        @return Матрица (len(idx) x 520).
        """
        raw = self.ds.wap_matrix()[np.asarray(idx, dtype=int)]
        return self.norm.full(raw) if norm == "energy" else self.norm.unit(raw)

    def build(self, idx: np.ndarray, norm: str = "energy") -> ClassPrototype:
        """!
        @brief Эталон набора точек (обычно — всех точек класса).
        @param idx Номера строк.
        @param norm Ключ нормировки.
        @return ClassPrototype.
        """
        idx = np.asarray(idx, dtype=int)
        key = (idx.tobytes(), norm)
        if key not in self._cache:
            vec = PrototypeClassifier.class_mean(self.vectors(idx, norm))
            self._cache[key] = ClassPrototype(vec, int(idx.size), norm)
        return self._cache[key]


class ClassPrototypePlotter:
    """!
    @brief График эталона: столбик на каждый из 520 WAP.
    """

    def __init__(self, wap_names):
        """!
        @brief Создаёт рисовальщик.
        @param wap_names Имена столбцов WAP (для подписей и подсказок).
        """
        ## @brief Имена WAP.
        self.wap_names = list(wap_names)

    def draw(self, fig: Figure, proto: ClassPrototype, title: str):
        """!
        @brief Рисует эталон.
        @details По оси X — номер WAP от 1 до 520, по оси Y — среднее
        нормированное значение RSSI. Нулевой столбик значит, что WAP не был
        виден ни в одной точке класса (не обнаружен -> -105 дБм -> 0).
        Подписи по X — каждые 40 WAP.
        @param fig Фигура (очищается).
        @param proto Эталон.
        @param title Подпись класса.
        @return Оси графика.
        """
        fig.clear()
        ax = fig.add_subplot(111)
        v = proto.vector
        x = np.arange(1, v.size + 1)
        ax.bar(x, v, width=1.0, color="#4c72b0")
        seen = int((v > 0).sum())
        ax.set_xlim(0.5, v.size + 0.5)
        ticks = np.r_[1, np.arange(40, v.size + 1, 40)]
        ax.set_xticks(ticks)
        ax.set_xticklabels([self.wap_names[t - 1] for t in ticks], rotation=90, fontsize=7)
        ax.set_xlabel(f"WAP (все {v.size})")
        ax.set_ylabel("нормированный RSSI (среднее по классу)")
        ax.set_title(f"Эталон. {title}: усреднено {proto.count} векторов, "
                     f"ненулевых WAP {seen}, ||эталон|| = {np.linalg.norm(v):.3f}")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        return ax

    def wap_at(self, ax, proto: Optional[ClassPrototype], event) -> Optional[int]:
        """!
        @brief Номер WAP (0..519) под курсором.
        @param ax Оси графика.
        @param proto Текущий эталон.
        @param event Событие мыши matplotlib.
        @return Индекс WAP или None.
        """
        if proto is None or event.inaxes is not ax or event.xdata is None:
            return None
        j = int(round(event.xdata)) - 1
        return j if 0 <= j < proto.vector.size else None
