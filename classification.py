"""Классификация измерений по комнатам: python3 classification.py [r]."""

import os
import sys

import numpy as np

from fingerprints import Fingerprints
from room_kernels import functions, matrix, room_layers

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "trainingData.csv")
RANK = 3


class RoomClassifier:
    """Матрица преобразования для каждой комнаты, ответ — наибольшая проекция."""

    def __init__(self, phi_steps, rooms, rank=RANK):
        self.rooms = np.unique(rooms)
        rows = [matrix(room_layers([p[:, rooms == r] for p in phi_steps], rank))
                for r in self.rooms]
        self.rows_per_room = rows[0].shape[0]
        self.h = np.concatenate(rows)

    def projections(self, x):
        """Суммы квадратов выходных координат, (измерения, комнаты)."""
        y = x @ self.h.T
        return (y ** 2).reshape(len(x), len(self.rooms), self.rows_per_room).sum(axis=2)

    def predict(self, x):
        return self.rooms[self.projections(x).argmax(axis=1)]


def splits_by_user(users, rooms):
    """Все измерения одного пользователя — контроль, остальные — обучение."""
    for u in np.unique(users):
        train = users != u
        test = ~train & np.isin(rooms, rooms[train])
        if test.any():
            yield train, test


def split_random(rooms, share=0.7, seed=0):
    """Случайные 70 % измерений — обучение."""
    order = np.random.default_rng(seed).permutation(len(rooms))
    train = np.zeros(len(rooms), dtype=bool)
    train[order[:int(share * len(rooms))]] = True
    yield train, ~train & np.isin(rooms, rooms[train])


def accuracy(x, phi_steps, rooms, classes, splits, rank=RANK):
    """Доли верных решений: (комната, здание и этаж, число измерений)."""
    class_of = dict(zip(rooms.tolist(), classes.tolist()))
    room_hits = class_hits = total = 0
    for train, test in splits:
        model = RoomClassifier([p[:, train] for p in phi_steps], rooms[train], rank)
        answer = model.predict(x[test])
        room_hits += int((answer == rooms[test]).sum())
        class_hits += int((np.array([class_of[a] for a in answer.tolist()]) == classes[test]).sum())
        total += int(test.sum())
    return room_hits / total, class_hits / total, total


def main():
    rank = int(sys.argv[1]) if len(sys.argv) > 1 else RANK
    data = Fingerprints.load(DATA)
    x = np.array([data.vector(r) for r in range(len(data.table))])
    seen = x.any(axis=1)
    x, table = x[seen], data.table[seen]
    rooms = table.groupby(["BUILDINGID", "FLOOR", "SPACEID"]).ngroup().to_numpy()
    classes = (table.BUILDINGID * 10 + table.FLOOR).to_numpy()
    phi_steps = functions(x)
    print(f"Комнат {len(np.unique(rooms))}, измерений {len(x)}, векторов в ядре r = {rank}")
    print(f"{'Разделение':<28}{'Измерений':>10}{'Комната, %':>12}{'Здание и этаж, %':>18}")
    for name, splits in (("Без пользователя в обучении", splits_by_user(table.USERID.to_numpy(), rooms)),
                         ("Случайное 70/30", split_random(rooms))):
        room, cls, total = accuracy(x, phi_steps, rooms, classes, splits, rank)
        print(f"{name:<28}{total:>10}{100 * room:>12.1f}{100 * cls:>18.1f}", flush=True)


if __name__ == "__main__":
    main()
