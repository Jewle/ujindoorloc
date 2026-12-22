"""Окно: разложение выбранного измерения и ядра выбранной комнаты."""

import os
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from decomposition import BASES, compose, decompose, digits
from fingerprints import NOT_DETECTED, Fingerprints
from room_kernels import functions, matrix, room_layers

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "trainingData.csv")


def row(values):
    """Числа строкой, нули — точкой."""
    return " ".join(f"{v:6.4f}" if v else "     ·" for v in values)


def report(rssi, f, steps, fn):
    """Текст разложения: вектор, шаги, проверка."""
    lines = ["Вектор (ненулевые элементы)",
             "  WAP      U   u2 u1 u0   RSSI    f(U)"]
    for u in np.flatnonzero(f):
        u0, u1, u2 = digits(u)
        lines.append(f"  WAP{u + 1:03d} {u:4d}   {u2:2d} {u1:2d} {u0:2d}  {rssi[u]:5.0f}  {f[u]:.4f}")
    for m, step in enumerate(steps):
        count, p = step.phi.shape
        lines += ["", f"Шаг m = {m}: выборок {count}, в каждой {p}, "
                      f"нулевых {int(step.is_zero.sum())}"]
        for i in np.flatnonzero(~step.is_zero):
            index = " ".join(str(d) for d in reversed(digits(i, BASES[m + 1:])))
            lines += [f"  i = <{index}>" if index else "  i = < >",
                      f"    выборка  {row(step.samples[i])}",
                      f"    среднее  {step.mean[i]:6.4f}   норма {step.norm[i]:6.4f}   "
                      f"выход {step.output[i]:6.4f}",
                      f"    φ{m}       {row(step.phi[i])}"]
    lines += ["", f"f3                       {fn:.4f}",
              f"Расхождение после сборки {np.abs(compose(steps, fn) - f).max():.1e}"]
    return "\n".join(lines)


def draw(fig, f, steps):
    """Вектор и образующие функции трёх шагов."""
    fig.clear()
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 2.4), width_ratios=(1.2, 1, 1.2))
    ax = fig.add_subplot(grid[0, :])
    ax.vlines(np.arange(len(f)), 0, f, color="tab:blue", lw=1.2)
    ax.set(title="f(U)", xlabel="U", xlim=(-2, len(f) + 1), ylim=(0, None))
    for m, (step, ylabel) in enumerate(zip(steps[:2], ("i = 5·u2 + u1", "i = u2"))):
        ax = fig.add_subplot(grid[1, m])
        shown = np.where(step.is_zero[:, None], np.nan, step.phi)
        im = ax.imshow(shown, aspect="auto", cmap="Blues", vmin=0, vmax=1,
                       interpolation="nearest")
        ax.set(title=f"φ{m}(u{m})", xlabel=f"u{m}", ylabel=ylabel,
               xticks=range(step.phi.shape[1]))
        if m == 1:
            fig.colorbar(im, ax=ax)
    ax = fig.add_subplot(grid[1, 2])
    ax.bar(np.arange(steps[2].phi.shape[1]), steps[2].phi[0], color="tab:blue")
    ax.set(title="φ2(u2)", xlabel="u2", ylim=(0, 1), xticks=range(0, steps[2].phi.shape[1], 2))
    fig.tight_layout()


def signed_row(values):
    """Числа со знаком строкой, нули — точкой."""
    return " ".join(f"{v:7.4f}" if abs(v) > 5e-5 else "      ·" for v in values)


def kernel_report(layers, h, count):
    """Текст по ядрам комнаты: собственные значения и столбцы ядер."""
    rank = layers[0].kernels.shape[2]
    lines = [f"Измерений {count}, векторов в ядре r = {rank}",
             f"Матрица комнаты: строк {h.shape[0]}, столбцов {h.shape[1]}"]
    for m, item in enumerate(layers):
        groups, p, r = item.kernels.shape
        lines += ["", f"Шаг m = {m}: ядер {groups}, размер {p} × {r}, "
                      f"нулевых {int((item.nonzero == 0).sum())}"]
        for i in np.flatnonzero(item.nonzero):
            index = " ".join(str(d) for d in reversed(digits(i, BASES[m + 1:])))
            lines += [f"  i = <{index}>" if index else "  i = < >",
                      f"    ненулевых выборок   {item.nonzero[i]} из {count}",
                      "    собственные числа   " + " ".join(f"{v:.2f}" for v in item.eigenvalues[i])]
            lines += [f"    вектор {v}  {signed_row(item.kernels[i, :, v])}"
                      for v in range(r) if item.kernels[i, :, v].any()]
    return "\n".join(lines)


def draw_kernels(fig, layers, h):
    """Ядра трёх шагов и матрица комнаты."""
    fig.clear()
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.8))
    style = {"aspect": "auto", "cmap": "RdBu_r", "interpolation": "nearest"}
    ax = fig.add_subplot(grid[0, :])
    top = np.abs(h).max() or 1.0
    fig.colorbar(ax.imshow(h, vmin=-top, vmax=top, **style), ax=ax)
    ax.set(title="Матрица комнаты", xlabel="u", ylabel="v")
    for m, item in enumerate(layers):
        ax = fig.add_subplot(grid[1, m])
        groups, p, r = item.kernels.shape
        image = item.kernels.transpose(0, 2, 1).reshape(groups, r * p)
        ax.imshow(image if groups > 1 else item.kernels[0], vmin=-1, vmax=1, **style)
        if groups > 1:
            for v in range(1, r):
                ax.axvline(v * p - 0.5, color="black", lw=0.8)
            ax.set(xlabel="вектор", ylabel="i",
                   xticks=[v * p + (p - 1) / 2 for v in range(r)], xticklabels=range(r))
        else:
            ax.set(xlabel="вектор", ylabel="u2", xticks=range(r))
        ax.set_title(f"Ядра, шаг {m}")
    fig.tight_layout()


class Page(ttk.PanedWindow):
    """Вкладка: текст слева, графики справа."""

    def __init__(self, parent):
        super().__init__(parent, orient=tk.HORIZONTAL)
        left = ttk.Frame(self)
        self.text = tk.Text(left, width=84, wrap=tk.NONE, state=tk.DISABLED,
                            font=("Menlo" if sys.platform == "darwin" else "Courier", 11))
        yscroll = ttk.Scrollbar(left, command=self.text.yview)
        xscroll = ttk.Scrollbar(left, orient=tk.HORIZONTAL, command=self.text.xview)
        self.text.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        yscroll.pack(side=tk.RIGHT, fill=tk.Y)
        xscroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.text.pack(fill=tk.BOTH, expand=True)
        self.add(left, weight=1)
        self.fig = Figure(figsize=(6.8, 7), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, self)
        self.add(self.canvas.get_tk_widget(), weight=2)

    def show(self, text):
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.insert("1.0", text)
        self.text.configure(state=tk.DISABLED)
        self.canvas.draw_idle()


class App:
    """Главное окно."""

    def __init__(self, root, data):
        self.root, self.data = root, data
        root.title("Мультипликативное разложение")
        root.geometry("1400x800")
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill=tk.X)
        self.class_box = self.add_box(bar, "Здание/этаж:", 8, self.on_class)
        self.room_box = self.add_box(bar, "Комната:", 8, self.on_room)
        self.record_box = self.add_box(bar, "Измерение:", 34, self.on_record)
        self.rank_box = self.add_box(bar, "Векторов в ядре:", 4, self.on_rank)
        self.rank_box["values"] = [1, 2, 3, 4, 5]
        self.rank_box.set(3)

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill=tk.BOTH, expand=True)
        self.record_page, self.room_page = Page(self.tabs), Page(self.tabs)
        self.tabs.add(self.record_page, text="Измерение")
        self.tabs.add(self.room_page, text="Ядра комнаты")

        self.class_box["values"] = [f"{b}/{f}" for b, f in data.classes()]
        self.class_box.current(0)
        self.on_class()

    @staticmethod
    def add_box(bar, label, width, command):
        """Подпись и список выбора."""
        ttk.Label(bar, text=label).pack(side=tk.LEFT)
        box = ttk.Combobox(bar, width=width, state="readonly")
        box.pack(side=tk.LEFT, padx=(4, 16))
        box.bind("<<ComboboxSelected>>", command)
        return box

    def selected_class(self):
        return tuple(int(v) for v in self.class_box.get().split("/"))

    def on_class(self, _event=None):
        self.room_box["values"] = self.data.rooms(*self.selected_class())
        self.room_box.current(0)
        self.on_room()

    def on_room(self, _event=None):
        self.records = self.data.records(*self.selected_class(), int(self.room_box.get()))
        labels = []
        for k, r in enumerate(self.records, 1):
            seen = int((self.data.rssi(r) != NOT_DETECTED).sum())
            labels.append(f"{k} (USERID {self.data.table.USERID[r]}, WAP {seen})")
        self.record_box["values"] = labels
        self.record_box.current(0)
        self.on_record()
        vectors = [self.data.vector(r) for r in self.records]
        self.vectors = [f for f in vectors if f.any()]
        self.on_rank()

    def on_rank(self, _event=None):
        page = self.room_page
        if not self.vectors:
            page.fig.clear()
            page.show("Все измерения комнаты нулевые")
            return
        layers = room_layers(functions(self.vectors), int(self.rank_box.get()))
        h = matrix(layers)
        draw_kernels(page.fig, layers, h)
        page.show(kernel_report(layers, h, len(self.vectors)))

    def on_record(self, _event=None):
        record = self.records[self.record_box.current()]
        f = self.data.vector(record)
        steps, fn = decompose(f)
        draw(self.record_page.fig, f, steps)
        self.record_page.show(report(self.data.rssi(record), f, steps, fn))


def main():
    root = tk.Tk()
    try:
        data = Fingerprints.load(sys.argv[1] if len(sys.argv) > 1 else DATA)
    except OSError as exc:
        root.withdraw()
        messagebox.showerror("Данные", str(exc))
        return
    App(root, data)
    root.mainloop()


if __name__ == "__main__":
    main()
