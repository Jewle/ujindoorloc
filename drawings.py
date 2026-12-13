
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

# ==========================================
# 1. ОРТОНОРМИРОВАННЫЙ БАЗИС
# ==========================================

e1 = np.array([1.0, 0.0, 0.0])
e2 = np.array([0.0, 1.0, 0.0])

# ==========================================
# 2. НАЧАЛЬНЫЕ УГЛЫ
# ==========================================

theta_start = 40.0  # Поворот в плоскости XY
beta_start = 30.0   # Угол подъёма над плоскостью XY


def calculate(theta_deg, beta_deg):
    """
    Вычисляет вектор phi, его проекцию
    и энергию проекции.
    """

    theta = np.radians(theta_deg)
    beta = np.radians(beta_deg)

    # Единичный вектор phi
    phi = np.array([
        np.cos(beta) * np.cos(theta),
        np.cos(beta) * np.sin(theta),
        np.sin(beta)
    ])

    # Координаты проекции
    c1 = np.dot(phi, e1)
    c2 = np.dot(phi, e2)

    # Векторная проекция
    projection = c1 * e1 + c2 * e2

    # Остаток
    residual = phi - projection

    # Энергия
    E = c1**2 + c2**2

    # Квадрат расстояния
    distance_squared = np.dot(residual, residual)

    # Реальные углы между phi и базисными векторами
    angle_e1 = np.degrees(np.arccos(np.clip(c1, -1, 1)))
    angle_e2 = np.degrees(np.arccos(np.clip(c2, -1, 1)))

    return (
        phi, projection, residual,
        c1, c2, E, distance_squared,
        angle_e1, angle_e2
    )


# ==========================================
# 3. СОЗДАНИЕ ГРАФИКА
# ==========================================

fig = plt.figure(figsize=(12, 10))

ax = fig.add_axes([0.08, 0.28, 0.65, 0.65],
                  projection='3d')

# Область с численными результатами
info = fig.text(
    0.76, 0.65, '',
    fontsize=11,
    verticalalignment='center',
    family='monospace'
)


# ==========================================
# 4. ФУНКЦИЯ ОТРИСОВКИ
# ==========================================

def draw(theta_deg, beta_deg):

    ax.clear()

    (
        phi, projection, residual,
        c1, c2, E, d2,
        angle_e1, angle_e2
    ) = calculate(theta_deg, beta_deg)

    # Плоскость XY
    x = np.linspace(-1, 1, 10)
    y = np.linspace(-1, 1, 10)

    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)

    ax.plot_surface(
        X, Y, Z,
        color='green',
        alpha=0.15
    )

    # Исходный вектор phi
    ax.quiver(
        0, 0, 0,
        *phi,
        color='blue',
        linewidth=3,
        arrow_length_ratio=0.12
    )

    # Проекция на подпространство
    ax.quiver(
        0, 0, 0,
        *projection,
        color='red',
        linewidth=3,
        arrow_length_ratio=0.12
    )

    # Остаток: от проекции до phi
    ax.quiver(
        *projection,
        *residual,
        color='orange',
        linewidth=3,
        arrow_length_ratio=0.15
    )

    # Базисные векторы
    ax.quiver(
        0, 0, 0, *e1,
        color='darkgreen',
        linewidth=2
    )

    ax.quiver(
        0, 0, 0, *e2,
        color='purple',
        linewidth=2
    )

    # Подписи
    ax.text(*phi, '  phi', color='blue', fontsize=12)
    ax.text(*projection, '  Projection',
            color='red', fontsize=10)

    ax.text(1, 0, 0, ' e1', color='darkgreen')
    ax.text(0, 1, 0, ' e2', color='purple')

    # Пунктир от phi до плоскости
    ax.plot(
        [phi[0], projection[0]],
        [phi[1], projection[1]],
        [phi[2], projection[2]],
        '--', color='black'
    )

    # Настройки осей
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    ax.set_title('Projection onto subspace XY')
    ax.set_box_aspect([1, 1, 1])

    # Вывод результатов
    info.set_text(
        f"УГЛЫ\n"
        f"theta = {theta_deg:.1f}°\n"
        f"beta  = {beta_deg:.1f}°\n\n"

        f"УГЛЫ МЕЖДУ ВЕКТОРАМИ\n"
        f"phi и e1 = {angle_e1:.2f}°\n"
        f"phi и e2 = {angle_e2:.2f}°\n\n"

        f"КООРДИНАТЫ PHI\n"
        f"x = {phi[0]:.4f}\n"
        f"y = {phi[1]:.4f}\n"
        f"z = {phi[2]:.4f}\n\n"

        f"ПРОЕКЦИЯ\n"
        f"c1 = {c1:.4f}\n"
        f"c2 = {c2:.4f}\n\n"

        f"ЭНЕРГИЯ\n"
        f"E = {E:.4f}\n\n"

        f"ОСТАТОК\n"
        f"1 - E = {d2:.4f}\n"
        f"Проверка: {E+d2:.4f}"
    )

    fig.canvas.draw_idle()


# ==========================================
# 5. ПОЛЗУНКИ
# ==========================================

ax_theta = fig.add_axes([0.15, 0.16, 0.65, 0.035])
ax_beta = fig.add_axes([0.15, 0.09, 0.65, 0.035])

slider_theta = Slider(
    ax_theta,
    'Theta (градусы)',
    0, 360,
    valinit=theta_start
)

slider_beta = Slider(
    ax_beta,
    'Beta (градусы)',
    -90, 90,
    valinit=beta_start
)


# ==========================================
# 6. ОБНОВЛЕНИЕ ПРИ ИЗМЕНЕНИИ УГЛОВ
# ==========================================

def update(value):
    draw(
        slider_theta.val,
        slider_beta.val
    )


slider_theta.on_changed(update)
slider_beta.on_changed(update)


# Первоначальная отрисовка
draw(theta_start, beta_start)

plt.show()
