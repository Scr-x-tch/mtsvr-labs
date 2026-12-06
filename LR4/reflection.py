"""Модели отражения света поверхностью (вариант 6).

Реализованы три модели, выбор выполняется в файле конфигурации JSON:
  lambert           - модель отражения Ламберта (только диффузная
                      составляющая);
  phong_blinn       - модель Фонга-Блинна (диффузная составляющая и
                      зеркальный блик через полувектор H);
  torrance_sparrow  - модель Торренса-Сперроу в варианте Кука-Торренса
                      (микрограни: функция распределения Бекмана D,
                      геометрический фактор G, приближение Френеля
                      Шлика F).

Освещение - параллельные (однонаправленные) лучи одинаковой
интенсивности, задаются направлением L[Lx Ly Lz].

Все функции векторизованы: принимают массивы нормалей n (Nx3),
направлений на наблюдателя v (Nx3) и возвращают массив цветов Nx3
в диапазоне [0, 1].
"""

import numpy as np

MODELS = ("lambert", "phong_blinn", "torrance_sparrow")


def _base_terms(n, l_dir, v_dirs):
    """Общие скалярные произведения и полувектор."""
    ndl = n @ l_dir                       # N . L
    h = v_dirs + l_dir                    # полувектор H = L + V
    ln = np.linalg.norm(h, axis=1)
    ln[ln == 0.0] = 1.0
    h = h / ln[:, None]
    ndh = np.clip(np.sum(n * h, axis=1), 0.0, 1.0)   # N . H
    ndv = np.clip(np.sum(n * v_dirs, axis=1), 1e-6, 1.0)  # N . V
    vdh = np.clip(np.sum(v_dirs * h, axis=1), 1e-6, 1.0)  # V . H
    return ndl, ndh, ndv, vdh


def lambert(n, l_dir, v_dirs, params, light_rgb, base_rgb):
    """Модель Ламберта: I = Ia*ka + Ip*kd*max(0, N.L)."""
    ka = params.get("ambient", 0.15)
    kd = params.get("diffuse", 0.8)
    ndl = np.clip(n @ l_dir, 0.0, 1.0)
    intensity = ka + kd * ndl
    return np.clip(base_rgb * intensity[:, None] * light_rgb, 0.0, 1.0)


def phong_blinn(n, l_dir, v_dirs, params, light_rgb, base_rgb):
    """Модель Фонга-Блинна: I = Ia*ka + Ip*(kd*(N.L) + ks*(N.H)^n)."""
    ka = params.get("ambient", 0.15)
    kd = params.get("diffuse", 0.7)
    ks = params.get("specular", 0.5)
    shin = params.get("shininess", 32.0)
    ndl, ndh, _, _ = _base_terms(n, l_dir, v_dirs)
    ndl_c = np.clip(ndl, 0.0, 1.0)
    spec = np.where(ndl > 0.0, ndh ** shin, 0.0)
    diffuse = base_rgb * (kd * ndl_c)[:, None]
    specular = light_rgb * (ks * spec)[:, None]
    ambient = base_rgb * ka
    return np.clip((ambient + diffuse + specular) * light_rgb, 0.0, 1.0)


def torrance_sparrow(n, l_dir, v_dirs, params, light_rgb, base_rgb):
    """Модель Торренса-Сперроу (вариант Кука-Торренса).

    I = Ia*ka + Ip*(N.L)*(kd + ks*R),  R = D*F*G / (4*(N.V)*(N.L)),
    D - распределение Бекмана, G - геометрический фактор затенения и
    маскирования микрограней, F - приближение Френеля Шлика.
    """
    ka = params.get("ambient", 0.15)
    kd = params.get("diffuse", 0.55)
    ks = params.get("specular", 0.6)
    m = max(params.get("roughness", 0.3), 1e-3)   # шероховатость
    f0 = params.get("fresnel_f0", 0.8)            # Френель при норм. падении

    ndl, ndh, ndv, vdh = _base_terms(n, l_dir, v_dirs)
    ndl_c = np.clip(ndl, 0.0, 1.0)

    # D: распределение Бекмана, alpha - угол между N и H
    cos_a = np.clip(ndh, 1e-6, 1.0)
    tan2 = (1.0 - cos_a ** 2) / (cos_a ** 2)
    d = np.exp(-tan2 / (m ** 2)) / (np.pi * m ** 2 * cos_a ** 4)

    # G: затенение и маскирование микрограней
    g1 = 2.0 * ndh * ndv / vdh
    g2 = 2.0 * ndh * ndl_c / vdh
    g = np.minimum(1.0, np.minimum(g1, g2))

    # F: приближение Шлика
    f = f0 + (1.0 - f0) * (1.0 - vdh) ** 5

    denom = 4.0 * ndv * np.clip(ndl, 1e-6, None)
    r = np.where(ndl > 0.0, d * f * g / denom, 0.0)
    r = np.clip(r, 0.0, 10.0)

    diffuse = base_rgb * (kd * ndl_c)[:, None]
    specular = light_rgb * (ks * r * ndl_c)[:, None]
    ambient = base_rgb * ka
    return np.clip((ambient + diffuse + specular) * light_rgb, 0.0, 1.0)


def shade(model, n, l_dir, v_dirs, params, light_rgb, base_rgb):
    """Вычисляет цвет по выбранной модели отражения."""
    if model == "lambert":
        return lambert(n, l_dir, v_dirs, params, light_rgb, base_rgb)
    if model == "phong_blinn":
        return phong_blinn(n, l_dir, v_dirs, params, light_rgb, base_rgb)
    if model == "torrance_sparrow":
        return torrance_sparrow(n, l_dir, v_dirs, params, light_rgb,
                                base_rgb)
    raise ValueError("неизвестная модель отражения: %r (допустимы: %s)"
                     % (model, ", ".join(MODELS)))
