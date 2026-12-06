"""Программный формирователь изображения трехмерной оболочки.

Реализован собственный конвейер визуализации без сторонних
графических библиотек (OpenGL не используется): перспективное
проецирование, растеризация треугольников, z-буфер, интерполяция
нормалей в вершинах и попиксельный расчет освещения по выбранной
модели отражения. Результат - массив пикселей, который выводится в
Canvas или сохраняется в файл .bmp.

Положение точки наблюдения и тип проецирования (перспективная
проекция) задаются в файле конфигурации JSON.
"""

import numpy as np

from reflection import shade


def camera_frame(vertices, cam_cfg):
    """Строит положение и базис камеры по параметрам из JSON.

    Камера нацелена в геометрический центр оболочки; положение задается
    азимутом, углом места и дистанцией (в долях размера оболочки).
    """
    az = np.radians(cam_cfg.get("azimuth_deg", 0.0))
    el = np.radians(cam_cfg.get("elevation_deg", 0.0))
    fov = np.radians(cam_cfg.get("fov_deg", 40.0))
    dist_k = cam_cfg.get("distance_factor", 2.2)

    vmin, vmax = vertices.min(axis=0), vertices.max(axis=0)
    center = (vmin + vmax) / 2.0
    span = float(np.max(vmax - vmin)) or 1.0

    direction = np.array([np.cos(el) * np.sin(az),
                          np.sin(el),
                          np.cos(el) * np.cos(az)])
    eye = center + direction * dist_k * span

    forward = center - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, center, span, forward, right, up, fov


def render(vertices, triangles, vnormals, cfg, width, height):
    """Формирует изображение оболочки, возвращает массив uint8 (HxWx3)."""
    eye, center, span, fwd, right, up, fov = camera_frame(
        vertices, cfg.get("camera", {}))

    light_cfg = cfg.get("light", {})
    l_dir = np.asarray(light_cfg.get("direction", [0.4, 0.6, 1.0]),
                       dtype=float)
    l_dir /= np.linalg.norm(l_dir)
    light_rgb = (np.asarray(light_cfg.get("color", [1.0, 1.0, 1.0]))
                 * light_cfg.get("intensity", 1.0))
    base_rgb = np.asarray(cfg.get("material", {}).get(
        "color", [0.72, 0.68, 0.6]), dtype=float)
    bg_rgb = np.asarray(cfg.get("canvas", {}).get(
        "background", [0.12, 0.14, 0.18]), dtype=float)

    model = cfg.get("reflection_model", {}).get("type", "lambert")
    params = cfg.get("reflection_model", {})

    # --- перенос в систему координат камеры и проецирование ---
    rel = vertices - eye
    xc = rel @ right
    yc = rel @ up
    zc = rel @ fwd                     # глубина вдоль луча зрения
    focal = (height / 2.0) / np.tan(fov / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = xc * focal / zc + width / 2.0
        sy = -yc * focal / zc + height / 2.0

    framebuffer = np.empty((height, width, 3), dtype=np.uint8)
    framebuffer[:] = (np.clip(bg_rgb, 0.0, 1.0) * 255).astype(np.uint8)
    color_buf = framebuffer.reshape(-1, 3).astype(float)
    zbuf = np.full(height * width, np.inf)
    near = 1e-3 * span

    t0 = triangles[:, 0]
    t1 = triangles[:, 1]
    t2 = triangles[:, 2]

    # --- растеризация треугольников с z-буфером ---
    for k in range(len(triangles)):
        i0, i1, i2 = t0[k], t1[k], t2[k]
        z0, z1, z2 = zc[i0], zc[i1], zc[i2]
        if min(z0, z1, z2) < near:
            continue  # треугольник за плоскостью отсечения

        x0, x1, x2 = sx[i0], sx[i1], sx[i2]
        y0, y1, y2 = sy[i0], sy[i1], sy[i2]
        xmin = int(max(0, np.floor(min(x0, x1, x2))))
        xmax = int(min(width - 1, np.ceil(max(x0, x1, x2))))
        ymin = int(max(0, np.floor(min(y0, y1, y2))))
        ymax = int(min(height - 1, np.ceil(max(y0, y1, y2))))
        if xmin > xmax or ymin > ymax:
            continue

        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue

        gx, gy = np.meshgrid(np.arange(xmin, xmax + 1) + 0.5,
                             np.arange(ymin, ymax + 1) + 0.5)
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if not inside.any():
            continue

        w0, w1, w2 = w0[inside], w1[inside], w2[inside]
        gx, gy = gx[inside], gy[inside]

        # глубина с перспективной коррекцией (интерполяция 1/z)
        iz = w0 / z0 + w1 / z1 + w2 / z2
        zvals = 1.0 / iz
        flat = gy.astype(np.int64) * width + gx.astype(np.int64)
        closer = zvals < zbuf[flat]
        if not closer.any():
            continue

        flat = flat[closer]
        zbuf[flat] = zvals[closer]
        w0, w1, w2 = w0[closer], w1[closer], w2[closer]

        # интерполяция нормалей вершин и попиксельный расчет освещения
        n = (w0[:, None] * vnormals[i0] + w1[:, None] * vnormals[i1]
             + w2[:, None] * vnormals[i2])
        ln = np.linalg.norm(n, axis=1)
        ln[ln == 0.0] = 1.0
        n /= ln[:, None]
        p = (w0[:, None] * vertices[i0] + w1[:, None] * vertices[i1]
             + w2[:, None] * vertices[i2])
        v = eye - p
        lv = np.linalg.norm(v, axis=1)
        lv[lv == 0.0] = 1.0
        v /= lv[:, None]

        # оболочка видна с внешней стороны: разворачиваем нормали к камере
        flip = np.sum(n * v, axis=1) < 0.0
        n[flip] = -n[flip]

        color_buf[flat] = shade(model, n, l_dir, v, params,
                                light_rgb, base_rgb) * 255.0

    return np.clip(color_buf, 0, 255).astype(np.uint8).reshape(
        height, width, 3)
