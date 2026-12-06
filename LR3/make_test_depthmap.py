# -*- coding: utf-8 -*-
"""Генератор тестовой карты глубины: фрагмент поверхности сферы
(аналог файла DepthMap_Test.dat из методических указаний).

Формат файла: Height, Width (int32), затем Height*Width значений double,
записанных построчно. Нуль — область вне объекта.
"""

import struct

import numpy as np


def make_sphere_fragment(height=128, width=128, radius=100.0,
                         out_path="DepthMap_Test.dat"):
    """Строит карту глубины сегмента сферы радиуса radius.

    Глубина z(x, y) = R - sqrt(R^2 - x^2 - y^2) для точек внутри
    круглого сегмента, за его пределами — ноль.
    """
    ys, xs = np.mgrid[0:height, 0:width]
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    x = xs - cx
    y = ys - cy
    r2 = x * x + y * y
    data = np.zeros((height, width), dtype=np.float64)
    inside = r2 <= (radius * 0.9) ** 2
    data[inside] = radius - np.sqrt(radius * radius - r2[inside])

    with open(out_path, "wb") as f:
        f.write(struct.pack("<2i", height, width))
        f.write(data.astype("<f8").tobytes())
    print("Записан %s: %dx%d, глубины [%.3f, %.3f]" % (
        out_path, width, height, data.min(), data.max()))


if __name__ == "__main__":
    make_sphere_fragment()
