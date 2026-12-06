"""Чтение карты глубины из бинарного файла.

Формат файла: в начале записаны Height и Width, затем построчно массив
чисел типа double (64 бита) размером Height строк по Width элементов.
Значение глубины "ноль" означает область, не принадлежащую объекту.
"""

import os
import struct

import numpy as np


def read_depth_map(path):
    """Читает карту глубины, возвращает (height, width, data).

    Тип полей заголовка (пара int32 или пара double) в методических
    указаниях не оговорен, поэтому определяется автоматически сверкой
    с размером файла.
    """
    with open(path, "rb") as f:
        raw = f.read()

    size = len(raw)
    height = width = offset = None

    h, w = struct.unpack_from("<2i", raw, 0)
    if 0 < h <= 65535 and 0 < w <= 65535 and 8 + h * w * 8 == size:
        height, width, offset = h, w, 8
    else:
        hd, wd = struct.unpack_from("<2d", raw, 0)
        if (hd == int(hd) and wd == int(wd)
                and 16 + int(hd) * int(wd) * 8 == size):
            height, width, offset = int(hd), int(wd), 16

    if height is None:
        raise ValueError("не подходит ни один формат заголовка")

    data = np.frombuffer(raw, dtype="<f8", offset=offset).reshape(height, width)
    print("прочитано %s: %dx%d, глубина от %.3f до %.3f"
          % (os.path.basename(path), width, height, data.min(), data.max()))
    return height, width, data
