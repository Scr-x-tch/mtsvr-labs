"""Построение полигональной оболочки по карте глубины.

Триангуляция выполняется по соседним точкам регулярной сетки, точки
с нулевой глубиной исключаются. Нормали вычисляются для каждого
треугольника, затем усредняются по смежным граням в вершинах для
корректного расчета освещения.
"""

import numpy as np


def build_mesh(height, width, data):
    """Строит оболочку, возвращает (vertices, triangles, face_normals)."""
    mask = data != 0.0  # ноль - фон, не объект

    xs = np.arange(width) - (width - 1) / 2.0
    ys = np.arange(height) - (height - 1) / 2.0

    index = np.full((height, width), -1, dtype=np.int64)
    coords = []
    for j in range(height):
        for i in range(width):
            if mask[j, i]:
                index[j, i] = len(coords)
                coords.append((xs[i], -ys[j], data[j, i]))
    vertices = np.asarray(coords)

    triangles = []
    for j in range(height - 1):
        for i in range(width - 1):
            if mask[j, i] and mask[j, i + 1] and mask[j + 1, i] \
                    and mask[j + 1, i + 1]:
                v00, v01 = index[j, i], index[j, i + 1]
                v10, v11 = index[j + 1, i], index[j + 1, i + 1]
                triangles.append((v00, v10, v11))
                triangles.append((v00, v11, v01))
    triangles = np.asarray(triangles)

    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]
    normals = np.cross(b - a, c - a)
    ln = np.linalg.norm(normals, axis=1)
    ln[ln == 0.0] = 1.0
    normals = normals / ln[:, None]

    print("оболочка: %d вершин, %d треугольников"
          % (len(vertices), len(triangles)))
    return vertices, triangles, normals


def vertex_normals(vertices, triangles, face_normals):
    """Усредняет нормали смежных граней в вершинах."""
    vn = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(vn, triangles[:, k], face_normals)
    ln = np.linalg.norm(vn, axis=1)
    ln[ln == 0.0] = 1.0
    return vn / ln[:, None]
