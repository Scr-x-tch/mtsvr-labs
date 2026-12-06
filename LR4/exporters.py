"""Экспорт трехмерной оболочки в файлы (таблица 1 методических указаний).

Поддерживаются три текстовых формата, выбор задается в файле
конфигурации JSON: STL (ASCII), OBJ (ASCII), PLY (ASCII).
"""

import numpy as np

FORMATS = ("stl", "obj", "ply")


def export_stl(path, vertices, triangles, normals):
    """STL (ASCII): каждый треугольник - блок facet с нормалью."""
    with open(path, "w", encoding="ascii") as f:
        f.write("solid depthmap\n")
        for tri, n in zip(triangles, normals):
            f.write("  facet normal %.6e %.6e %.6e\n" % tuple(n))
            f.write("    outer loop\n")
            for idx in tri:
                f.write("      vertex %.6e %.6e %.6e\n"
                        % tuple(vertices[idx]))
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid depthmap\n")


def export_obj(path, vertices, triangles, normals):
    """OBJ (ASCII): вершины, нормали вершин и грани с нормалями."""
    from mesh import vertex_normals
    vn = vertex_normals(vertices, triangles, normals)
    with open(path, "w", encoding="ascii") as f:
        f.write("# depth map mesh\n")
        for v in vertices:
            f.write("v %.6f %.6f %.6f\n" % tuple(v))
        for n in vn:
            f.write("vn %.6f %.6f %.6f\n" % tuple(n))
        for tri in triangles:
            a, b, c = tri + 1  # индексы OBJ начинаются с 1
            f.write("f %d//%d %d//%d %d//%d\n" % (a, a, b, b, c, c))


def export_ply(path, vertices, triangles, normals):
    """PLY (ASCII): заголовок, список вершин и список граней."""
    with open(path, "w", encoding="ascii") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write("element vertex %d\n" % len(vertices))
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("element face %d\n" % len(triangles))
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in vertices:
            f.write("%.6f %.6f %.6f\n" % tuple(v))
        for tri in triangles:
            f.write("3 %d %d %d\n" % tuple(tri))


def export(path, fmt, vertices, triangles, normals):
    """Записывает оболочку в файл выбранного формата."""
    if fmt == "stl":
        export_stl(path, vertices, triangles, normals)
    elif fmt == "obj":
        export_obj(path, vertices, triangles, normals)
    elif fmt == "ply":
        export_ply(path, vertices, triangles, normals)
    else:
        raise ValueError("неизвестный формат: %r (допустимы: %s)"
                         % (fmt, ", ".join(FORMATS)))
    print("записан %s (%s, %d граней)" % (path, fmt, len(triangles)))
