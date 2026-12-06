import sys

import numpy as np

from depthmap_converter import render_offscreen


def read_stl_ascii(path):
    vertices, triangles, normals = [], [], []
    index = {}
    loop = []

    def add_vertex(x, y, z):
        key = (round(x, 9), round(y, 9), round(z, 9))
        if key not in index:
            index[key] = len(vertices)
            vertices.append(key)
        return index[key]

    with open(path, "r", encoding="ascii") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "facet":
                normals.append(tuple(float(v) for v in parts[2:5]))
            elif parts[0] == "vertex":
                loop.append(add_vertex(*map(float, parts[1:4])))
            elif parts[0] == "endloop":
                if len(loop) == 3:
                    triangles.append(tuple(loop))
                loop = []

    print("прочитан %s: %d вершин, %d граней" % (path, len(vertices), len(triangles)))
    return (np.asarray(vertices), np.asarray(triangles), np.asarray(normals))


if __name__ == "__main__":
    v, t, n = read_stl_ascii(sys.argv[1])
    render_offscreen(v, t, n, sys.argv[2])
