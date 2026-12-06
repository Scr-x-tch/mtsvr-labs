import argparse
import os
import struct

import numpy as np


def read_depth_map(path):
    with open(path, "rb") as f:
        raw = f.read()

    # в заголовке Height и Width, но тип в методичке не указан,
    # поэтому пробую оба варианта и сверяю с размером файла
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
    print("прочитано %s: %dx%d, глубина от %.3f до %.3f" %
          (os.path.basename(path), width, height, data.min(), data.max()))
    return height, width, data


def build_mesh(height, width, data):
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
            if mask[j, i] and mask[j, i + 1] and mask[j + 1, i] and mask[j + 1, i + 1]:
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

    print("оболочка: %d вершин, %d треугольников" % (len(vertices), len(triangles)))
    return vertices, triangles, normals


def export_stl_ascii(path, vertices, triangles, normals):
    with open(path, "w", encoding="ascii") as f:
        f.write("solid depthmap\n")
        for tri, n in zip(triangles, normals):
            f.write("  facet normal %.6e %.6e %.6e\n" % tuple(n))
            f.write("    outer loop\n")
            for idx in tri:
                f.write("      vertex %.6e %.6e %.6e\n" % tuple(vertices[idx]))
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid depthmap\n")
    print("записан %s (%d граней)" % (path, len(triangles)))


def setup_gl(width_px, height_px):
    from OpenGL.GL import (GL_DEPTH_TEST, GL_LIGHTING, GL_LIGHT0, GL_POSITION,
                           GL_DIFFUSE, GL_AMBIENT, GL_PROJECTION, GL_MODELVIEW,
                           GL_SMOOTH, GL_COLOR_MATERIAL, GL_FRONT_AND_BACK,
                           GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE, glEnable,
                           glMatrixMode, glLoadIdentity, glLightfv,
                           glShadeModel, glColorMaterial, glLightModelf,
                           glClearColor, glViewport)
    from OpenGL.GLU import gluPerspective

    glViewport(0, 0, width_px, height_px)
    glClearColor(0.12, 0.14, 0.18, 1.0)
    glEnable(GL_DEPTH_TEST)
    glShadeModel(GL_SMOOTH)
    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glEnable(GL_COLOR_MATERIAL)
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT)
    glLightModelf(GL_LIGHT_MODEL_TWO_SIDE, GL_TRUE)

    glLightfv(GL_LIGHT0, GL_POSITION, (1.0, 1.0, 1.0, 0.0))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 1.0, 1.0, 1.0))
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.35, 0.38, 0.45, 1.0))

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    gluPerspective(45.0, width_px / float(height_px), 0.01, 1e7)
    glMatrixMode(GL_MODELVIEW)


def draw_mesh(vertices, triangles, normals):
    from OpenGL.GL import GL_TRIANGLES, glBegin, glEnd, glNormal3dv, glVertex3dv
    glBegin(GL_TRIANGLES)
    for tri, n in zip(triangles, normals):
        glNormal3dv(n)
        for idx in tri:
            glVertex3dv(vertices[idx])
    glEnd()


def model_frame(vertices):
    span = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
    if span == 0.0:
        span = 1.0
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2.0
    return center, span


def render_offscreen(vertices, triangles, normals, image_path):
    import glfw
    from OpenGL.GL import (GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT,
                           GL_MODELVIEW, glClear, glMatrixMode, glLoadIdentity,
                           glTranslatef, glRotatef, glReadPixels,
                           GL_RGB, GL_UNSIGNED_BYTE)

    glfw.init()
    glfw.window_hint(glfw.VISIBLE, False)
    window = glfw.create_window(1024, 768, "render", None, None)
    glfw.make_context_current(window)
    setup_gl(1024, 768)
    center, span = model_frame(vertices)

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    glTranslatef(0.0, 0.0, -2.2 * span)
    glRotatef(12.0, 1.0, 0.0, 0.0)
    glRotatef(-8.0, 0.0, 1.0, 0.0)
    glTranslatef(-center[0], -center[1], -center[2])
    draw_mesh(vertices, triangles, normals)

    buf = glReadPixels(0, 0, 1024, 768, GL_RGB, GL_UNSIGNED_BYTE)
    img = np.frombuffer(buf, dtype=np.uint8).reshape(768, 1024, 3)[::-1]
    from PIL import Image
    Image.fromarray(img).save(image_path)
    print("скриншот сохранен в %s" % image_path)

    glfw.destroy_window(window)
    glfw.terminate()


def viewer(vertices, triangles, normals):
    import glfw
    from OpenGL.GL import (GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT,
                           GL_MODELVIEW, glClear, glMatrixMode, glLoadIdentity,
                           glTranslatef, glRotatef)

    glfw.init()
    window = glfw.create_window(1024, 768, "карта глубины", None, None)
    glfw.make_context_current(window)
    w, h = glfw.get_framebuffer_size(window)
    setup_gl(w, h)
    center, span = model_frame(vertices)

    rot_x, rot_y = 12.0, -8.0
    dist = 2.2 * span
    drag = [False, 0.0, 0.0]

    def on_button(win, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT:
            drag[0] = (action == glfw.PRESS)
            drag[1], drag[2] = glfw.get_cursor_pos(win)

    def on_move(win, x, y):
        nonlocal rot_x, rot_y
        if drag[0]:
            rot_y += (x - drag[1]) * 0.4
            rot_x += (y - drag[2]) * 0.4
            drag[1], drag[2] = x, y

    def on_scroll(win, dx, dy):
        nonlocal dist
        dist *= 0.9 if dy > 0 else 1.1

    def on_resize(win, w, h):
        if h > 0:
            setup_gl(w, h)

    glfw.set_mouse_button_callback(window, on_button)
    glfw.set_cursor_pos_callback(window, on_move)
    glfw.set_scroll_callback(window, on_scroll)
    glfw.set_framebuffer_size_callback(window, on_resize)

    while not glfw.window_should_close(window):
        if glfw.get_key(window, glfw.KEY_ESCAPE) == glfw.PRESS:
            break
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glTranslatef(0.0, 0.0, -dist)
        glRotatef(rot_x, 1.0, 0.0, 0.0)
        glRotatef(rot_y, 0.0, 1.0, 0.0)
        glTranslatef(-center[0], -center[1], -center[2])
        draw_mesh(vertices, triangles, normals)
        glfw.swap_buffers(window)
        glfw.poll_events()

    glfw.destroy_window(window)
    glfw.terminate()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--stl")
    p.add_argument("--screenshot")
    p.add_argument("--no-gui", action="store_true")
    args = p.parse_args()

    height, width, data = read_depth_map(args.input)
    vertices, triangles, normals = build_mesh(height, width, data)

    stl_path = args.stl or os.path.splitext(args.input)[0] + ".stl"
    export_stl_ascii(stl_path, vertices, triangles, normals)

    if args.screenshot:
        render_offscreen(vertices, triangles, normals, args.screenshot)
    if not args.no_gui:
        viewer(vertices, triangles, normals)


if __name__ == "__main__":
    main()
