"""Вывод сформированного изображения в Canvas и сохранение в .bmp.

Изображение, сформированное программным конвейером (renderer.py),
выводится попиксельно в виджет Canvas библиотеки Tkinter (формат
вывода по варианту 6) и может быть сохранено в файл .bmp.
"""

import numpy as np
from PIL import Image


def save_bmp(image, path):
    """Сохраняет массив пикселей в файл формата .bmp."""
    Image.fromarray(image).save(path)
    print("изображение сохранено в %s" % path)


def show_canvas(image, title="ЛР4 - формирование изображения"):
    """Выводит изображение попиксельно в Canvas (Tkinter).

    Возвращает ссылку на окно для возможности снятия снимка экрана;
    окно закрывается клавишей Esc или крестиком.
    """
    import tkinter as tk

    h, w = image.shape[:2]
    root = tk.Tk()
    root.title(title)
    canvas = tk.Canvas(root, width=w, height=h, highlightthickness=0)
    canvas.pack()

    # попиксельный перенос буфера кадра в изображение на Canvas
    photo = tk.PhotoImage(width=w, height=h)
    rows = ["{" + " ".join("#%02x%02x%02x" % tuple(px) for px in row) + "}"
            for row in image]
    photo.put(" ".join(rows))
    canvas.create_image(0, 0, anchor="nw", image=photo)

    root.bind("<Escape>", lambda e: root.destroy())
    root.mainloop()


def grab_window(image, title, shot_path):
    """Открывает Canvas, делает снимок окна программы и закрывает его.

    Используется для автоматического получения скриншота окна
    программы для отчета.
    """
    import tkinter as tk

    from PIL import ImageGrab

    try:  # координаты окна и снимок экрана должны быть в одних пикселях
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    h, w = image.shape[:2]
    root = tk.Tk()
    root.title(title)
    canvas = tk.Canvas(root, width=w, height=h, highlightthickness=0)
    canvas.pack()
    photo = tk.PhotoImage(width=w, height=h)
    rows = ["{" + " ".join("#%02x%02x%02x" % tuple(px) for px in row) + "}"
            for row in image]
    photo.put(" ".join(rows))
    canvas.create_image(0, 0, anchor="nw", image=photo)
    # окно по центру экрана
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    root.geometry("+%d+%d" % (max(0, (sw - w) // 2), max(0, (sh - h) // 2)))
    root.update()

    x, y = root.winfo_rootx(), root.winfo_rooty()
    box = (x, y, x + root.winfo_width(), y + root.winfo_height())
    root.after(400, lambda: (ImageGrab.grab(box).save(shot_path),
                             root.destroy()))
    root.mainloop()
    print("снимок окна сохранен в %s" % shot_path)
