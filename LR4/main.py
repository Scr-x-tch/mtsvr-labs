"""Лабораторная работа 4 "Формирование изображения трехмерной поверхности".

Вариант 6: язык Python; модели отражения - Ламберта, Фонга-Блинна,
Торренса-Сперроу; вывод изображения - попиксельно в Canvas.

Программа считывает карту глубины из бинарного файла, строит
полигональную оболочку, экспортирует ее в файл выбранного формата
(stl / obj / ply) и формирует изображение оболочки с освещением по
выбранной модели отражения. Все параметры задаются в файле
конфигурации формата JSON.

Запуск:  python main.py [config.json] [--bmp out.bmp] [--no-gui]
"""

import argparse
import json
import sys

import numpy as np

import exporters
from depthmap import read_depth_map
from mesh import build_mesh, vertex_normals
from renderer import render
from viewer import save_bmp, show_canvas


def load_config(path):
    """Читает файл конфигурации JSON и проверяет обязательные поля."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    for section in ("input", "output", "reflection_model", "light",
                    "camera"):
        if section not in cfg:
            raise ValueError("в файле %s нет раздела %r" % (path, section))
    if cfg["reflection_model"].get("type") not in \
            ("lambert", "phong_blinn", "torrance_sparrow"):
        raise ValueError("reflection_model.type должен быть одним из: "
                         "lambert, phong_blinn, torrance_sparrow")
    if cfg["output"].get("format") not in exporters.FORMATS:
        raise ValueError("output.format должен быть одним из: %s"
                         % ", ".join(exporters.FORMATS))
    return cfg


def main():
    p = argparse.ArgumentParser(description="ЛР4 - формирование "
                                "изображения трехмерной поверхности")
    p.add_argument("config", nargs="?", default="config.json",
                   help="файл конфигурации JSON")
    p.add_argument("--model", choices=("lambert", "phong_blinn",
                                       "torrance_sparrow"),
                   help="переопределить модель отражения из JSON")
    p.add_argument("--bmp", metavar="FILE",
                   help="дополнительно сохранить изображение в .bmp")
    p.add_argument("--no-gui", action="store_true",
                   help="не открывать окно Canvas")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg["reflection_model"]["type"] = args.model

    # 1. чтение карты глубины
    height, width, data = read_depth_map(cfg["input"]["file_name"])

    # 2. построение оболочки и нормалей в вершинах
    vertices, triangles, face_normals = build_mesh(height, width, data)
    vnormals = vertex_normals(vertices, triangles, face_normals)

    # 3. экспорт оболочки в файл заданного формата
    exporters.export(cfg["output"]["file_name"], cfg["output"]["format"],
                     vertices, triangles, face_normals)

    # 4. формирование изображения и вывод в Canvas / .bmp
    canvas_cfg = cfg.get("canvas", {})
    image = render(vertices, triangles, vnormals, cfg,
                   canvas_cfg.get("width", 960),
                   canvas_cfg.get("height", 720))
    model = cfg["reflection_model"]["type"]
    print("изображение сформировано (модель отражения: %s)" % model)

    if args.bmp:
        save_bmp(image, args.bmp)
    if not args.no_gui:
        show_canvas(image, title="ЛР4 вариант 6 - %s" % model)


if __name__ == "__main__":
    sys.exit(main())
