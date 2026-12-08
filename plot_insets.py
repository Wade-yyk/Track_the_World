"""Add honest, spatially enlarged detail views beside the six existing HS SVGs.

The original 800x880 plot is reused without changing its image, arrows, footer
or legend. A second <use> of that SAME vector artwork is uniformly transformed
and clipped to a 288px square. Consequently image pixels, arrow shafts, heads
and stroke widths all enlarge together. There is no separate arrow multiplier.

Both lambda settings use the same sampled grid point, source rectangle and
zoom for each dataset. This module only reads the existing JSON/SVG artifacts;
it does not recompute flow or modify the original figures or dense arrays.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "website"
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
CANVAS = {"width": 1160, "height": 880}
SCENE = {"x": 64, "y": 110, "side": 672}
PANE = {"x": 840, "y": 204, "side": 288}
SPECS = {
    "synth": {"target": (63, 63), "crop_side": 48},
    "sphere": {"target": (166, 40), "crop_side": 24},
    "corridor": {"target": (126, 126), "crop_side": 24},
}
TAGS = ("0p01", "150")


def _element(name, attributes=None, text=None):
    element = ET.Element(f"{{{SVG}}}{name}", attributes or {})
    element.text = text
    return element


def _number(value):
    return f"{value:.9f}".rstrip("0").rstrip(".")


def _namespace_ids(source, prefix):
    """Keep the reused source artwork's IDs unique within the new document."""
    replacements = {element.get("id"): prefix + element.get("id")
                    for element in source.iter() if element.get("id")}
    for element in source.iter():
        for key, value in list(element.attrib.items()):
            if key == "id":
                element.set(key, replacements[value])
            elif key == "aria-labelledby":
                element.set(key, " ".join(replacements.get(token, token) for token in value.split()))
            else:
                for old, new in replacements.items():
                    value = value.replace(f"url(#{old})", f"url(#{new})")
                    if value == "#" + old:
                        value = "#" + new
                element.set(key, value)


def _arrow_geometry(vector, width, height):
    """Exactly mirror the original make_plot shaft/head geometry (arrows x4)."""
    x, y, u, v = map(float, vector[:4])
    px = SCENE["x"] + x * SCENE["side"] / width
    py = SCENE["y"] + y * SCENE["side"] / height
    qx = px + u * SCENE["side"] / width * 4
    qy = py + v * SCENE["side"] / height * 4
    length = math.hypot(qx - px, qy - py)
    if length < 0.25:
        raise ValueError("Selected target is omitted by the original plot's minimum glyph length.")
    angle = math.atan2(qy - py, qx - px)
    head = min(5.0, max(1.7, length * 0.35))
    points = [(px, py), (qx, qy),
              (qx - head * math.cos(angle - 0.48), qy - head * math.sin(angle - 0.48)),
              (qx - head * math.cos(angle + 0.48), qy - head * math.sin(angle + 0.48))]
    # The original dark outline has width3.3 and round joins/caps. Include
    # its full extent, not only the geometric centerlines, in the source ROI.
    half_stroke = 3.3 / 2
    bounds = [min(p[0] for p in points) - half_stroke,
              min(p[1] for p in points) - half_stroke,
              max(p[0] for p in points) + half_stroke,
              max(p[1] for p in points) + half_stroke]
    return {"tail": [px, py], "tip": [qx, qy], "points": [list(p) for p in points],
            "bounds": bounds}


def _shared_crop(geometries, requested_side):
    left = min(geometry["bounds"][0] for geometry in geometries)
    top = min(geometry["bounds"][1] for geometry in geometries)
    right = max(geometry["bounds"][2] for geometry in geometries)
    bottom = max(geometry["bounds"][3] for geometry in geometries)
    # Retain the requested magnification unless an arrow actually needs a
    # larger field of view. A little margin also protects its round stroke.
    side = max(float(requested_side), math.ceil((max(right - left, bottom - top) + 4) / 4) * 4)
    x = (left + right - side) / 2
    y = (top + bottom - side) / 2
    x = min(max(x, SCENE["x"]), SCENE["x"] + SCENE["side"] - side)
    y = min(max(y, SCENE["y"]), SCENE["y"] + SCENE["side"] - side)
    for geometry in geometries:
        bounds = geometry["bounds"]
        if not (x <= bounds[0] and y <= bounds[1] and bounds[2] <= x + side and bounds[3] <= y + side):
            raise ValueError("Target arrow cannot fit entirely inside the source scene crop.")
    return {"x": x, "y": y, "width": side, "height": side}


def _check_svg(root):
    identifiers = [element.get("id") for element in root.iter() if element.get("id")]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Generated inset SVG contains duplicate IDs.")
    identifiers = set(identifiers)
    for element in root.iter():
        for attribute, value in element.attrib.items():
            for reference in re.findall(r"url\(#([^)]*)\)", value):
                if reference not in identifiers:
                    raise ValueError(f"Unresolved SVG reference: {reference}")
            if attribute.endswith("href") and value.startswith("#") and value[1:] not in identifiers:
                raise ValueError(f"Unresolved SVG href: {value}")


def _write_detail(source_path, destination, target, vector, crop, geometry):
    original = ET.parse(source_path).getroot()
    if original.get("viewBox") != "0 0 800 880":
        raise ValueError(f"Unexpected original plot viewBox: {source_path}")
    prefix = source_path.stem + "__"
    _namespace_ids(original, prefix)
    zoom = PANE["side"] / crop["width"]
    matrix = [zoom, 0.0, 0.0, zoom,
              PANE["x"] - crop["x"] * zoom, PANE["y"] - crop["y"] * zoom]
    root = _element("svg", {
        "width": str(CANVAS["width"]), "height": str(CANVAS["height"]),
        "viewBox": f"0 0 {CANVAS['width']} {CANVAS['height']}", "role": "img",
        "aria-labelledby": prefix + "detail_title " + prefix + "detail_desc",
    })
    root.append(_element("title", {"id": prefix + "detail_title"},
                         "Horn-Schunck optical flow with a spatially enlarged local view"))
    root.append(_element("desc", {"id": prefix + "detail_desc"},
                         f"The original plot is unchanged at left. A source rectangle encloses the sampled "
                         f"arrow at image grid ({target[0]}, {target[1]}). The right-hand view enlarges "
                         f"that same image crop and all its arrows uniformly by {zoom:g}. "
                         "A dashed leader connects the rectangle to the enlarged view. "
                         "Both lambda settings use the same sampled location and source crop."))
    root.append(_element("rect", {"width": str(CANVAS["width"]), "height": str(CANVAS["height"]),
                                  "fill": "white"}))
    definitions = _element("defs")
    base_id, clip_id = prefix + "original_artwork", prefix + "zoom_clip"
    base = _element("g", {"id": base_id})
    for child in original:
        base.append(copy.deepcopy(child))
    definitions.append(base)
    clip = _element("clipPath", {"id": clip_id, "clipPathUnits": "userSpaceOnUse"})
    clip.append(_element("rect", {"x": str(PANE["x"]), "y": str(PANE["y"]),
                                  "width": str(PANE["side"]), "height": str(PANE["side"])}))
    definitions.append(clip)
    root.append(definitions)
    root.append(_element("use", {"href": "#" + base_id, "data-view": "unchanged-original"}))

    # A dashed, non-arrowed leader is visually distinct from measured motion.
    # White halos keep both the line and its source rectangle visible on the
    # original grayscale image without redrawing any original glyphs.
    line = {"x1": _number(crop["x"] + crop["width"]),
            "y1": _number(crop["y"] + crop["height"] / 2),
            "x2": str(PANE["x"]), "y2": str(PANE["y"] + PANE["side"] / 2),
            "fill": "none", "stroke-dasharray": "8 7", "stroke-linecap": "round"}
    root.append(_element("line", {**line, "stroke": "white", "stroke-width": "5.5"}))
    root.append(_element("line", {**line, "stroke": "#363636", "stroke-width": "2.5"}))
    roi = {"x": _number(crop["x"]), "y": _number(crop["y"]),
           "width": _number(crop["width"]), "height": _number(crop["height"]), "fill": "none"}
    root.append(_element("rect", {**roi, "stroke": "white", "stroke-width": "7",
                                  "data-overlay": "source-roi-halo"}))
    root.append(_element("rect", {**roi, "stroke": "#d09a12", "stroke-width": "3.5",
                                  "data-overlay": "source-roi"}))

    text_style = {"font-family": "Arial,Helvetica,sans-serif", "fill": "#171717"}
    root.append(_element("text", {**text_style, "x": str(PANE["x"]), "y": "137",
                                  "font-size": "36", "font-weight": "700"}, "LOCAL ZOOM"))
    root.append(_element("text", {**text_style, "x": str(PANE["x"]), "y": "181",
                                  "font-size": "36", "font-weight": "700"}, f"×{zoom:g} spatial"))
    enlarged = _element("g", {"clip-path": f"url(#{clip_id})"})
    enlarged.append(_element("use", {"href": "#" + base_id,
                                      "transform": "matrix(" + " ".join(_number(v) for v in matrix) + ")",
                                      "data-view": "uniform-spatial-crop"}))
    root.append(enlarged)
    root.append(_element("rect", {"x": str(PANE["x"]), "y": str(PANE["y"]),
                                  "width": str(PANE["side"]), "height": str(PANE["side"]),
                                  "fill": "none", "stroke": "#d09a12", "stroke-width": "2.5"}))
    for y, text in ((540, f"Grid ({target[0]}, {target[1]})"),
                    (582, "Image and arrows"), (619, "enlarged together.")):
        root.append(_element("text", {**text_style, "x": str(PANE["x"]), "y": str(y),
                                      "font-size": "28"}, text))
    _check_svg(root)
    ET.ElementTree(root).write(destination, encoding="utf-8", xml_declaration=True)
    # Reparse the delivered file as well, so verification covers serialization.
    saved = ET.parse(destination).getroot()
    _check_svg(saved)
    if saved.get("viewBox") != "0 0 1160 880":
        raise ValueError("Generated detail SVG has an incorrect aspect ratio.")
    return {"zoom": zoom, "transform": matrix}


def generate_insets(web_dir: str | Path = WEB) -> dict:
    """Generate all six *_detail.svg artifacts and shared-crop QA metadata."""
    web = Path(web_dir)
    results = web / "results"
    assets = web / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    metadata = {"version": 1, "canvas": CANVAS, "scene": SCENE, "zoom_pane": PANE,
                "original_arrow_magnification": 4, "datasets": {}, "experiments": []}
    for dataset, specification in SPECS.items():
        records = []
        vector_maps = []
        for tag in TAGS:
            stem = f"hs_{dataset}_lambda{tag}"
            payload = json.loads((results / f"{stem}.json").read_text(encoding="utf-8"))
            vectors = {tuple(vector[:2]): vector for vector in payload["vectors"]}
            records.append((stem, payload))
            vector_maps.append(vectors)
        common = set(vector_maps[0]) & set(vector_maps[1])
        if not common:
            raise ValueError(f"No shared sampled target for {dataset}.")
        requested = specification["target"]
        target = min(common, key=lambda point: ((point[0] - requested[0]) ** 2
                                                + (point[1] - requested[1]) ** 2, point))
        geometries = [_arrow_geometry(vector_map[target], payload["width"], payload["height"])
                      for vector_map, (_, payload) in zip(vector_maps, records)]
        crop = _shared_crop(geometries, specification["crop_side"])
        zoom = PANE["side"] / crop["width"]
        metadata["datasets"][dataset] = {"target_grid": list(target), "source_roi": crop,
                                          "zoom": zoom}
        for index, (stem, payload) in enumerate(records):
            source = results / f"{stem}.svg"
            destination = results / f"{stem}_detail.svg"
            vector = vector_maps[index][target]
            view = _write_detail(source, destination, target, vector, crop, geometries[index])
            metadata["experiments"].append({
                "dataset": dataset, "smoothness": payload["smoothness"],
                "source_plot": f"results/{source.name}", "detail_plot": f"results/{destination.name}",
                "target_grid": list(target), "target_flow": list(vector[2:4]),
                "source_roi": dict(crop), "arrow_geometry": geometries[index], **view,
            })
    (assets / "flow_insets.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-dir", type=Path, default=WEB)
    arguments = parser.parse_args()
    metadata = generate_insets(arguments.web_dir)
    print(json.dumps({"detail_plots": len(metadata["experiments"]),
                      "dataset_zoom": {key: value["zoom"] for key, value in metadata["datasets"].items()}},
                     indent=2))
