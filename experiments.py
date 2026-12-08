"""Reproduce the six Part A experiments directly from the supplied ZIP archives.

No external optical-flow implementation is used. Run ``python experiments.py``
from any directory; pass --data-dir if the three input ZIPs live elsewhere.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import math
from pathlib import Path
import shutil
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from optical_flow import full_result, read_pnm

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "website"
DATASETS = {
    "synth": {"title": "Synthetic texture", "archive": "synth.zip",
              "frames": ["synth_000.pgm", "synth_001.pgm"], "windows": [9, 15]},
    "sphere": {"title": "Rotating sphere", "archive": "sphere.zip",
               "frames": ["sphere.0.ppm", "sphere.1.ppm"], "windows": [15, 21]},
    "corridor": {"title": "Oxford corridor", "archive": "corridor.zip",
                 "frames": ["bt.000.pgm", "bt.001.pgm"], "windows": [15, 21]},
}


def load_pair(dataset: str, data_dir: Path | str = ROOT.parent):
    """Return two normalized grayscale images and original RGB/gray images."""
    spec = DATASETS[dataset]
    buffers = []
    with zipfile.ZipFile(Path(data_dir) / spec["archive"]) as archive:
        for filename in spec["frames"]:
            matches = [n for n in archive.namelist()
                       if not n.startswith("__MACOSX/") and Path(n).name == filename]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {filename} in {spec['archive']}")
            buffers.append(archive.read(matches[0]))
    gray = [read_pnm(b) for b in buffers]
    original = [read_pnm(b, grayscale=False) for b in buffers]
    return gray, original


def png_bytes(array):
    pixels = np.clip(np.rint(array * 255), 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def summarize(result, first, second):
    valid = result["valid"]
    u, v = result["u"], result["v"]
    count = int(valid.sum())
    eligible = int(result["diagnostics"].get("eligible_count", 0))
    # The eligible count is also recoverable independently from derivative/window borders.
    if not eligible:
        eligible = int(result["diagnostics"].get("eligible_pixels", 0))
    stats = {"valid_count": count, "total_pixels": int(valid.size),
             "eligible_count": eligible,
             "valid_percent": 100.0 * count / valid.size,
             "eligible_percent": (100.0 * count / eligible if eligible else 0.0)}
    for name, values in (("median_u", u), ("median_v", v),
                         ("median_magnitude", np.hypot(u, v))):
        stats[name] = float(np.median(values[valid])) if count else None
    # Diagnostic: bilinear sampling of I2 at (x+u,y+v), not a motion accuracy metric.
    yy, xx = np.nonzero(valid)
    qx, qy = xx + u[valid], yy + v[valid]
    inside = (qx >= 0) & (qy >= 0) & (qx < first.shape[1] - 1) & (qy < first.shape[0] - 1)
    xx, yy, qx, qy = xx[inside], yy[inside], qx[inside], qy[inside]
    if len(xx):
        x0, y0 = np.floor(qx).astype(int), np.floor(qy).astype(int)
        fx, fy = qx - x0, qy - y0
        warped = ((1-fx)*(1-fy)*second[y0,x0] + fx*(1-fy)*second[y0,x0+1]
                  + (1-fx)*fy*second[y0+1,x0] + fx*fy*second[y0+1,x0+1])
        stats["brightness_rmse"] = float(np.sqrt(np.mean((warped-first[yy,xx])**2)))
        stats["unwarped_brightness_rmse"] = float(np.sqrt(np.mean((second[yy,xx]-first[yy,xx])**2)))
    else:
        stats["brightness_rmse"] = stats["unwarped_brightness_rmse"] = None
    return stats


def flow_payload(dataset, window, threshold, result, first, second):
    h, w = first.shape
    stride = max(5, round(min(h, w) / 22))
    vectors = []
    for y in range(stride // 2, h, stride):
        for x in range(stride // 2, w, stride):
            if result["valid"][y, x]:
                vectors.append([x, y, round(float(result["u"][y,x]), 6),
                                round(float(result["v"][y,x]), 6),
                                round(float(result["min_eigenvalue"][y,x]), 8)])
    stats = summarize(result, first, second)
    margin_x, margin_y = window[0]//2 + 1, window[1]//2 + 1
    stats["eligible_count"] = max(0, w-2*margin_x) * max(0, h-2*margin_y)
    stats["eligible_percent"] = (100*stats["valid_count"]/stats["eligible_count"]
                                 if stats["eligible_count"] else 0.0)
    return {"dataset": dataset, "width": w, "height": h, "window": list(window),
            "threshold": threshold, "sigma": 1.0, "stride": stride,
            "stats": stats, "vectors": vectors}


def make_plot(dataset, payload, image_bytes, stem: Path, *, title=None,
              heading="SYDE 671 / PART A / SINGLE-SCALE LK", algorithm="Lucas–Kanade",
              footer_note=None):
    """Write standalone SVG and PNG quiver plots with identical coordinates."""
    from html import escape
    size, xoff, yoff, side = 800, 64, 110, 672
    width, height = payload["width"], payload["height"]
    sx, sy = side / width, side / height
    magnification = 4
    title = title or f"{DATASETS[dataset]['title']} / {payload['window'][0]} x {payload['window'][1]}"
    data_uri = "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="880" viewBox="0 0 800 880" role="img" aria-labelledby="title desc">',
             f'<title id="title">{escape(title)} — {escape(algorithm)} quiver plot</title>',
             '<desc id="desc">Arrows show frame zero to frame one displacement; u right and v down. Invalid estimates are omitted. Arrow lengths are displayed at four times the estimated image displacement.</desc>',
             '<rect width="800" height="880" fill="white"/>',
             '<rect width="800" height="6" fill="#fbd54b"/>',
             '<g font-family="Arial,Helvetica,sans-serif" fill="#171717">',
             f'<text x="64" y="39" font-size="13" letter-spacing="2">{escape(heading)}</text>',
             f'<text x="64" y="79" font-size="29" font-weight="700">{escape(title)}</text>',
             f'<defs><clipPath id="scene"><rect x="{xoff}" y="{yoff}" width="{side}" height="{side}"/></clipPath></defs>',
             f'<image x="{xoff}" y="{yoff}" width="{side}" height="{side}" href="{data_uri}"/>',
             f'<rect x="{xoff}" y="{yoff}" width="{side}" height="{side}" fill="black" opacity="0.16"/>',
             '<g clip-path="url(#scene)" fill="none" stroke-linecap="round" stroke-linejoin="round">']
    canvas = Image.new("RGB", (size, 880), "white")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0,0,800,5), fill="#fbd54b")
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    bold_path = Path("C:/Windows/Fonts/arialbd.ttf")
    def font(n, bold=False):
        try:
            return ImageFont.truetype(str(bold_path if bold else font_path), n)
        except OSError:
            return ImageFont.load_default(size=n)
    draw.text((64,25), heading, fill="#171717", font=font(13))
    draw.text((64,55), title, fill="#171717", font=font(29, True))
    scene = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize((side,side), Image.Resampling.BILINEAR)
    scene = Image.blend(scene, Image.new("RGB", scene.size, "black"), .16)
    scene_draw = ImageDraw.Draw(scene)
    for x,y,u,v,_ in payload["vectors"]:
        px, py = x*sx, y*sy
        qx, qy = px+u*sx*magnification, py+v*sy*magnification
        length = math.hypot(qx-px,qy-py)
        if length < .25:
            continue
        angle = math.atan2(qy-py,qx-px)
        head = min(5, max(1.7, length*.35))
        ax, ay = qx-head*math.cos(angle-.48), qy-head*math.sin(angle-.48)
        bx, by = qx-head*math.cos(angle+.48), qy-head*math.sin(angle+.48)
        coordinates = [(px,py),(qx,qy),(ax,ay),(qx,qy),(bx,by)]
        svg_coords = " ".join(f"{a+xoff:.2f},{b+yoff:.2f}" for a,b in coordinates)
        parts.append(f'<polyline points="{svg_coords}" stroke="#111" stroke-width="3.3" opacity=".6"/>')
        parts.append(f'<polyline points="{svg_coords}" stroke="#fbd54b" stroke-width="1.5"/>')
        scene_draw.line(coordinates,fill="#171717",width=3)
        scene_draw.line(coordinates,fill="#fbd54b",width=1)
    canvas.paste(scene,(xoff,yoff))
    parts.append('</g>')
    for fraction in (0,.25,.5,.75,1):
        px, py = xoff+side*fraction, yoff+side*fraction
        xlabel = str(round((width-1)*fraction))
        ylabel = str(round((height-1)*fraction))
        parts.append(f'<text x="{px:.1f}" y="805" text-anchor="middle" font-size="13">{xlabel}</text>')
        parts.append(f'<text x="53" y="{py+4:.1f}" text-anchor="end" font-size="13">{ylabel}</text>')
        draw.text((px-8,790),xlabel,font=font(13),fill="#626262")
        draw.text((30,py-6),ylabel,font=font(13),fill="#626262")
    s = payload["stats"]
    note = footer_note or f"Valid {s['valid_percent']:.1f}% of image | threshold {payload['threshold']:g} | arrows x4"
    detail = f"Frame 0 to 1 | +u right, +v down | sample every {payload['stride']} px | axes: image pixels"
    parts += [f'<text x="64" y="838" font-size="15">{escape(note)}</text>',
              f'<text x="64" y="862" font-size="13" fill="#626262">{escape(detail)}</text>', '</g></svg>']
    draw.text((64,823),note,font=font(15),fill="#171717")
    draw.text((64,850),detail,font=font(12),fill="#626262")
    stem.with_suffix(".svg").write_text("\n".join(parts),encoding="utf-8")
    canvas.save(stem.with_suffix(".png"))


def write_report(manifest):
    lines = ["# SYDE 671 Assignment 5 — Part A: Single-scale Lucas–Kanade", "", "Ke Yang", "",
             "## Implementation", "",
             "I first convert the images to float64 grayscale and scale them to [0,1] using the maximum in the file header. For RGB, I use 0.299R + 0.587G + 0.114B. The corridor images are 16-bit, so I divide by 65535. I keep the same intensity scale between the two frames.", "",
             "I use Gaussian smoothing with sigma=1.0 before calculating the gradients to reduce the influence of noise. Then I calculate centered spatial differences on the average of the two smoothed frames, and subtract the first smoothed frame from the second for It. In each window, I solve A.T A [u,v] = -A.T It using sums of the gradient products. I use NumPy integral images to calculate these sums, then solve the 2x2 system directly.", "",
             "I set the smallest-eigenvalue threshold to 0.01. If a position fails this check or the matrix is numerically singular, I save its flow as NaN and leave it out of the plot. I also leave out positions where the full window and one extra derivative pixel do not fit inside the image. Positive u points right and positive v points down. I calculate the flow at the original image size, without a pyramid or iterative warping.", "",
             "## Required experiments", "",
             "I use the first two frames of each dataset, with threshold=0.01 and sigma=1.0. I enlarge the arrows 4 times so the small movements are easier to see. The saved NPZ files keep the original displacement values. In the table, valid pixels are counted as a percentage of the whole image, including the excluded borders.", "",
             "| Dataset | Window | Valid image pixels | Median u (px) | Median v (px) | Brightness RMSE |",
             "|---|---|---:|---:|---:|---:|"]
    for e in manifest["experiments"]:
        s=e["stats"]
        fmt=lambda v: "N/A" if v is None else f"{v:.4f}"
        lines.append(f"| {e['dataset']} | {e['window'][0]}x{e['window'][1]} | {s['valid_percent']:.1f}% | {fmt(s['median_u'])} | {fmt(s['median_v'])} | {fmt(s['brightness_rmse'])} |")
    lines += ["", "I also compare the brightness at I1(x,y) with I2(x+u,y+v), using bilinear interpolation and only valid positions that remain inside the second image. A smaller RMSE means the brightness matches better after applying the flow. I do not use ground-truth flow here, so this does not directly tell us how accurate the motion is. Different windows can also select different valid pixels.", "",
              "For SYNTH 9x9, the brightness RMSE drops from 0.0330 to 0.0138 after applying the flow. For SPHERE 15x15 it drops from 0.0210 to 0.0136, and for CORRIDOR 15x15 it drops from 0.1650 to 0.0929. The brightness match improves in all three examples, although the remaining difference is much larger for the corridor.", "",
              "## Results and limitations", ""]
    for dataset in manifest["datasets"]:
        lines += [f"### {dataset['title']}", "", dataset["observation"], ""]
    lines += ["## Why must A.T A have rank two?", "",
              "We need two independent constraints to solve for u and v. A flat region has almost no gradient, while a straight edge only gives information about motion across it. The motion along the edge is still unclear, which is the aperture problem. Therefore, A.T A needs rank 2. I use the smallest eigenvalue to check whether the weaker constraint is strong enough.", "",
              "## Small versus large windows", "",
              "A small window keeps local differences in motion, but noise and weak texture affect it more easily. A larger window uses more pixels and usually gives a more stable result, although it can include two objects moving differently. Also, I use sums in A.T A, so more pixels can pass the same threshold with a larger window. This does not necessarily mean the motion is more accurate.", "",
              "LK assumes that a point keeps roughly the same brightness and moves only a small distance between frames. Larger movement, objects covering each other, or changing reflections can break these assumptions. Therefore, passing the eigenvalue check alone cannot tell us whether the estimated motion is correct.", "",
              "## Reproduce", "", "```sh", "python -m pip install -r requirements.txt", "python experiments.py --data-dir ..", "python -m unittest discover -s tests -v", "python server.py", "```", "",
              "Open http://127.0.0.1:8765/#part-a. The combined page shows the six LK plots and concise explanations of implementation settings, dataset results, the rank-two requirement, and window-size tradeoffs. Part B follows below at http://127.0.0.1:8765/#part-b."]
    (ROOT / "PART_A_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def generate(data_dir=ROOT.parent):
    assets, results, downloads = WEB/"assets", WEB/"results", WEB/"downloads"
    for directory in (assets,results,downloads):
        directory.mkdir(parents=True, exist_ok=True)
    manifest = {"algorithm":"Single-scale Lucas–Kanade", "threshold":0.01,
                "sigma":1.0, "datasets":[], "experiments":[]}
    for dataset,spec in DATASETS.items():
        gray, original = load_pair(dataset,data_dir)
        h,w = gray[0].shape
        ds={"id":dataset,"title":spec["title"],"width":w,"height":h,
            "frames":spec["frames"],"windows":spec["windows"],"images":[]}
        for index,image in enumerate(gray):
            relative=f"assets/{dataset}-{index}.png"
            (WEB/relative).write_bytes(png_bytes(image))
            ds["images"].append(relative)
        for window in spec["windows"]:
            output=full_result(*gray,(window,window),threshold=0.01,sigma=1.0)
            payload=flow_payload(dataset,(window,window),0.01,output,*gray)
            name=f"{dataset}_{window}x{window}"
            (results/f"{name}.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf-8")
            np.savez_compressed(results/f"{name}.npz",u=output["u"],v=output["v"],
                                valid=output["valid"],min_eigenvalue=output["min_eigenvalue"],
                                window=np.array([window,window]),threshold=np.array(.01),sigma=np.array(1.0))
            make_plot(dataset,payload,png_bytes(gray[0]),results/name)
            manifest["experiments"].append({"id":f"{dataset}-{window}","dataset":dataset,
                "window":[window,window],"threshold":.01,"stats":payload["stats"],
                "plot":f"results/{name}.svg","png":f"results/{name}.png",
                "flow":f"results/{name}.json","npz":f"results/{name}.npz"})
            print(f"{name}: {payload['stats']}")
        own=[e for e in manifest["experiments"] if e["dataset"]==dataset]
        a,b=[e["stats"] for e in own]
        context={
            "synth":f"I observed that most arrows point down and to the left. With the 15x15 window, more arrows appear in areas with weak texture, and the valid pixels increase from {a['valid_percent']:.1f}% to {b['valid_percent']:.1f}%. This may be because the larger window includes more gradient information. The movement is small, so LK works reasonably well here.",
            "sphere":"The arrows on the sphere mainly point to the right, while many positions in the background have no arrows. This is because the stripes mostly change in one direction, so they give little information about motion along the stripes. The 21x21 window gives more valid points, but near the sphere's edge it may include both the sphere and the background.",
            "corridor":"The arrows spread out from the corridor center, but some near the walls and floor edges are long and irregular. The movement is larger here (median speed about 3.2 px), and objects at different depths move differently in the image. This may explain the less stable result. A larger window can also combine these different motions."
        }
        ds["observation"]=context[dataset]
        manifest["datasets"].append(ds)
    (assets/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding="utf-8")
    with (results/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        columns=["dataset","window","threshold",*manifest["experiments"][0]["stats"].keys()]
        writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader()
        for e in manifest["experiments"]:
            writer.writerow({"dataset":e["dataset"],"window":e["window"][0],"threshold":e["threshold"],**e["stats"]})
    write_report(manifest)
    shutil.copy2(ROOT/"optical_flow.py",downloads/"optical_flow.py")
    shutil.copy2(ROOT/"PART_A_REPORT.md",downloads/"part_a_report.md")
    with zipfile.ZipFile(downloads/"part_a_results.zip","w",zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(results.iterdir()):
            archive.write(file,"results/"+file.name)
        for file in (ROOT/"optical_flow.py",ROOT/"experiments.py",ROOT/"requirements.txt",ROOT/"PART_A_REPORT.md",
                     ROOT/"server.py",ROOT/"README.md",ROOT/"start.ps1"):
            archive.write(file,file.name)
        for name in ("horn_schunck.py", "part_b_experiments.py", "plot_insets.py", "PART_B_REPORT.md"):
            file = ROOT / name
            if file.is_file():
                archive.write(file, file.name)
        for file in sorted((ROOT/"tests").glob("test_*.py")):
            archive.write(file,"tests/"+file.name)
        # Include the runnable viewer source, but never recursively zip the ZIP itself.
        for file in sorted(WEB.rglob("*")):
            if file.is_file() and file.suffix not in (".zip", ".tmp"):
                archive.write(file,"website/"+file.relative_to(WEB).as_posix())
    return manifest


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=ROOT.parent)
    args=parser.parse_args()
    generate(args.data_dir)
