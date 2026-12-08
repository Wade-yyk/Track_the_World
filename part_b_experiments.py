"""Reproduce Part B: three image pairs, each with lambda=0.01 and lambda=150.

Lambda multiplies the four-neighbor squared-difference term exactly as in the
assignment. Images stay in [0,1]. No window-size or LK eigenvalue test is used.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from experiments import ROOT, WEB, DATASETS, load_pair, make_plot, png_bytes, summarize
from horn_schunck import full_result

LAMBDAS = (0.01, 150.0)
MAX_ITERATIONS = 4000
TOLERANCE = 1e-6
OBSERVATIONS = {
    "synth": "I observed that the arrows mostly point down and to the left with both settings. With lambda=0.01, their directions and lengths still change across the image. With lambda=150, they become almost the same everywhere. This is because the stronger smoothness term removes more of the local differences in motion.",
    "sphere": "With lambda=0.01, the rightward motion on the sphere is easier to see. There are also arrows in the background because HS uses information from neighboring pixels. With lambda=150, the arrows are much shorter and nearly the same across the sphere and background, so the local differences from rotation are mostly lost.",
    "corridor": "With lambda=0.01, the arrows spread out from the corridor center, although some near the floor and walls are still irregular. With lambda=150, the arrows become nearly uniform and no longer show this pattern clearly. The stronger smoothing combines regions at different depths. The larger displacement also makes the small-motion assumption less suitable here.",
}


def lambda_tag(value):
    return f"{value:g}".replace(".", "p")


def payload_for(dataset, smoothness, result, first, second):
    height, width = first.shape
    stride = max(5, round(min(height, width) / 22))
    vectors = [[x, y, float(result["u"][y, x]), float(result["v"][y, x]), 0]
               for y in range(stride // 2, height, stride)
               for x in range(stride // 2, width, stride)
               if result["valid"][y, x]]
    stats = summarize(result, first, second)
    stats["eligible_count"] = height * width
    stats["eligible_percent"] = 100.0 * stats["valid_count"] / (height * width)
    u, v = result["u"], result["v"]
    edge_count = height * (width - 1) + (height - 1) * width
    difference_energy = sum(float(np.sum(np.diff(field, axis=axis)**2))
                            for field in (u, v) for axis in (0, 1))
    stats["neighbor_difference_rms"] = float(np.sqrt(difference_energy / (2 * edge_count)))
    return {"dataset": dataset, "algorithm": "Horn–Schunck", "width": width,
            "height": height, "smoothness": smoothness, "sigma": 1.0,
            "stride": stride, "stats": stats,
            "solver": result["diagnostics"], "vectors": vectors}


def write_report(manifest):
    lines = ["# SYDE 671 Assignment 5 — Part B: Horn–Schunck", "", "Ke Yang", "",
             "## Implementation settings", "",
             "I use the same first two frames and grayscale normalization as Part A. I keep the intensities in [0,1] and use Gaussian smoothing with sigma=1.0. I calculate spatial gradients on the average of the two smoothed frames, using centered differences inside the image and one-sided differences at the outermost pixels. It is the second smoothed frame minus the first.", "",
             "I minimize E = sum((Ix*u + Iy*v + It)^2) + lambda*sum((neighbor differences of u and v)^2). I count each horizontal and vertical edge once. Lambda multiplies this term directly, without being squared. I start with the suggested lambda=150 and also use lambda=0.01 to compare weaker smoothing.", "",
             "I solve the resulting linear system with a matrix-free preconditioned conjugate-gradient method, starting from zero flow. The preconditioner uses the mean gradient tensor and a cosine transform for the four-neighbor Laplacian. This makes the linear solve faster without changing the energy. I stop when the relative linear residual is at most 1e-6, with a limit of 4000 iterations. At the image edges I only use neighbors inside the image, which gives a natural no-flux boundary. Every pixel receives an estimate; there is no local window or LK eigenvalue threshold. Arrows are displayed at 4 times their estimated length, with +u right and +v down.", "",
             "I also add a local zoom beside each HS plot so the short arrows are easier to see. The box and connecting line show the selected region. The inset enlarges the image and its arrows together: 6 times for SYNTH and 12 times for SPHERE and CORRIDOR. Both lambda settings use the same region and zoom for each dataset. The saved flow values are unchanged.", "",
             "## Results and observations", "",
             "| Dataset | Lambda | Iterations | Relative residual | Median u (px) | Median v (px) | Neighbor difference RMS | Brightness RMSE |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for experiment in manifest["experiments"]:
        s, solver = experiment["stats"], experiment["solver"]
        fmt = lambda value: "N/A" if value is None else f"{value:.5f}"
        lines.append(f"| {experiment['dataset']} | {experiment['smoothness']:g} | {solver['iterations']} | {solver['relative_residual']:.2e} | {fmt(s['median_u'])} | {fmt(s['median_v'])} | {fmt(s['neighbor_difference_rms'])} | {fmt(s['brightness_rmse'])} |")
    most_iterations = max(e["solver"]["iterations"] for e in manifest["experiments"])
    worst_residual = max(e["solver"]["relative_residual"] for e in manifest["experiments"])
    lines += ["", f"All six runs reach the stopping tolerance. The largest iteration count is {most_iterations}, and the largest relative residual is {worst_residual:.2e}.", "",
              "Neighbor difference RMS measures how much the estimated components change between adjacent pixels. Brightness RMSE compares I1(x,y) with bilinearly sampled I2(x+u,y+v) at positions inside the second image. I do not use ground-truth flow, so these values do not measure endpoint accuracy.", ""]
    for dataset in manifest["datasets"]:
        lines += [f"### {dataset['title']}", "", dataset["observation"], ""]
    lines += ["## How the smoothness term helps", "",
              "With LK, a flat region or a straight edge may not provide enough information for a local estimate. HS also uses the surrounding motion, so information can spread into these regions. We solve both flow components over the whole image. However, a smooth estimate can still be wrong, especially where two objects move differently.", "",
              "## Smoothness tradeoffs", "",
              "With a smaller lambda, the flow can follow more local changes, but noisy or weak image gradients can also affect it more easily. A larger lambda makes neighboring estimates more similar. This gives a smoother result, although it can blur the boundary between different motions. Since I normalize the images to [0,1], lambda=150 is a very strong smoothing choice. I keep it as the suggested baseline and show lambda=0.01 alongside it.", "",
              "## Reproduce", "", "```sh", "python -m pip install -r requirements.txt", "python part_b_experiments.py --data-dir ..", "python -m unittest discover -s tests -v", "python server.py", "```", "",
              "Open http://127.0.0.1:8765/#part-b. Part A and Part B are shown together on one continuous page. The six HS plots, dense flow arrays, statistics, implementation and report are included in the Part B download package."]
    (ROOT / "PART_B_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def package_downloads():
    downloads = WEB / "downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "horn_schunck.py", downloads / "horn_schunck.py")
    shutil.copy2(ROOT / "PART_B_REPORT.md", downloads / "part_b_report.md")
    target = downloads / "part_b_results.zip"
    temporary = downloads / "part_b_results.zip.tmp"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted((WEB / "results").glob("hs_*")):
            archive.write(file, "results/" + file.name)
        for filename in ("horn_schunck.py", "part_b_experiments.py", "plot_insets.py", "optical_flow.py",
                         "experiments.py", "server.py", "start.ps1", "requirements.txt",
                         "README.md", "PART_A_REPORT.md", "PART_B_REPORT.md"):
            file = ROOT / filename
            if file.is_file():
                archive.write(file, filename)
        for file in sorted((ROOT / "tests").glob("test_*.py")):
            archive.write(file, "tests/" + file.name)
        for file in sorted(WEB.rglob("*")):
            if file.is_file() and file.suffix not in (".zip", ".tmp"):
                archive.write(file, "website/" + file.relative_to(WEB).as_posix())
    temporary.replace(target)


def generate(data_dir=ROOT.parent):
    assets, results = WEB / "assets", WEB / "results"
    assets.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    manifest = {"algorithm": "Horn–Schunck", "lambdas": list(LAMBDAS), "sigma": 1.0,
                "tolerance": TOLERANCE, "max_iterations": MAX_ITERATIONS,
                "datasets": [], "experiments": []}
    for dataset, spec in DATASETS.items():
        gray, _ = load_pair(dataset, data_dir)
        height, width = gray[0].shape
        ds = {"id": dataset, "title": spec["title"], "frames": spec["frames"],
              "width": width, "height": height, "observation": OBSERVATIONS[dataset]}
        manifest["datasets"].append(ds)
        for smoothness in LAMBDAS:
            print(f"Computing HS {dataset}, lambda={smoothness:g}...", flush=True)
            result = full_result(*gray, smoothness=smoothness, sigma=1.0,
                                 max_iterations=MAX_ITERATIONS, tolerance=TOLERANCE)
            diagnostics = result["diagnostics"]
            if not diagnostics["converged"]:
                raise RuntimeError(f"HS {dataset}, lambda={smoothness:g} did not converge: {diagnostics}")
            payload = payload_for(dataset, smoothness, result, *gray)
            stem = f"hs_{dataset}_lambda{lambda_tag(smoothness)}"
            (results / f"{stem}.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
            np.savez_compressed(results / f"{stem}.npz", u=result["u"], v=result["v"],
                                valid=result["valid"], smoothness=np.array(smoothness),
                                sigma=np.array(1.0))
            footer = f"lambda {smoothness:g} | {diagnostics['iterations']} CG iterations | arrows x4"
            make_plot(dataset, payload, png_bytes(gray[0]), results / stem,
                      title=f"{spec['title']} / lambda {smoothness:g}",
                      heading="SYDE 671 / PART B / HORN-SCHUNCK", algorithm="Horn–Schunck",
                      footer_note=footer)
            experiment = {"id": stem, "dataset": dataset, "smoothness": smoothness,
                          "stats": payload["stats"], "solver": diagnostics,
                          "plot": f"results/{stem}.svg", "png": f"results/{stem}.png",
                          "flow": f"results/{stem}.json", "npz": f"results/{stem}.npz"}
            manifest["experiments"].append(experiment)
            print(json.dumps({"dataset": dataset, "lambda": smoothness,
                              "iterations": diagnostics["iterations"],
                              "residual": diagnostics["relative_residual"],
                              "stats": payload["stats"]}), flush=True)
    from plot_insets import generate_insets
    manifest["insets"] = generate_insets()
    (assets / "part_b_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    solver_columns = ["iterations", "converged", "relative_residual", "initial_energy", "final_energy"]
    stat_columns = list(manifest["experiments"][0]["stats"])
    with (results / "hs_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "smoothness", *solver_columns, *stat_columns])
        writer.writeheader()
        for experiment in manifest["experiments"]:
            writer.writerow({"dataset": experiment["dataset"], "smoothness": experiment["smoothness"],
                             **{key: experiment["solver"][key] for key in solver_columns},
                             **experiment["stats"]})
    write_report(manifest)
    package_downloads()
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    generate(args.data_dir)
