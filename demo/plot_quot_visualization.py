"""Render previously exported QUOT responses without running the model.

Plot classes in columns, before/after responses in rows, and GT on the right.
Save the comparison figure and separate heatmap panels without image overlays.

Example:
    python demo/plot_quot_visualization.py \
        --input-dir /path/to/quot_exports \
        --output /path/to/quot_before_after.png

Each map is independently normalized: colors show spatial contrast within a
map, not absolute response magnitudes across maps.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "Nimbus Roman",
            "DejaVu Serif",
        ],
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot exported QUOT query maps.")
    parser.add_argument(
        "--input-dir", required=True,
        help="Directory produced by export_quot_visualization.py.",
    )
    parser.add_argument("--output", required=True, help="Output matrix PNG or PDF path.")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--cmap", default="plasma")
    parser.add_argument(
        "--panel-dir",
        default=None,
        help="Clean-panel directory. Defaults to <output-stem>_panels.",
    )
    parser.add_argument(
        "--max-classes",
        type=int,
        default=None,
        help="Optional maximum number of queried classes to plot.",
    )
    return parser.parse_args()


def load_tensor(path: Path) -> np.ndarray:
    try:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected a tensor in {path}, got {type(tensor).__name__}")
    array = tensor.detach().float().cpu().numpy()
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D map in {path}, got shape {array.shape}")
    return np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)


def load_manifest(input_dir: Path) -> dict:
    path = input_dir / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing export manifest: {path}")
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format_version") != 2:
        raise ValueError(
            "This export uses the old per-class GT format. Re-run "
            "export_quot_visualization.py before plotting."
        )
    if not manifest.get("queries"):
        raise ValueError(f"Manifest contains no class queries: {path}")
    return manifest


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("._") or "class"


def style_axis(axis) -> None:
    axis.set_box_aspect(1)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def save_heatmap_panel(
    array: np.ndarray,
    output_path: Path,
    cmap: str,
    dpi: int,
) -> None:
    figure = plt.figure(figsize=(2.56, 2.56), dpi=dpi)
    axis = figure.add_axes([0, 0, 1, 1])
    axis.imshow(
        array,
        cmap=cmap,
        vmin=0,
        vmax=1,
        interpolation="bilinear",
        origin="upper",
    )
    axis.axis("off")
    figure.savefig(output_path, dpi=dpi, facecolor="white")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    manifest = load_manifest(input_dir)
    queries = manifest["queries"]
    if args.max_classes is not None:
        if args.max_classes <= 0:
            raise ValueError("--max-classes must be positive.")
        queries = queries[: args.max_classes]

    records = []
    for query_index, query in enumerate(queries):
        records.append(
            {
                "query": query,
                "before": load_tensor(input_dir / query["before_map_file"]),
                "after": load_tensor(input_dir / query["after_map_file"]),
                "panel_stem": f"{query_index:02d}_{safe_slug(query['class_name'])}",
            }
        )

    class_count = len(records)
    figure = plt.figure(figsize=(max(8.4, 1.85 * (class_count + 2)), 4.1))
    grid = figure.add_gridspec(
        2,
        class_count + 1,
        width_ratios=[1.0] * class_count + [2.02],
        wspace=0.025,
        hspace=0.008,
    )
    axes = np.empty((2, class_count), dtype=object)
    for row in range(2):
        for column in range(class_count):
            axes[row, column] = figure.add_subplot(grid[row, column])
    gt_axis = figure.add_subplot(grid[:, -1])
    for column, record in enumerate(records):
        query = record["query"]
        axes[0, column].imshow(
            record["before"],
            cmap=args.cmap,
            vmin=0,
            vmax=1,
            interpolation="bilinear",
            origin="upper",
        )
        axes[1, column].imshow(
            record["after"],
            cmap=args.cmap,
            vmin=0,
            vmax=1,
            interpolation="bilinear",
            origin="upper",
        )
        title = textwrap.fill(
            query["class_name"].replace("/", "/\n"),
            width=16,
            break_long_words=False,
            break_on_hyphens=False,
        )
        axes[0, column].set_title(
            title,
            fontsize=13,
            fontstyle="italic",
            pad=8,
        )
        style_axis(axes[0, column])
        style_axis(axes[1, column])

    axes[0, 0].set_ylabel("Before QUOT", fontsize=14, labelpad=10)
    axes[1, 0].set_ylabel("After QUOT", fontsize=14, labelpad=10)
    gt_axis.imshow(
        plt.imread(input_dir / manifest["ground_truth_file"]),
        origin="upper",
    )
    gt_axis.set_title("Ground Truth", fontsize=14, pad=8)
    style_axis(gt_axis)
    figure.subplots_adjust(left=0.075, right=0.995, bottom=0.02, top=0.86)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    if output_path.suffix.lower() != ".pdf":
        figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)

    panel_dir = (
        Path(args.panel_dir).expanduser().resolve()
        if args.panel_dir
        else output_path.parent / f"{output_path.stem}_panels"
    )
    panel_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(input_dir / manifest["image_file"], panel_dir / "image.png")
    shutil.copy2(
        input_dir / manifest["ground_truth_file"],
        panel_dir / "ground_truth.png",
    )
    plotted_queries = []
    for record in records:
        query = record["query"]
        before_panel = f"before_{record['panel_stem']}.png"
        after_panel = f"after_{record['panel_stem']}.png"
        save_heatmap_panel(record["before"], panel_dir / before_panel, args.cmap, args.dpi)
        save_heatmap_panel(record["after"], panel_dir / after_panel, args.cmap, args.dpi)
        plotted_queries.append(
            {
                "class_name": query["class_name"],
                "class_index": query["class_index"],
                "before_panel": before_panel,
                "after_panel": after_panel,
                "before_normalization_range": query["before_normalization_range"],
                "after_normalization_range": query["after_normalization_range"],
            }
        )

    sidecar = {
        "source_manifest": str(input_dir / "manifest.json"),
        "output": str(output_path),
        "panel_dir": str(panel_dir),
        "font_family": "Times New Roman with serif fallbacks",
        "normalization": "independent min-max normalization per response map",
        "normalization_interpretation": (
            "Each map shows its own spatial response contrast; colors do not "
            "compare absolute magnitudes between before and after."
        ),
        "queries": plotted_queries,
    }
    with output_path.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(sidecar, handle, ensure_ascii=False, indent=2)
    print(f"[OK] Matrix figure written to {output_path}")
    print(f"[OK] Clean panels written to {panel_dir}")


if __name__ == "__main__":
    main()
