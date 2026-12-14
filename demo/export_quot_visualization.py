"""Export QUOT responses before and after processing one image with PCS-Seg.

Capture local cosine matching and QUOT responses from one model forward.
Save raw and independently normalized tensors, the input image, and GT images.
Use plot_quot_visualization.py afterward to render the response heatmaps.

Example:
    python demo/export_quot_visualization.py \
        --config-file configs/vitb_384_isaid.yaml \
        --weights /path/to/model_0029999.pth \
        --rsib-ckpt /path/to/RSIB.pth \
        --class-json datasets/iSAID.json \
        --image /path/image.png \
        --mask /path/mask.png \
        --all-classes \
        --output-dir /path/to/quot_exports

Select classes with --classes or --all-classes. Repeated --sample entries must
use the same image and mask. Append Detectron2 overrides after --opts.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export local matching and scale-restored QUOT responses."
    )
    parser.add_argument("--config-file", required=True, help="PCS-Seg config file.")
    parser.add_argument("--weights", required=True, help="PCS-Seg checkpoint.")
    parser.add_argument(
        "--rsib-ckpt",
        default=os.environ.get("RSIB_CKPT"),
        help="RSIB checkpoint. Defaults to the RSIB_CKPT environment variable.",
    )
    parser.add_argument(
        "--class-json",
        required=True,
        help="JSON list containing the target-dataset category vocabulary.",
    )
    parser.add_argument(
        "--sample",
        action="append",
        nargs=3,
        metavar=("IMAGE", "MASK", "CLASS"),
        help=(
            "Image, indexed mask, and one class. Repeat for more classes using "
            "the same image and mask, or use --image/--mask with --classes/--all-classes."
        ),
    )
    parser.add_argument("--image", help="Input image path.")
    parser.add_argument("--mask", help="Indexed semantic mask paired with --image.")
    query_group = parser.add_mutually_exclusive_group()
    query_group.add_argument(
        "--classes",
        nargs="+",
        metavar="CLASS",
        help="Queried class names for --image and --mask.",
    )
    query_group.add_argument(
        "--all-classes",
        action="store_true",
        help="Query every class listed in --class-json.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory that receives one image and its class-query exports.",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help=(
            "Registered Detectron2 dataset used to color the full GT. If omitted, "
            "it is inferred from --class-json."
        ),
    )
    parser.add_argument(
        "--branch",
        choices=("clip", "dino"),
        default="clip",
        help="Visual branch to export (default: clip).",
    )
    parser.add_argument(
        "--prompt-reduction",
        choices=("mean", "index"),
        default="index",
        help="Select one prompt or average prompts (default: index).",
    )
    parser.add_argument(
        "--prompt-index",
        type=int,
        default=0,
        help="Prompt index used when --prompt-reduction=index.",
    )
    parser.add_argument(
        "--mask-label-offset",
        type=int,
        default=0,
        help="Added to the zero-based class index when selecting pixels from the mask.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Detectron2 model device (default: cuda).",
    )
    parser.add_argument(
        "--opts",
        nargs=argparse.REMAINDER,
        default=[],
        help="Additional Detectron2 KEY VALUE configuration overrides.",
    )
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def load_class_names(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        names = json.load(handle)
    if not isinstance(names, list) or not names or not all(isinstance(x, str) for x in names):
        raise ValueError(f"Class JSON must contain a non-empty string list: {path}")
    return names


def resolve_class_index(class_name: str, class_names: list[str]) -> int:
    target = class_name.strip().casefold()
    normalized = [name.strip().casefold() for name in class_names]
    if target not in normalized:
        raise ValueError(
            f"Class {class_name!r} is not present in the target vocabulary: {class_names}"
        )
    return normalized.index(target)


def load_rgb_tensor(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image, dtype=np.float32)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def load_index_mask(path: Path) -> np.ndarray:
    mask = np.asarray(Image.open(path))
    if mask.ndim == 3:
        is_grayscale_rgb = (
            mask.shape[2] >= 3
            and np.array_equal(mask[..., 0], mask[..., 1])
            and np.array_equal(mask[..., 0], mask[..., 2])
        )
        if is_grayscale_rgb:
            mask = mask[..., 0]
        else:
            raise ValueError(
                f"Expected an indexed or grayscale semantic mask, got RGB values: {path}"
            )
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D semantic mask, got shape {mask.shape}: {path}")
    return mask


def save_index_mask(mask: np.ndarray, path: Path) -> None:
    """Save integer labels without silently truncating their values."""
    if not np.issubdtype(mask.dtype, np.integer):
        raise TypeError(f"Indexed mask must use an integer dtype, got {mask.dtype}")
    minimum = int(mask.min())
    maximum = int(mask.max())
    if minimum < 0:
        raise ValueError(f"Indexed mask contains negative label {minimum}")
    if maximum <= np.iinfo(np.uint8).max:
        writable = mask.astype(np.uint8, copy=False)
    elif maximum <= np.iinfo(np.uint16).max:
        writable = mask.astype(np.uint16, copy=False)
    else:
        raise ValueError(f"Indexed mask label {maximum} exceeds uint16 range")
    Image.fromarray(writable).save(path)


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return slug.strip("._") or "sample"


def tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
    clean = torch.nan_to_num(tensor.detach().float().cpu())
    return {
        "shape": list(clean.shape),
        "min": float(clean.min().item()),
        "max": float(clean.max().item()),
        "mean": float(clean.mean().item()),
        "std": float(clean.std(unbiased=False).item()),
    }


def normalize_01(tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[float, float]]:
    """Independently min-max normalize one class-query response map."""
    clean = torch.nan_to_num(tensor.detach().float().cpu())
    minimum = clean.min()
    maximum = clean.max()
    normalized = (clean - minimum) / (maximum - minimum + 1e-6)
    return normalized, (float(minimum.item()), float(maximum.item()))


def resolve_gt_metadata(class_names: list[str], dataset_name: str | None):
    from detectron2.data import MetadataCatalog

    if dataset_name is not None:
        metadata = MetadataCatalog.get(dataset_name)
        registered_classes = list(getattr(metadata, "stuff_classes", []))
        if registered_classes != class_names:
            raise ValueError(
                f"Dataset {dataset_name!r} classes do not match --class-json: "
                f"{registered_classes} != {class_names}"
            )
        if not getattr(metadata, "stuff_colors", None):
            raise ValueError(f"Dataset {dataset_name!r} does not define stuff_colors.")
        return dataset_name, metadata

    matches = []
    for name in MetadataCatalog.list():
        metadata = MetadataCatalog.get(name)
        if (
            list(getattr(metadata, "stuff_classes", [])) == class_names
            and getattr(metadata, "stuff_colors", None)
        ):
            matches.append((name, metadata))
    if not matches:
        raise ValueError(
            "Could not infer GT visualization metadata from --class-json. "
            "Pass --dataset-name with a registered dataset name."
        )

    palettes = {tuple(tuple(color) for color in item[1].stuff_colors) for item in matches}
    if len(palettes) != 1:
        names = [item[0] for item in matches]
        raise ValueError(
            f"Multiple matching datasets use different palettes: {names}. "
            "Select one with --dataset-name."
        )
    return matches[0]


def save_visualized_gt(
    image_path: Path,
    mask: np.ndarray,
    class_count: int,
    mask_label_offset: int,
    metadata: Any,
    output_path: Path,
) -> None:
    from detectron2.utils.visualizer import Visualizer

    ignore_label = int(getattr(metadata, "ignore_label", 255))
    contiguous_mask = np.full(mask.shape, ignore_label, dtype=np.int32)
    for class_index in range(class_count):
        contiguous_mask[mask == class_index + mask_label_offset] = class_index
    image = np.asarray(Image.open(image_path).convert("RGB"))
    visualized = Visualizer(image, metadata).draw_sem_seg(contiguous_mask)
    Image.fromarray(visualized.get_image()).save(output_path)


def reduce_prompts(
    volume: torch.Tensor,
    class_index: int,
    mode: str,
    prompt_index: int,
) -> torch.Tensor:
    """Reduce [B,P,T,H,W] to one raw 2D response map."""
    if volume.ndim != 5:
        raise ValueError(f"Expected [B,P,T,H,W], got {tuple(volume.shape)}")
    if not 0 <= class_index < volume.shape[2]:
        raise IndexError(f"Class index {class_index} is outside T={volume.shape[2]}")
    selected = volume[0, :, class_index]
    if mode == "mean":
        return selected.mean(dim=0)
    if not 0 <= prompt_index < selected.shape[0]:
        raise IndexError(f"Prompt index {prompt_index} is outside P={selected.shape[0]}")
    return selected[prompt_index]


@dataclass
class QuotCapture:
    branch: str
    raw_corr: torch.Tensor | None = None
    quot_corr: torch.Tensor | None = None
    global_quota: torch.Tensor | None = None
    call_count: int = 0

    def reset(self) -> None:
        self.raw_corr = None
        self.quot_corr = None
        self.global_quota = None
        self.call_count = 0

    @property
    def target_call(self) -> int:
        return 0 if self.branch == "clip" else 1


def install_quot_capture(transformer: Any, capture: QuotCapture) -> None:
    if not hasattr(transformer, "ot_correlation"):
        raise AttributeError("PCS-Seg transformer does not expose ot_correlation().")

    original = transformer.ot_correlation

    def wrapped(self: Any, img_feats: torch.Tensor, text_feats: torch.Tensor):
        call_index = capture.call_count
        capture.call_count += 1

        img_feats_norm = F.normalize(img_feats, dim=1)
        text_feats_norm = F.normalize(text_feats, dim=-1)
        raw_corr = torch.einsum("bchw,btpc->bpthw", img_feats_norm, text_feats_norm)

        global_img = F.normalize(img_feats.mean(dim=(2, 3)), dim=-1)
        global_sim = torch.einsum("bc,btpc->bpt", global_img, text_feats_norm)
        num_classes = text_feats.shape[1]
        global_quota = F.softmax(global_sim / 0.05, dim=-1)
        global_quota = global_quota * 0.8 + (0.2 / num_classes)

        quot_corr = original(img_feats, text_feats)
        if call_index == capture.target_call:
            capture.raw_corr = raw_corr.detach().float().cpu()
            capture.quot_corr = quot_corr.detach().float().cpu()
            capture.global_quota = global_quota.detach().float().cpu()
        return quot_corr

    transformer.ot_correlation = MethodType(wrapped, transformer)


def build_model(
    config_path: Path,
    weights_path: Path,
    class_json: Path,
    output_dir: Path,
    device: str,
    opts: list[str],
):
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.projects.deeplab import add_deeplab_config
    from PCS_Seg import add_PCS_seg_config  # Registers project modules.

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_PCS_seg_config(cfg)
    cfg.merge_from_file(str(config_path))
    cfg.merge_from_list(opts)
    cfg.defrost()
    cfg.MODEL.WEIGHTS = str(weights_path)
    cfg.MODEL.DEVICE = device
    cfg.MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON = str(class_json)
    cfg.TEST.SLIDING_WINDOW = False
    cfg.OUTPUT_DIR = str(output_dir / "detectron_output")
    cfg.freeze()

    model = build_model(cfg)
    DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
        cfg.MODEL.WEIGHTS, resume=False
    )
    model.eval()
    return cfg, model


def save_export_bundle(
    output_dir: Path,
    image_path: Path,
    mask_path: Path,
    queries: list[tuple[str, int]],
    class_names: list[str],
    mask_label_offset: int,
    capture: QuotCapture,
    output: Any,
    prompt_reduction: str,
    prompt_index: int,
    dataset_name: str,
    gt_metadata: Any,
    run_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    if capture.raw_corr is None or capture.quot_corr is None or capture.global_quota is None:
        raise RuntimeError(
            f"Failed to capture the {capture.branch} QUOT call. "
            f"Observed {capture.call_count} ot_correlation call(s)."
        )
    if capture.call_count != 2:
        raise RuntimeError(
            "Expected CLIP and DINO QUOT calls (2), observed "
            f"{capture.call_count}. Refusing to assign branch labels silently."
        )

    mask = load_index_mask(mask_path)
    with Image.open(image_path) as image:
        image_size = image.size
    if mask.shape != (image_size[1], image_size[0]):
        raise ValueError(
            f"Image/mask size mismatch for {image_path.name}: image={image_size}, "
            f"mask={(mask.shape[1], mask.shape[0])}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.open(image_path).convert("RGB").save(output_dir / "image.png")
    save_index_mask(mask, output_dir / "mask_indexed.png")
    save_visualized_gt(
        image_path=image_path,
        mask=mask,
        class_count=len(class_names),
        mask_label_offset=mask_label_offset,
        metadata=gt_metadata,
        output_path=output_dir / "ground_truth.png",
    )

    torch.save(capture.raw_corr, output_dir / "before_volume.pt")
    torch.save(capture.quot_corr, output_dir / "after_volume.pt")
    torch.save(capture.global_quota, output_dir / "global_quota.pt")

    sem_seg = None
    if isinstance(output, list) and output and output[0].get("sem_seg") is not None:
        sem_seg = output[0]["sem_seg"].detach().float().cpu()

    query_records: list[dict[str, Any]] = []
    for query_index, (class_name, class_index) in enumerate(queries):
        before_raw = reduce_prompts(
            capture.raw_corr, class_index, prompt_reduction, prompt_index
        )
        after_raw = reduce_prompts(
            capture.quot_corr, class_index, prompt_reduction, prompt_index
        )
        before_map, before_range = normalize_01(before_raw)
        after_map, after_range = normalize_01(after_raw)
        stem = f"{query_index:02d}_{safe_slug(class_name)}"
        before_raw_file = f"before_{stem}_raw.pt"
        after_raw_file = f"after_{stem}_raw.pt"
        before_map_file = f"before_{stem}.pt"
        after_map_file = f"after_{stem}.pt"
        torch.save(before_raw, output_dir / before_raw_file)
        torch.save(after_raw, output_dir / after_raw_file)
        torch.save(before_map, output_dir / before_map_file)
        torch.save(after_map, output_dir / after_map_file)

        prediction_file = None
        if sem_seg is not None and class_index < sem_seg.shape[0]:
            prediction_file = f"prediction_{stem}.pt"
            torch.save(sem_seg[class_index], output_dir / prediction_file)

        mask_value = class_index + mask_label_offset
        gt_pixel_count = int(np.count_nonzero(mask == mask_value))
        query_records.append(
            {
                "class_name": class_name,
                "class_index": class_index,
                "mask_value": mask_value,
                "present_in_gt": gt_pixel_count > 0,
                "gt_pixel_count": gt_pixel_count,
                "before_raw_file": before_raw_file,
                "after_raw_file": after_raw_file,
                "before_map_file": before_map_file,
                "after_map_file": after_map_file,
                "before_raw": tensor_stats(before_raw),
                "after_raw": tensor_stats(after_raw),
                "before_normalization_range": list(before_range),
                "after_normalization_range": list(after_range),
                "prediction_file": prediction_file,
            }
        )

    metadata = {
        **run_metadata,
        "image": str(image_path),
        "mask": str(mask_path),
        "dataset_name": dataset_name,
        "image_file": "image.png",
        "ground_truth_file": "ground_truth.png",
        "mask_file": "mask_indexed.png",
        "mask_label_offset": mask_label_offset,
        "branch": capture.branch,
        "prompt_reduction": prompt_reduction,
        "prompt_index": prompt_index if prompt_reduction == "index" else None,
        "ot_correlation_calls": capture.call_count,
        "before_definition": "local cosine matching response before QUOT",
        "after_definition": (
            "scale-restored QUOT response after multiplying the transport plan "
            "by H*W and before branch embedding/fusion"
        ),
        "before_volume": tensor_stats(capture.raw_corr),
        "after_volume": tensor_stats(capture.quot_corr),
        "global_quota": tensor_stats(capture.global_quota),
        "figure_map_normalization": "independent min-max normalization per response map",
        "queries": query_records,
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    return query_records


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config_file)
    weights_path = resolve_path(args.weights)
    class_json = resolve_path(args.class_json)
    output_dir = resolve_path(args.output_dir)

    for path, label in (
        (config_path, "config"),
        (weights_path, "weights"),
        (class_json, "class JSON"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {label}: {path}")
    if not args.rsib_ckpt:
        raise ValueError("Set --rsib-ckpt or the RSIB_CKPT environment variable.")
    rsib_path = resolve_path(args.rsib_ckpt)
    if not rsib_path.is_file():
        raise FileNotFoundError(f"Missing RSIB checkpoint: {rsib_path}")

    class_names = load_class_names(class_json)
    compact_arguments_used = bool(
        args.image or args.mask or args.classes or args.all_classes
    )
    if args.sample and compact_arguments_used:
        raise ValueError(
            "Use either repeated --sample entries or the compact "
            "--image/--mask query form, not both."
        )

    if args.sample:
        requested_samples = args.sample
    else:
        if not args.image or not args.mask:
            raise ValueError(
                "Provide repeated --sample entries, or provide both --image and --mask."
            )
        if not args.all_classes and not args.classes:
            raise ValueError("Use --classes or --all-classes with --image and --mask.")
        requested_classes = class_names if args.all_classes else args.classes
        requested_samples = [
            (args.image, args.mask, class_name) for class_name in requested_classes
        ]

    samples: list[tuple[Path, Path, str]] = []
    for image_value, mask_value, class_name in requested_samples:
        image_path = resolve_path(image_value)
        mask_path = resolve_path(mask_value)
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing sample image: {image_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing sample mask: {mask_path}")
        samples.append((image_path, mask_path, class_name))

    image_path, mask_path, _ = samples[0]
    mismatched = [
        (other_image, other_mask)
        for other_image, other_mask, _ in samples[1:]
        if other_image != image_path or other_mask != mask_path
    ]
    if mismatched:
        raise ValueError(
            "All repeated --sample entries must use the same image and mask. "
            "Run the exporter separately for another image."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["RSIB_CKPT"] = str(rsib_path)
    cfg, model = build_model(
        config_path,
        weights_path,
        class_json,
        output_dir,
        args.device,
        args.opts,
    )
    transformer = model.sem_seg_head.predictor.transformer
    capture = QuotCapture(branch=args.branch)
    install_quot_capture(transformer, capture)
    device = next(model.parameters()).device
    dataset_name, gt_metadata = resolve_gt_metadata(class_names, args.dataset_name)

    queries: list[tuple[str, int]] = []
    seen_class_indices: set[int] = set()
    for _, _, requested_name in samples:
        class_index = resolve_class_index(requested_name, class_names)
        if class_index in seen_class_indices:
            continue
        seen_class_indices.add(class_index)
        queries.append((class_names[class_index], class_index))

    run_metadata = {
        "config": str(config_path),
        "weights": str(weights_path),
        "rsib_ckpt": str(rsib_path),
        "class_json": str(class_json),
        "dataset_name": dataset_name,
        "test_sliding_window": bool(cfg.TEST.SLIDING_WINDOW),
        "feature_resolution": list(cfg.MODEL.SEM_SEG_HEAD.FEATURE_RESOLUTION),
    }

    capture.reset()
    image = load_rgb_tensor(image_path).to(device)
    height, width = int(image.shape[1]), int(image.shape[2])
    batched_inputs = [
        {
            "image": image,
            "height": height,
            "width": width,
            "file_name": str(image_path),
        }
    ]
    with torch.no_grad():
        output = model(batched_inputs)

    query_records = save_export_bundle(
        output_dir=output_dir,
        image_path=image_path,
        mask_path=mask_path,
        queries=queries,
        class_names=class_names,
        mask_label_offset=args.mask_label_offset,
        capture=capture,
        output=output,
        prompt_reduction=args.prompt_reduction,
        prompt_index=args.prompt_index,
        dataset_name=dataset_name,
        gt_metadata=gt_metadata,
        run_metadata=run_metadata,
    )

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "format_version": 2,
                **run_metadata,
                "branch": args.branch,
                "prompt_reduction": args.prompt_reduction,
                "prompt_index": args.prompt_index if args.prompt_reduction == "index" else None,
                "image_file": "image.png",
                "ground_truth_file": "ground_truth.png",
                "mask_file": "mask_indexed.png",
                "queries": query_records,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(
        f"[OK] QUOT export complete: {output_dir} "
        f"({len(query_records)} queries, one full GT)"
    )


if __name__ == "__main__":
    main()
