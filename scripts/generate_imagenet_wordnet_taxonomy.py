#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data.imagenet_wordnet_taxonomy import (  #add  # noqa: E402
    build_depth_cut_taxonomy,
    class_order_audit_from_imagenet_root,
    load_class_index_wnids,
    load_wnid_order,
    taxonomy_quality_summary,
    write_class_order_audit,
    write_taxonomy_artifacts,
)


def parse_args() -> argparse.Namespace:  #add
    parser = argparse.ArgumentParser(description="Generate deterministic ImageNet WordNet taxonomy JSON.")
    parser.add_argument("imagenet_root", type=Path, nargs="?", help="ImageNet root containing train/<wnid> folders")
    parser.add_argument("--imagenet-root", dest="imagenet_root_flag", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--wnids-file", type=Path, default=None)
    parser.add_argument("--class-index-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--depths", type=str, default="4,5,6,7", help="comma-separated depth cuts to audit")
    parser.add_argument("--path-strategy", choices=["canonical", "longest", "shortest", "first_sorted"], default="canonical")
    return parser.parse_args()


def main() -> None:  #add
    args = parse_args()
    imagenet_root = args.imagenet_root_flag or args.imagenet_root
    if imagenet_root is None:
        raise SystemExit("usage: generate_imagenet_wordnet_taxonomy.py /path/to/ILSVRC2012")

    order = load_wnid_order(imagenet_root, args.wnids_file)
    class_index_wnids = load_class_index_wnids(args.class_index_json)
    depths = [int(part.strip()) for part in args.depths.split(",") if part.strip()]
    if not depths:
        raise ValueError("--depths must contain at least one depth")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    primary_taxonomy = None
    for depth in depths:
        taxonomy = build_depth_cut_taxonomy(
            order.wnids,
            depth=depth,
            path_strategy=args.path_strategy,
            class_index_wnids=class_index_wnids,
            fine_id_order_source=order.source,
        )
        if depth == 4:
            primary_taxonomy = taxonomy
        stem = f"imagenet_wordnet_taxonomy_depth{depth}"
        write_taxonomy_artifacts(
            taxonomy,
            args.out_dir / f"{stem}.json",
            args.out_dir / f"{stem}_audit.csv",
            args.out_dir / f"{stem}_audit.md",
        )
        summaries.append(taxonomy_quality_summary(taxonomy))

    if primary_taxonomy is None:
        primary_taxonomy = build_depth_cut_taxonomy(
            order.wnids,
            depth=depths[0],
            path_strategy=args.path_strategy,
            class_index_wnids=class_index_wnids,
            fine_id_order_source=order.source,
        )

    write_taxonomy_artifacts(
        primary_taxonomy,
        args.out_dir / "imagenet_wordnet_taxonomy.json",
        args.out_dir / "imagenet_wordnet_taxonomy_audit.csv",
        args.out_dir / "imagenet_wordnet_taxonomy_audit.md",
    )
    class_audit = class_order_audit_from_imagenet_root(imagenet_root, primary_taxonomy)
    write_class_order_audit(
        class_audit,
        args.out_dir / "imagenet_class_order_audit.json",
        args.out_dir / "imagenet_class_order_audit.md",
    )

    import pandas as pd

    summary = pd.DataFrame(summaries)
    summary.to_csv(args.out_dir / "imagenet_wordnet_depth_sweep.csv", index=False)
    (args.out_dir / "imagenet_wordnet_depth_sweep.md").write_text(
        "\n".join(
            [
                "# ImageNet WordNet Depth Sweep",
                "",
                "These are deterministic WordNet-derived depth cuts. They are not an official ImageNet flat superclass partition.",
                "",
                summary.to_markdown(index=False),
                "",
            ]
        )
    )
    print(f"wrote taxonomy artifacts under {args.out_dir}")
    print(f"class_order_status={class_audit['class_order_status']}")


if __name__ == "__main__":
    main()
