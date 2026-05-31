from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable  #update

import numpy as np
import pandas as pd


# class SynsetLike(Protocol):  #add
#     def name(self) -> str: ...
#
#     def definition(self) -> str: ...
#
#     def offset(self) -> int: ...
#
#     def hypernym_paths(self) -> list[list["SynsetLike"]]: ...
# SynsetLike = Any  #update


# SynsetResolver = Callable[[str], SynsetLike | None]  #add


@dataclass(frozen=True)
class WnidOrder:  #add
    wnids: list[str]
    source: str


def wnid_from_synset(synset) -> str:  #update
    return f"n{int(synset.offset()):08d}"


def synset_name_sequence(path: Iterable) -> tuple[str, ...]:  #update
    return tuple(s.name() for s in path)


def canonical_path(paths: list[list], strategy: str) -> list:  #update
    if not paths:
        raise ValueError("synset has no hypernym paths")
    normalized = [list(path) for path in paths]
    if strategy in {"canonical", "longest", "longest_lexicographic_tiebreak"}:
        return sorted(normalized, key=lambda path: (-len(path), synset_name_sequence(path)))[0]
    if strategy == "shortest":
        return sorted(normalized, key=lambda path: (len(path), synset_name_sequence(path)))[0]
    if strategy == "first_sorted":
        return sorted(normalized, key=synset_name_sequence)[0]
    raise ValueError(f"unknown path strategy: {strategy}")


def canonical_strategy_name(strategy: str) -> str:  #add
    if strategy in {"canonical", "longest"}:
        return "longest_lexicographic_tiebreak"
    return strategy


def taxonomy_name_for(depth: int, strategy: str) -> str:  #add
    suffix = (
        "longest"
        if canonical_strategy_name(strategy) == "longest_lexicographic_tiebreak"
        else canonical_strategy_name(strategy)
    )
    return f"imagenet_wordnet_depth{int(depth)}_{suffix}"


def resolve_wnid_with_nltk(wnid: str):  #update
    try:
        from nltk.corpus import wordnet as wn
    except ImportError as exc:
        raise ImportError("ImageNet WordNet taxonomy generation requires nltk and the wordnet corpus.") from exc
    try:
        wn.ensure_loaded()
    except LookupError as exc:
        raise LookupError("NLTK WordNet corpus is missing. Run: python -m nltk.downloader wordnet omw-1.4") from exc
    try:
        return wn.synset_from_pos_and_offset("n", int(str(wnid)[1:]))
    except Exception:
        return None


def read_wnids_from_imagenet_root(imagenet_root: Path) -> WnidOrder | None:  #add
    train_dir = Path(imagenet_root) / "train"
    if not train_dir.exists():
        return None
    wnids = sorted(path.name for path in train_dir.iterdir() if path.is_dir() and path.name.startswith("n"))
    if not wnids:
        return None
    return WnidOrder(wnids=wnids, source="wnids_sorted_from_train_folder")


def read_wnids_file(path: Path) -> WnidOrder:  #add
    wnids = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    return WnidOrder(wnids=wnids, source="wnids_file")


def load_wnid_order(imagenet_root: Path, wnids_file: Path | None = None) -> WnidOrder:  #add
    from_root = read_wnids_from_imagenet_root(imagenet_root)
    if from_root is not None:
        return from_root
    if wnids_file is None:
        raise FileNotFoundError("could not find ImageNet train/ WNID folders; provide --wnids-file")
    return read_wnids_file(wnids_file)


def load_class_index_wnids(path: Path | None) -> list[str] | None:  #add
    if path is None:
        return None
    data = json.loads(Path(path).read_text())
    pairs = sorted((int(k), v) for k, v in data.items())
    wnids = []
    for _, value in pairs:
        if isinstance(value, list):
            wnids.append(str(value[0]))
        elif isinstance(value, dict):
            wnids.append(str(value.get("wnid") or value.get("id")))
        else:
            wnids.append(str(value))
    return wnids


def compare_order_status(wnids: list[str], class_index_wnids: list[str] | None) -> str:  #add
    if class_index_wnids is None:
        return "ORDER_UNVERIFIED"
    return "OK" if list(wnids) == list(class_index_wnids) else "ORDER_MISMATCH"


def build_depth_cut_taxonomy(  #add
    wnids: list[str],
    *,
    depth: int = 4,
    path_strategy: str = "canonical",
    class_index_wnids: list[str] | None = None,
    fine_id_order_source: str = "unknown",
    # resolver: SynsetResolver = resolve_wnid_with_nltk,
) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    super_meta: dict[str, dict] = {}
    unknown_count = 0
    short_path_count = 0

    for fine_id, wnid in enumerate(wnids):
        # synset = resolver(wnid)
        synset = resolve_wnid_with_nltk(wnid)  #update
        fine_name = synset.name() if synset is not None else ""
        if synset is None:
            unknown_count += 1
            ancestor_key = f"unknown:{wnid}"
            ancestor_meta = {
                "synset_name": "unknown_entity",
                "wnid": "",
                "definition": "Unknown or unresolved ImageNet WNID.",
                "is_unknown": True,
                "path_depth_used": -1,
                "is_short_path": True,
            }
        else:
            path = canonical_path(synset.hypernym_paths(), path_strategy)
            idx = min(int(depth), len(path) - 1)
            if len(path) - 1 < int(depth):
                short_path_count += 1
            ancestor = path[idx]
            ancestor_key = ancestor.name()
            ancestor_meta = {
                "synset_name": ancestor.name(),
                "wnid": wnid_from_synset(ancestor),
                "definition": ancestor.definition(),
                "is_unknown": False,
                "path_depth_used": int(idx),
                "is_short_path": bool(len(path) - 1 < int(depth)),
            }
        groups[ancestor_key].append({"fine_id": int(fine_id), "wnid": str(wnid), "fine_name": fine_name})
        super_meta[ancestor_key] = ancestor_meta

    sorted_keys = sorted(groups.keys(), key=lambda key: (super_meta[key]["synset_name"], key))
    key_to_super = {key: idx for idx, key in enumerate(sorted_keys)}
    fine_to_super = {}
    fine_metadata = []
    superclasses = {}
    sizes = []
    for key in sorted_keys:
        super_id = key_to_super[key]
        members = sorted(groups[key], key=lambda item: item["fine_id"])
        sizes.append(len(members))
        meta = dict(super_meta[key])
        meta.update(
            {
                "size": int(len(members)),
                "fine_ids": [item["fine_id"] for item in members],
                "fine_wnids": [item["wnid"] for item in members],
                "fine_names": [item["fine_name"] for item in members],
            }
        )
        superclasses[str(super_id)] = meta
        for item in members:
            fine_to_super[str(item["fine_id"])] = int(super_id)
            fine_metadata.append(
                {
                    "fine_id": int(item["fine_id"]),
                    "wnid": item["wnid"],
                    "synset_name": item["fine_name"],
                    "superclass_id": int(super_id),
                    "superclass_name": meta["synset_name"],
                }
            )

    sizes_arr = np.asarray(sizes, dtype=np.int64) if sizes else np.asarray([], dtype=np.int64)
    return {
        "taxonomy_name": taxonomy_name_for(depth, path_strategy),
        "dataset": "imagenet1k",
        "policy": "depth_cut",
        "depth": int(depth),
        "path_strategy": canonical_strategy_name(path_strategy),
        "num_fine_classes": int(len(wnids)),
        "num_superclasses": int(len(superclasses)),
        "fine_to_super": fine_to_super,
        "fine_metadata": sorted(fine_metadata, key=lambda row: row["fine_id"]),
        "superclasses": superclasses,
        "audit": {
            "order_status": compare_order_status(wnids, class_index_wnids),
            "fine_id_order_source": fine_id_order_source,
            "num_wnids": int(len(wnids)),
            "first_10_wnids": list(wnids[:10]),
            "last_10_wnids": list(wnids[-10:]),
            "singleton_count": int(np.sum(sizes_arr == 1)) if len(sizes_arr) else 0,
            "groups_size_le_2": int(np.sum(sizes_arr <= 2)) if len(sizes_arr) else 0,
            "groups_size_le_3": int(np.sum(sizes_arr <= 3)) if len(sizes_arr) else 0,
            "groups_size_ge_100": int(np.sum(sizes_arr >= 100)) if len(sizes_arr) else 0,
            "min_size": int(sizes_arr.min()) if len(sizes_arr) else 0,
            "mean_size": float(sizes_arr.mean()) if len(sizes_arr) else 0.0,
            "median_size": float(np.median(sizes_arr)) if len(sizes_arr) else 0.0,
            "max_size": int(sizes_arr.max()) if len(sizes_arr) else 0,
            "unknown_count": int(unknown_count),
            "short_path_count": int(short_path_count),
        },
    }


def validate_taxonomy_coverage(taxonomy: dict) -> dict:  #add
    n = int(taxonomy["num_fine_classes"])
    fine_ids = sorted(int(k) for k in taxonomy["fine_to_super"].keys())
    expected = list(range(n))
    return {
        "num_fine_classes": n,
        "num_mapped_fine_ids": len(fine_ids),
        "missing_fine_ids": sorted(set(expected) - set(fine_ids)),
        "extra_fine_ids": sorted(set(fine_ids) - set(expected)),
        "duplicate_count": int(len(fine_ids) - len(set(fine_ids))),
        "is_complete": fine_ids == expected and len(fine_ids) == len(set(fine_ids)),
    }


def taxonomy_quality_summary(taxonomy: dict) -> dict:  #add
    sizes = sorted((int(meta["size"]) for meta in taxonomy["superclasses"].values()), reverse=True)
    total = max(int(taxonomy["num_fine_classes"]), 1)
    arr = np.asarray(sizes, dtype=np.int64)

    def top(n: int) -> float:
        return float(sum(sizes[:n]) / total) if sizes else 0.0

    return {
        "taxonomy_name": taxonomy["taxonomy_name"],
        "depth": int(taxonomy["depth"]),
        "num_fine_classes": int(taxonomy["num_fine_classes"]),
        "num_superclasses": int(taxonomy["num_superclasses"]),
        "min_size": int(arr.min()) if len(arr) else 0,
        "median_size": float(np.median(arr)) if len(arr) else 0.0,
        "mean_size": float(arr.mean()) if len(arr) else 0.0,
        "max_size": int(arr.max()) if len(arr) else 0,
        "singleton_count": int(np.sum(arr == 1)) if len(arr) else 0,
        "groups_size_le_2": int(np.sum(arr <= 2)) if len(arr) else 0,
        "groups_size_le_3": int(np.sum(arr <= 3)) if len(arr) else 0,
        "groups_size_ge_100": int(np.sum(arr >= 100)) if len(arr) else 0,
        "largest_1_coverage": top(1),
        "largest_2_coverage": top(2),
        "largest_5_coverage": top(5),
        "unknown_count": int(taxonomy["audit"].get("unknown_count", 0)),
        "class_order_status": taxonomy["audit"].get("order_status", "ORDER_UNVERIFIED"),
    }


def audit_dataframe(taxonomy: dict) -> pd.DataFrame:  #add
    rows = []
    for super_id, meta in sorted(taxonomy["superclasses"].items(), key=lambda item: int(item[0])):
        rows.append(
            {
                "taxonomy_name": taxonomy["taxonomy_name"],
                "super_id": int(super_id),
                "synset_name": meta["synset_name"],
                "wnid": meta["wnid"],
                "definition": meta["definition"],
                "size": int(meta["size"]),
                "fine_ids": " ".join(str(v) for v in meta["fine_ids"]),
                "fine_wnids": " ".join(str(v) for v in meta["fine_wnids"]),
                "fine_names": " | ".join(str(v) for v in meta["fine_names"]),
                "is_unknown": bool(meta["is_unknown"]),
                "is_short_path": bool(meta["is_short_path"]),
                "path_depth_used": int(meta["path_depth_used"]),
            }
        )
    return pd.DataFrame(rows)


def audit_markdown(taxonomy: dict) -> str:  #add
    audit = taxonomy["audit"]
    quality = taxonomy_quality_summary(taxonomy)
    df = audit_dataframe(taxonomy)
    largest = df.sort_values("size", ascending=False).head(20)
    smallest = df.sort_values(["size", "synset_name"], ascending=True).head(20)
    lines = [
        "# ImageNet WordNet Taxonomy Audit",
        "",
        "ImageNet-1K has no official flat superclass partition; this is a deterministic WordNet-derived taxonomy.",
        "",
        f"taxonomy_name: `{taxonomy['taxonomy_name']}`",
        f"policy: `{taxonomy['policy']}`",
        f"depth: `{taxonomy['depth']}`",
        f"path_strategy: `{taxonomy['path_strategy']}`",
        f"num_fine_classes: `{taxonomy['num_fine_classes']}`",
        f"num_superclasses: `{taxonomy['num_superclasses']}`",
        f"class_order_status: `{audit['order_status']}`",
        f"fine_id_order_source: `{audit['fine_id_order_source']}`",
        "",
        "## Group Size Summary",
        "",
        f"- min: `{audit['min_size']}`",
        f"- max: `{audit['max_size']}`",
        f"- mean: `{audit['mean_size']:.3f}`",
        f"- median: `{audit['median_size']}`",
        f"- singleton_count: `{audit['singleton_count']}`",
        f"- groups_size_le_2: `{audit['groups_size_le_2']}`",
        f"- groups_size_le_3: `{audit.get('groups_size_le_3', 0)}`",
        f"- groups_size_ge_100: `{audit.get('groups_size_ge_100', 0)}`",
        f"- largest_1_coverage: `{quality['largest_1_coverage']:.3f}`",
        f"- largest_2_coverage: `{quality['largest_2_coverage']:.3f}`",
        f"- largest_5_coverage: `{quality['largest_5_coverage']:.3f}`",
        f"- unknown_count: `{audit['unknown_count']}`",
        f"- short_path_count: `{audit['short_path_count']}`",
        "",
        "## Largest 20 Groups",
        "",
        largest[["super_id", "synset_name", "wnid", "size"]].to_markdown(index=False),
        "",
        "## Smallest 20 Groups",
        "",
        smallest[["super_id", "synset_name", "wnid", "size"]].to_markdown(index=False),
        "",
    ]
    return "\n".join(lines) + "\n"


def write_taxonomy_artifacts(taxonomy: dict, output_json: Path, audit_csv: Path, audit_md: Path) -> None:  #add
    output_json.parent.mkdir(parents=True, exist_ok=True)
    audit_csv.parent.mkdir(parents=True, exist_ok=True)
    audit_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(taxonomy, indent=2, sort_keys=True) + "\n")
    audit_dataframe(taxonomy).to_csv(audit_csv, index=False)
    audit_md.write_text(audit_markdown(taxonomy))


def fine_wnids_from_taxonomy(taxonomy: dict) -> list[str]:  #add
    if "fine_metadata" in taxonomy:
        return [item["wnid"] for item in sorted(taxonomy["fine_metadata"], key=lambda row: int(row["fine_id"]))]
    out = [None] * int(taxonomy["num_fine_classes"])
    for meta in taxonomy["superclasses"].values():
        for fine_id, wnid in zip(meta["fine_ids"], meta["fine_wnids"]):
            out[int(fine_id)] = wnid
    if any(value is None for value in out):
        raise ValueError("taxonomy fine IDs are incomplete")
    return [str(value) for value in out]


def class_order_audit_from_imagenet_root(imagenet_root: Path, taxonomy: dict) -> dict:  #add
    order = read_wnids_from_imagenet_root(Path(imagenet_root))
    taxonomy_wnids = fine_wnids_from_taxonomy(taxonomy)
    metadata_files = [str(Path(imagenet_root) / "train")]
    if order is None:
        return {
            "class_order_status": "ORDER_UNVERIFIED",
            "verification_method": "missing_imagenet_train_folder",
            "taxonomy_num_fine_classes": int(taxonomy["num_fine_classes"]),
            "feature_label_num_classes": None,
            "example_mappings_first_10": taxonomy_wnids[:10],
            "example_mappings_last_10": taxonomy_wnids[-10:],
            "mismatched_indices": [],
            "metadata_files_inspected": metadata_files,
            "notes": "ImageNet train folder was unavailable, so ImageFolder sorted-WNID convention could not be checked.",
        }
    train_wnids = order.wnids
    mismatches = [
        {"index": i, "taxonomy_wnid": tax, "imagefolder_wnid": img}
        for i, (tax, img) in enumerate(zip(taxonomy_wnids, train_wnids))
        if tax != img
    ]
    status = "VERIFIED" if len(taxonomy_wnids) == len(train_wnids) and not mismatches else "MISMATCH"
    return {
        "class_order_status": status,
        "verification_method": "ImageFolder sorted-WNID convention",
        "taxonomy_num_fine_classes": int(taxonomy["num_fine_classes"]),
        "feature_label_num_classes": int(len(train_wnids)),
        "example_mappings_first_10": [{"fine_id": i, "wnid": wnid} for i, wnid in enumerate(taxonomy_wnids[:10])],
        "example_mappings_last_10": [
            {"fine_id": len(taxonomy_wnids) - len(taxonomy_wnids[-10:]) + i, "wnid": wnid}
            for i, wnid in enumerate(taxonomy_wnids[-10:])
        ],
        "mismatched_indices": mismatches[:50],
        "metadata_files_inspected": metadata_files,
        "notes": "Verified taxonomy WNID order against lexicographically sorted ImageNet train folders. This assumes saved feature labels use ImageFolder class indices.",
    }


def write_class_order_audit(audit: dict, output_json: Path, output_md: Path) -> None:  #add
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    mismatch_text = "No mismatches in inspected WNID order."
    if audit["mismatched_indices"]:
        mismatch_text = pd.DataFrame(audit["mismatched_indices"]).to_markdown(index=False)
    lines = [
        "# ImageNet Class-Order Audit",
        "",
        f"class_order_status: `{audit['class_order_status']}`",
        f"verification_method: `{audit['verification_method']}`",
        f"taxonomy_num_fine_classes: `{audit['taxonomy_num_fine_classes']}`",
        f"feature_label_num_classes: `{audit['feature_label_num_classes']}`",
        f"metadata_files_inspected: `{audit['metadata_files_inspected']}`",
        "",
        "## Mismatches",
        "",
        mismatch_text,
        "",
        f"Notes: {audit['notes']}",
        "",
    ]
    output_md.write_text("\n".join(lines) + "\n")
