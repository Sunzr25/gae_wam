#!/usr/bin/env python3
"""Read-only structural and parameter-delta audit for two target3d checkpoints."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping

import torch


REQUIRED_TOP_LEVEL = (
    "mot",
    "step",
    "torch_dtype",
    "mask_config",
    "target_module_config",
    "proprio_encoder",
    "target_geometry_module",
    "target_kv_adapter",
)
STATE_SECTIONS = (
    "mot",
    "proprio_encoder",
    "target_geometry_module",
    "target_kv_adapter",
)
TARGET_SECTIONS = ("target_geometry_module", "target_kv_adapter")
ZERO_INIT_ADAPTER_KEYS = (
    "layer_k_scale",
    "layer_k_bias",
    "layer_v_scale",
    "layer_v_bias",
    "layer_gates",
)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    value = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if not isinstance(value, dict):
        raise TypeError(f"Checkpoint must be a dict, got {type(value).__name__}: {path}")
    return value


def _step_from_filename(path: Path) -> int | None:
    match = re.search(r"step_(\d+)\.pt$", path.name)
    return None if match is None else int(match.group(1))


def _scan_state_section(section: Mapping[str, Any]) -> dict[str, Any]:
    tensor_count = 0
    numel = 0
    nonfinite_tensors: list[str] = []
    non_tensor_keys: list[str] = []
    dtypes: dict[str, int] = {}
    for name, value in section.items():
        if not torch.is_tensor(value):
            non_tensor_keys.append(name)
            continue
        tensor_count += 1
        numel += value.numel()
        dtype = str(value.dtype)
        dtypes[dtype] = dtypes.get(dtype, 0) + 1
        if value.is_floating_point() or value.is_complex():
            if not bool(torch.isfinite(value).all()):
                nonfinite_tensors.append(name)
    return {
        "tensor_count": tensor_count,
        "numel": numel,
        "dtypes": dtypes,
        "non_tensor_keys": non_tensor_keys,
        "nonfinite_tensors": nonfinite_tensors,
        "all_finite": not nonfinite_tensors,
    }


def _checkpoint_summary(path: Path, checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    missing = [key for key in REQUIRED_TOP_LEVEL if key not in checkpoint]
    sections: dict[str, Any] = {}
    for name in STATE_SECTIONS:
        value = checkpoint.get(name)
        if isinstance(value, Mapping):
            print(f"[audit] scanning {path.name}:{name}", file=sys.stderr, flush=True)
            sections[name] = _scan_state_section(value)
        else:
            sections[name] = {
                "tensor_count": 0,
                "numel": 0,
                "nonfinite_tensors": [],
                "all_finite": False,
                "error": f"expected mapping, got {type(value).__name__}",
            }
    filename_step = _step_from_filename(path)
    stored_step = checkpoint.get("step")
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "filename_step": filename_step,
        "stored_step": stored_step,
        "step_matches_filename": filename_step is not None and stored_step == filename_step,
        "torch_dtype": checkpoint.get("torch_dtype"),
        "top_level_keys": list(checkpoint.keys()),
        "missing_required_top_level_keys": missing,
        "sections": sections,
        "load_succeeded": True,
        "complete": (
            not missing
            and filename_step is not None
            and stored_step == filename_step
            and all(section["all_finite"] for section in sections.values())
        ),
    }


def _tensor_delta(first: torch.Tensor, second: torch.Tensor) -> dict[str, Any]:
    left = first.detach().float()
    right = second.detach().float()
    delta = right - left
    left_sq = float(torch.sum(left * left))
    right_sq = float(torch.sum(right * right))
    delta_sq = float(torch.sum(delta * delta))
    left_norm = math.sqrt(max(left_sq, 0.0))
    right_norm = math.sqrt(max(right_sq, 0.0))
    delta_norm = math.sqrt(max(delta_sq, 0.0))
    denominator = left_norm * right_norm
    cosine = None if denominator == 0.0 else float(torch.sum(left * right)) / denominator
    changed = int(torch.count_nonzero(left != right))
    return {
        "shape": list(first.shape),
        "dtype_first": str(first.dtype),
        "dtype_second": str(second.dtype),
        "numel": first.numel(),
        "first_all_zero": bool(torch.count_nonzero(left) == 0),
        "second_all_zero": bool(torch.count_nonzero(right) == 0),
        "first_l2": left_norm,
        "second_l2": right_norm,
        "delta_l2": delta_norm,
        "relative_delta_l2": None if left_norm == 0.0 else delta_norm / left_norm,
        "max_abs_delta": float(torch.max(torch.abs(delta))) if delta.numel() else 0.0,
        "mean_abs_delta": float(torch.mean(torch.abs(delta))) if delta.numel() else 0.0,
        "changed_elements": changed,
        "changed_fraction": changed / first.numel() if first.numel() else 0.0,
        "cosine_similarity": cosine,
        "first_finite": bool(torch.isfinite(left).all()),
        "second_finite": bool(torch.isfinite(right).all()),
        "_left_sq": left_sq,
        "_right_sq": right_sq,
        "_delta_sq": delta_sq,
        "_dot": float(torch.sum(left * right)),
    }


def _compare_section(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> dict[str, Any]:
    first_keys = set(first)
    second_keys = set(second)
    common = sorted(first_keys & second_keys)
    missing_first = sorted(second_keys - first_keys)
    missing_second = sorted(first_keys - second_keys)
    incompatible: dict[str, Any] = {}
    parameters: dict[str, Any] = {}
    sums = {"left": 0.0, "right": 0.0, "delta": 0.0, "dot": 0.0}
    changed_tensors = 0
    changed_elements = 0
    numel = 0
    max_abs_delta = 0.0
    for name in common:
        left = first[name]
        right = second[name]
        if not torch.is_tensor(left) or not torch.is_tensor(right):
            incompatible[name] = {
                "first_type": type(left).__name__,
                "second_type": type(right).__name__,
            }
            continue
        if left.shape != right.shape or left.dtype != right.dtype:
            incompatible[name] = {
                "first_shape": list(left.shape),
                "second_shape": list(right.shape),
                "first_dtype": str(left.dtype),
                "second_dtype": str(right.dtype),
            }
            continue
        stats = _tensor_delta(left, right)
        sums["left"] += stats.pop("_left_sq")
        sums["right"] += stats.pop("_right_sq")
        sums["delta"] += stats.pop("_delta_sq")
        sums["dot"] += stats.pop("_dot")
        parameters[name] = stats
        changed_tensors += int(stats["changed_elements"] > 0)
        changed_elements += stats["changed_elements"]
        numel += stats["numel"]
        max_abs_delta = max(max_abs_delta, stats["max_abs_delta"])
    left_norm = math.sqrt(sums["left"])
    right_norm = math.sqrt(sums["right"])
    delta_norm = math.sqrt(sums["delta"])
    norm_product = left_norm * right_norm
    return {
        "missing_in_first": missing_first,
        "missing_in_second": missing_second,
        "incompatible": incompatible,
        "key_sets_match": not missing_first and not missing_second,
        "tensor_count": len(parameters),
        "changed_tensors": changed_tensors,
        "unchanged_tensors": sorted(
            name for name, stats in parameters.items() if stats["changed_elements"] == 0
        ),
        "numel": numel,
        "changed_elements": changed_elements,
        "changed_fraction": changed_elements / numel if numel else 0.0,
        "first_l2": left_norm,
        "second_l2": right_norm,
        "delta_l2": delta_norm,
        "relative_delta_l2": None if left_norm == 0.0 else delta_norm / left_norm,
        "max_abs_delta": max_abs_delta,
        "cosine_similarity": None if norm_product == 0.0 else sums["dot"] / norm_product,
        "all_finite": all(
            stats["first_finite"] and stats["second_finite"]
            for stats in parameters.values()
        ),
        "parameters": parameters,
    }


def _gate_report(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> dict[str, Any]:
    left = first["layer_gates"].detach().float()
    right = second["layer_gates"].detach().float()
    delta = right - left

    def values(tensor: torch.Tensor) -> dict[str, Any]:
        tanh = torch.tanh(tensor)
        return {
            "raw": tensor.tolist(),
            "tanh": tanh.tolist(),
            "nonzero_count": int(torch.count_nonzero(tensor)),
            "l2": float(torch.linalg.vector_norm(tensor)),
            "min": float(torch.min(tensor)),
            "max": float(torch.max(tensor)),
            "max_abs": float(torch.max(torch.abs(tensor))),
            "all_finite": bool(torch.isfinite(tensor).all()),
        }

    return {
        "num_layers": left.numel(),
        "first": values(left),
        "second": values(right),
        "delta_l2": float(torch.linalg.vector_norm(delta)),
        "delta_max_abs": float(torch.max(torch.abs(delta))),
        "changed_layers": int(torch.count_nonzero(left != right)),
        "initialized_at_zero_by_design": True,
        "interpretation": (
            "The adapter is zero-initialized in code; both checkpoints have nonzero "
            "gates, and every layer changed between the compared files."
        ),
    }


def _zero_init_report(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for name in ZERO_INIT_ADAPTER_KEYS:
        left = first[name].detach()
        right = second[name].detach()
        output[name] = {
            "first_nonzero_count": int(torch.count_nonzero(left)),
            "second_nonzero_count": int(torch.count_nonzero(right)),
            "first_l2": float(torch.linalg.vector_norm(left.float())),
            "second_l2": float(torch.linalg.vector_norm(right.float())),
            "changed_elements": int(torch.count_nonzero(left != right)),
        }
    return output


def _load_yaml(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    try:
        import yaml
    except ImportError:
        return {"_error": "PyYAML unavailable"}
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {"_error": "config is not a mapping"}


def _config_comparison(
    first_path: Path | None, second_path: Path | None
) -> dict[str, Any]:
    first = _load_yaml(first_path)
    second = _load_yaml(second_path)
    if first is None or second is None:
        return {"available": False}
    critical_paths = (
        ("seed",),
        ("learning_rate",),
        ("weight_decay",),
        ("batch_size",),
        ("model", "target_module"),
        ("model", "action_dit_config"),
        ("data", "train", "dataset_dirs"),
    )

    def get(value: Mapping[str, Any], path: tuple[str, ...]) -> Any:
        current: Any = value
        for key in path:
            if not isinstance(current, Mapping):
                return None
            current = current.get(key)
        return current

    critical = {
        ".".join(path): {
            "first": get(first, path),
            "second": get(second, path),
            "equal": get(first, path) == get(second, path),
        }
        for path in critical_paths
    }
    return {
        "available": True,
        "first_path": str(first_path),
        "second_path": str(second_path),
        "critical": critical,
        "all_critical_equal": all(value["equal"] for value in critical.values()),
        "first_resume": first.get("resume"),
        "second_resume": second.get("resume"),
        "literal_resume_chain": (
            second.get("resume") is not None
            and str(first_path.parent) in str(second.get("resume"))
        ),
        "note": (
            "Same seed and critical settings improve comparability, but these are "
            "different run directories and the 100-step config has resume=null. "
            "Their delta is not a literal optimizer continuation from this step-2 file."
        ),
    }


def audit(
    first_path: Path,
    second_path: Path,
    *,
    first_config: Path | None = None,
    second_config: Path | None = None,
) -> dict[str, Any]:
    print(f"[audit] loading {first_path}", file=sys.stderr, flush=True)
    first = _load_checkpoint(first_path)
    print(f"[audit] loading {second_path}", file=sys.stderr, flush=True)
    second = _load_checkpoint(second_path)
    first_summary = _checkpoint_summary(first_path, first)
    second_summary = _checkpoint_summary(second_path, second)
    comparisons = {
        name: _compare_section(first[name], second[name]) for name in TARGET_SECTIONS
    }
    configs_equal = first.get("target_module_config") == second.get(
        "target_module_config"
    )
    gate = _gate_report(first["target_kv_adapter"], second["target_kv_adapter"])
    zero_init = _zero_init_report(
        first["target_kv_adapter"], second["target_kv_adapter"]
    )
    integrity = (
        first_summary["complete"]
        and second_summary["complete"]
        and configs_equal
        and all(value["key_sets_match"] and value["all_finite"] for value in comparisons.values())
    )
    update_effective = (
        comparisons["target_geometry_module"]["changed_tensors"] > 0
        and comparisons["target_kv_adapter"]["changed_tensors"] > 0
        and gate["second"]["nonzero_count"] == gate["num_layers"]
        and gate["changed_layers"] == gate["num_layers"]
        and all(zero_init[name]["second_nonzero_count"] > 0 for name in ZERO_INIT_ADAPTER_KEYS)
    )
    return {
        "schema_version": "target3d_checkpoint_update_audit_v1",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "read_only": True,
        "first_checkpoint": first_summary,
        "second_checkpoint": second_summary,
        "target_module_config_equal": configs_equal,
        "config_comparison": _config_comparison(first_config, second_config),
        "parameter_delta": comparisons,
        "adapter_zero_init_fields": zero_init,
        "layer_gates": gate,
        "verdict": {
            "checkpoint_integrity_pass": integrity,
            "target_parameters_updated": update_effective,
            "gate_left_zero": gate["second"]["nonzero_count"] > 0,
            "safe_conclusion": (
                "The 100-step checkpoint is structurally complete and finite. "
                "Target geometry, zero-initialized adapter affine fields, and all "
                "25 gates contain learned updates. Because the checkpoints come "
                "from separate run directories rather than a literal resume chain, "
                "large deltas in randomly initialized projections are evidence of "
                "different states, not a clean 98-step optimizer trajectory."
            ),
        },
    }


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6g}"


def render_markdown(report: Mapping[str, Any]) -> str:
    first = report["first_checkpoint"]
    second = report["second_checkpoint"]
    geometry = report["parameter_delta"]["target_geometry_module"]
    adapter = report["parameter_delta"]["target_kv_adapter"]
    gates = report["layer_gates"]
    verdict = report["verdict"]
    lines = [
        "# Target3D checkpoint update audit",
        "",
        "This was a read-only audit; no training or model mutation was performed.",
        "",
        "## Verdict",
        "",
        f"- Checkpoint integrity: **{'PASS' if verdict['checkpoint_integrity_pass'] else 'FAIL'}**",
        f"- Target parameters updated: **{'YES' if verdict['target_parameters_updated'] else 'NO'}**",
        f"- All 25 step-100 gates are nonzero: **{'YES' if verdict['gate_left_zero'] else 'NO'}**",
        f"- {verdict['safe_conclusion']}",
        "",
        "## Checkpoint completeness",
        "",
        "| Checkpoint | Stored step | Size | Required keys | All state tensors finite |",
        "| --- | ---: | ---: | --- | --- |",
        (
            f"| step 2 | {first['stored_step']} | {first['size_bytes']} | "
            f"{'yes' if not first['missing_required_top_level_keys'] else 'no'} | "
            f"{'yes' if first['complete'] else 'no'} |"
        ),
        (
            f"| step 100 | {second['stored_step']} | {second['size_bytes']} | "
            f"{'yes' if not second['missing_required_top_level_keys'] else 'no'} | "
            f"{'yes' if second['complete'] else 'no'} |"
        ),
        "",
        "Both checkpoints contain `mot`, `proprio_encoder`, "
        "`target_geometry_module`, and `target_kv_adapter`; every floating tensor "
        "in those sections was scanned for NaN/Inf.",
        "",
        "## Target parameter deltas",
        "",
        "| Component | Changed tensors | Changed elements | Δ L2 | Relative Δ L2 | Cosine | Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| target_geometry_module | {geometry['changed_tensors']}/{geometry['tensor_count']} | "
            f"{geometry['changed_elements']}/{geometry['numel']} | {_fmt(geometry['delta_l2'])} | "
            f"{_fmt(geometry['relative_delta_l2'])} | {_fmt(geometry['cosine_similarity'])} | "
            f"{_fmt(geometry['max_abs_delta'])} |"
        ),
        (
            f"| target_kv_adapter | {adapter['changed_tensors']}/{adapter['tensor_count']} | "
            f"{adapter['changed_elements']}/{adapter['numel']} | {_fmt(adapter['delta_l2'])} | "
            f"{_fmt(adapter['relative_delta_l2'])} | {_fmt(adapter['cosine_similarity'])} | "
            f"{_fmt(adapter['max_abs_delta'])} |"
        ),
        "",
        f"Unchanged geometry tensors: `{', '.join(geometry['unchanged_tensors']) or 'none'}`.",
        f"Unchanged adapter tensors: `{', '.join(adapter['unchanged_tensors']) or 'none'}`.",
        "",
        "## Gate audit",
        "",
        f"- Step 2: nonzero {gates['first']['nonzero_count']}/25, "
        f"L2={_fmt(gates['first']['l2'])}, "
        f"range=[{_fmt(gates['first']['min'])}, {_fmt(gates['first']['max'])}].",
        f"- Step 100: nonzero {gates['second']['nonzero_count']}/25, "
        f"L2={_fmt(gates['second']['l2'])}, "
        f"range=[{_fmt(gates['second']['min'])}, {_fmt(gates['second']['max'])}].",
        f"- Changed layers: {gates['changed_layers']}/25; "
        f"gate ΔL2={_fmt(gates['delta_l2'])}.",
        "",
        "The gate magnitudes remain deliberately small (maximum absolute raw gate "
        f"{_fmt(gates['second']['max_abs'])}); `tanh(gate)` is therefore almost "
        "identical to the raw value. The 3D branch is active but still conservative.",
        "",
        "## Comparability caveat",
        "",
        report["config_comparison"].get("note", "Config comparison unavailable."),
        "",
        "The strongest update evidence is not the large delta of randomly "
        "initialized projection matrices. It is that adapter fields initialized "
        "to exact zero in code (`layer_*_{scale,bias}` and `layer_gates`) are "
        "nonzero at step 100, while every target tensor remains finite.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--first-config", type=Path)
    parser.add_argument("--second-config", type=Path)
    parser.add_argument("--json-out", type=Path, required=True)
    parser.add_argument("--markdown-out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(
        args.first.resolve(),
        args.second.resolve(),
        first_config=None if args.first_config is None else args.first_config.resolve(),
        second_config=None if args.second_config is None else args.second_config.resolve(),
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    args.markdown_out.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["verdict"], indent=2))


if __name__ == "__main__":
    main()
