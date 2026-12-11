#!/usr/bin/env python3
"""Render the paired ImageWAM-vs-GeoEffect qualitative comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPLAY_ROOT = (
    ROOT / "artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3"
)


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{family}", size)


def _resample() -> int:
    return getattr(Image, "Resampling", Image).LANCZOS


def _crop_visual_grid(path: Path, width: int) -> Image.Image:
    sheet = Image.open(path).convert("RGB")

    visual = sheet.crop((0, 0, sheet.width, sheet.height - 210))
    height = round(visual.height * width / visual.width)
    return visual.resize((width, height), _resample())


def _metric(row: dict, name: str) -> float:
    value = row["metrics"].get(name)
    if value is None:
        raise ValueError(f"Missing metric {name} for {row['record']['arm']}.")
    return float(value)


def _short_task(identity_id: str) -> str:
    parts = identity_id.split("__")
    suite = parts[0].replace("libero_", "").replace("_", " ").title()
    task = parts[1].replace("task", "Task ")
    return f"{suite} / {task}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-root", type=Path, default=DEFAULT_REPLAY_ROOT)
    parser.add_argument("--num-cases", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    analysis_root = args.replay_root / "formal_analysis"
    cases = json.loads((analysis_root / "qualitative_cases.json").read_text())[
        "D_imagewam_high_mismatch_geoeffect_lower"
    ][: args.num_cases]
    summary = json.loads((args.replay_root / "metrics_summary.json").read_text())
    rows = {
        (row["record"]["arm"], row["record"]["identity"]["identity_id"]): row
        for row in summary["rows"]
    }
    if not cases:
        raise RuntimeError("No automatically ranked GeoEffect-improvement cases found.")

    page_bg = "#F4F6F8"
    ink = "#182230"
    muted = "#566273"
    baseline = "#356CA5"
    method = "#D6782A"
    good = "#198754"
    border = "#CAD2DC"
    card_bg = "#FFFFFF"

    canvas_width = 2200
    outer = 54
    column_gap = 34
    cell_width = (canvas_width - 2 * outer - column_gap) // 2
    sample_visual = _crop_visual_grid(Path(cases[0]["contact_sheet"]), cell_width)
    visual_height = sample_visual.height
    top_height = 190
    case_header_height = 72
    metric_height = 73
    case_gap = 34
    case_height = case_header_height + visual_height + metric_height
    canvas_height = top_height + len(cases) * case_height + (len(cases) - 1) * case_gap + 55

    canvas = Image.new("RGB", (canvas_width, canvas_height), page_bg)
    draw = ImageDraw.Draw(canvas)
    title_font = _font(39, bold=True)
    subtitle_font = _font(23)
    column_font = _font(27, bold=True)
    case_font = _font(25, bold=True)
    instruction_font = _font(19)
    metric_font = _font(21, bold=True)
    delta_font = _font(21, bold=True)
    small_font = _font(18)

    draw.text(
        (outer, 26),
        "ImageWAM vs GeoEffect: imagined and executed object consequences",
        font=title_font,
        fill=ink,
    )
    draw.text(
        (outer, 82),
        "Same state, same 16-step horizon. Blue = current centroid, red = future centroid, yellow = implied displacement.",
        font=subtitle_font,
        fill=muted,
    )
    draw.text(
        (outer + cell_width // 2, 137),
        "ImageWAM (baseline)",
        font=column_font,
        fill=baseline,
        anchor="mm",
    )
    draw.text(
        (outer + cell_width + column_gap + cell_width // 2, 137),
        "GeoEffect",
        font=column_font,
        fill=method,
        anchor="mm",
    )
    draw.text(
        (canvas_width - outer, 174),
        "All examples were selected automatically by paired closure improvement; lower error is better.",
        font=small_font,
        fill=muted,
        anchor="ra",
    )

    y = top_height
    for index, case in enumerate(cases, start=1):
        identity_id = case["identity_id"]
        imagewam_row = rows[("imagewam", identity_id)]
        geoeffect_row = rows[("geoeffect", identity_id)]
        instruction = imagewam_row["record"]["task_language"]
        phase = imagewam_row["record"]["identity"]["phase"].replace("_", " ")

        iw_closure = _metric(imagewam_row, "e_closure_2d")
        ge_closure = _metric(geoeffect_row, "e_closure_2d")
        reduction = 100.0 * (iw_closure - ge_closure) / max(iw_closure, 1e-12)

        draw.rounded_rectangle(
            (outer - 18, y, canvas_width - outer + 18, y + case_height),
            radius=18,
            fill=card_bg,
            outline=border,
            width=2,
        )
        draw.text(
            (outer, y + 13),
            f"Case {index}  |  {_short_task(identity_id)}  |  {phase}",
            font=case_font,
            fill=ink,
        )
        draw.text(
            (outer, y + 45),
            instruction,
            font=instruction_font,
            fill=muted,
        )
        draw.text(
            (canvas_width - outer, y + 26),
            f"Closure {iw_closure:.3f}  →  {ge_closure:.3f}   (−{reduction:.1f}%)",
            font=delta_font,
            fill=good,
            anchor="ra",
        )

        visual_y = y + case_header_height
        left_x = outer
        right_x = outer + cell_width + column_gap
        iw_visual = _crop_visual_grid(Path(case["contact_sheet"]), cell_width)
        ge_visual = _crop_visual_grid(Path(case["geoeffect_contact_sheet"]), cell_width)
        canvas.paste(iw_visual, (left_x, visual_y))
        canvas.paste(ge_visual, (right_x, visual_y))
        draw.rectangle(
            (left_x, visual_y, left_x + cell_width, visual_y + visual_height),
            outline=baseline,
            width=4,
        )
        draw.rectangle(
            (right_x, visual_y, right_x + cell_width, visual_y + visual_height),
            outline=method,
            width=4,
        )

        metric_y = visual_y + visual_height + 13
        for x, row, color in (
            (left_x, imagewam_row, baseline),
            (right_x, geoeffect_row, method),
        ):
            visual_error = _metric(row, "e_visual_2d")
            action_error = _metric(row, "e_action_2d")
            closure_error = _metric(row, "e_closure_2d")
            draw.text(
                (x + 8, metric_y),
                f"E_visual {visual_error:.3f}    E_action {action_error:.3f}    E_closure {closure_error:.3f}",
                font=metric_font,
                fill=color,
            )
            draw.text(
                (x + 8, metric_y + 31),
                "Predicted↔Demo       Executed↔Demo       Predicted↔Executed",
                font=small_font,
                fill=muted,
            )

        y += case_height + case_gap

    output = args.output or (
        analysis_root / "figures/qualitative_imagewam_vs_geoeffect.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=95)
    print(output)


if __name__ == "__main__":
    main()
