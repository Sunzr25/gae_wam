#!/usr/bin/env python3
"""Build the four-slide GeoEffect analysis deck.

The deck is intentionally composed from native PowerPoint shapes so that all
text, bars, cards, and diagrams remain editable.  The only external evidence is
referenced in speaker notes; no training or evaluation artifact is modified.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "presentations"
PPTX_PATH = OUT_DIR / "geoeffect_4slide_analysis_20260821.pptx"

FONT = "Noto Sans CJK SC"
FONT_MONO = "Noto Sans Mono CJK SC"

NAVY = "0F1C32"
NAVY_2 = "152744"
PANEL = "192E4D"
PANEL_2 = "203858"
GRID = "304764"
WHITE = "F7F9FC"
MUTED = "B8C4D6"
MUTED_2 = "8292AA"
CORAL = "FF6B5E"
CORAL_2 = "E8554D"
TEAL = "38C5B5"
TEAL_DARK = "1E958A"
BLUE = "68A8FF"
YELLOW = "F2BC54"
PURPLE = "A98CF5"
GREEN = "66D19E"
RED = "F47B78"


def rgb(hex_color: str) -> RGBColor:
    return RGBColor.from_string(hex_color)


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    size: float = 14,
    color: str = WHITE,
    bold: bool = False,
    font: str = FONT,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.MIDDLE,
    margin: float = 0.04,
    line_spacing: float = 1.0,
    fit: bool = False,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = rgb(color)
    if fit:
        tf.fit_text(font_family=font, max_size=Pt(size))
    return box


def add_rich_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    runs: list[tuple[str, float, str, bool]],
    *,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.MIDDLE,
    margin: float = 0.04,
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    for txt, size, color, bold in runs:
        r = p.add_run()
        r.text = txt
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
    return box


def rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str = PANEL,
    line: str | None = None,
    radius: bool = True,
    transparency: int = 0,
    line_width: float = 1.0,
):
    shape_type = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    s = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.fill.transparency = transparency
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_width)
    return s


def circle(slide, x, y, d, *, fill=CORAL, line=None, line_width=1.0):
    s = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_width)
    return s


def connector(slide, x1, y1, x2, y2, *, color=MUTED_2, width=1.4, arrow=False, dash=False):
    ln = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    ln.line.color.rgb = rgb(color)
    ln.line.width = Pt(width)
    if dash:
        ln.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if arrow:
        # python-pptx does not expose arrowheads; a small triangle is added by
        # callers where a directional cue materially helps.
        pass
    return ln


def triangle(slide, x, y, w=0.14, h=0.14, *, fill=MUTED_2, rotation=90):
    s = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ISOSCELES_TRIANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.rotation = rotation
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    return s


def add_title(slide, number: int, title: str, subtitle: str):
    add_text(slide, 0.55, 0.26, 0.55, 0.38, f"0{number}", size=11, color=CORAL, bold=True)
    connector(slide, 1.06, 0.46, 1.34, 0.46, color=CORAL, width=2.4)
    add_text(slide, 1.48, 0.22, 11.2, 0.55, title, size=25, color=WHITE, bold=True)
    add_text(slide, 1.49, 0.80, 11.1, 0.34, subtitle, size=11.5, color=MUTED)


def add_footer(slide, slide_no: int, source: str):
    connector(slide, 0.55, 7.20, 12.78, 7.20, color=GRID, width=0.65)
    add_text(slide, 0.58, 7.22, 11.7, 0.20, source, size=7.3, color=MUTED_2, valign=MSO_ANCHOR.TOP)
    add_text(slide, 12.28, 7.18, 0.48, 0.25, f"{slide_no}/4", size=8.2, color=MUTED_2, bold=True, align=PP_ALIGN.RIGHT)


def add_notes(slide, text: str):
    tf = slide.notes_slide.notes_text_frame
    tf.clear()
    tf.text = text.strip()


def add_bullet(slide, x, y, w, title, body, *, accent=TEAL, body_size=10.8):
    circle(slide, x, y + 0.08, 0.14, fill=accent)
    add_text(slide, x + 0.24, y, w - 0.24, 0.27, title, size=11.6, color=WHITE, bold=True, valign=MSO_ANCHOR.TOP)
    add_text(slide, x + 0.24, y + 0.27, w - 0.24, 0.44, body, size=body_size, color=MUTED, valign=MSO_ANCHOR.TOP, line_spacing=0.93)


def add_bar(slide, x, y, w, label, base, geo, *, accent=TEAL):
    add_text(slide, x, y, 2.05, 0.25, label, size=9.8, color=WHITE, bold=True)
    bar_x = x + 2.18
    bar_w = w - 3.15
    add_text(slide, bar_x - 0.58, y + 0.23, 0.52, 0.19, f"{base:.0f}", size=8.5, color=MUTED_2, align=PP_ALIGN.RIGHT)
    rect(slide, bar_x, y + 0.27, bar_w, 0.10, fill=GRID, radius=True)
    rect(slide, bar_x, y + 0.27, bar_w * base / 100, 0.10, fill=MUTED_2, radius=True)
    circle(slide, bar_x + bar_w * geo / 100 - 0.075, y + 0.225, 0.15, fill=accent)
    add_text(slide, bar_x + bar_w + 0.10, y + 0.12, 0.62, 0.28, f"{geo:.0f}%", size=10, color=accent, bold=True)


def add_delta_bar(slide, x, y, w, label, delta, *, min_v=-20, max_v=40):
    add_text(slide, x, y, 1.65, 0.28, label, size=9.1, color=WHITE, bold=True)
    bx = x + 1.78
    bw = w - 2.55
    zero = bx + bw * (0 - min_v) / (max_v - min_v)
    rect(slide, bx, y + 0.09, bw, 0.12, fill=GRID, radius=True)
    connector(slide, zero, y + 0.01, zero, y + 0.28, color=MUTED_2, width=0.7)
    end = bx + bw * (delta - min_v) / (max_v - min_v)
    if delta >= 0:
        rect(slide, zero, y + 0.09, max(0.02, end - zero), 0.12, fill=TEAL, radius=True)
        color = TEAL
    else:
        rect(slide, end, y + 0.09, max(0.02, zero - end), 0.12, fill=CORAL, radius=True)
        color = CORAL
    add_text(slide, x + w - 0.70, y - 0.02, 0.64, 0.30, f"{delta:+.0f} pp", size=9.5, color=color, bold=True, align=PP_ALIGN.RIGHT)


def slide_1(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(NAVY)
    add_title(
        slide,
        1,
        "Novelty：从“预测未来”到“绑定同一后果”",
        "GeoEffect 不是更大的 world model；它把 endpoint edit 与 action 放进同一个可测量后果空间。",
    )

    cols = [1.86, 4.57, 7.28, 9.99]
    widths = [2.58] * 4
    names = [
        ("Bridge-WA", BLUE, "future-change distillation"),
        ("SelfWAM", YELLOW, "action-conditioned video"),
        ("SG-WAM*", PURPLE, "policy-space latent dynamics"),
        ("GeoEffect", CORAL, "shared consequence space"),
    ]
    for (name, c, tag), x, w in zip(names, cols, widths):
        rect(slide, x, 1.42, w, 0.50, fill=PANEL_2, line=c, line_width=1.3)
        add_text(slide, x + 0.08, 1.44, w - 0.16, 0.24, name, size=12.8, color=c, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, x + 0.08, 1.69, w - 0.16, 0.15, tag, size=7.4, color=MUTED, align=PP_ALIGN.CENTER)

    row_labels = [
        ("监督 / 预测形式", "world target"),
        ("Action binding", "如何进入 policy"),
        ("Geometry / 3D", "空间结构角色"),
        ("训练 / 推理开销", "deployment graph"),
    ]
    row_y = [2.03, 2.91, 3.79, 4.67]
    row_h = [0.79, 0.79, 0.79, 0.79]
    contents = [
        [
            "冻结 5B teacher → cached\nfuture tokens + change/flow maps",
            "未来 RGB video + 机器人\nself-mask（两种预测 prompt）",
            "action-conditioned dynamics tokens\n对齐 EMA future policy states",
            "predicted edit / action → 共同\n12D relative effect g*",
        ],
        [
            "WorldBridge 将预测 priors\n显式注入 action transformer",
            "clean demo action 只供 visual query；\naction path 不读 future/clean action",
            "action 参与 latent rollout；共享\npolicy states 供 action expert",
            "两条最终预测各读出 effect；\nLedit + Laction + Lagree 联合约束",
        ],
        [
            "2D change support + image-plane\nmotion flow；非 world-frame 3D",
            "robot self-mask 聚焦 embodiment；\n无显式 3D",
            "冻结 VGGT teacher 塑造 image tokens；\nfuture target 仍为 policy latent",
            "target mask + K/T → 2D moments\n+ sparse world-frame Δxyz",
        ],
        [
            "需先训练 teacher / cache；推理保留\nlightweight predictor + WorldBridge",
            "额外 visual training instances；\naction-only 推理报告 +0.97% latency",
            "单阶段 joint train + EMA/VGGT；推理\n移除 teacher/SGWP/EMA",
            "解析 teacher + 2 small heads 仅训练；\n相对 matched Mask 推理图不变",
        ],
    ]
    for idx, (y, h) in enumerate(zip(row_y, row_h)):
        rect(slide, 0.55, y, 1.20, h, fill=PANEL, line=GRID, radius=True)
        add_text(slide, 0.65, y + 0.12, 1.00, 0.25, row_labels[idx][0], size=10.3, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, 0.65, y + 0.42, 1.00, 0.18, row_labels[idx][1], size=7.1, color=MUTED_2, align=PP_ALIGN.CENTER)
        for j, x in enumerate(cols):
            fill = PANEL if j < 3 else "21334E"
            line = GRID if j < 3 else CORAL
            rect(slide, x, y, widths[j], h, fill=fill, line=line, radius=True, line_width=1.0)
            add_text(slide, x + 0.10, y + 0.06, widths[j] - 0.20, h - 0.12, contents[idx][j], size=9.25, color=WHITE if j == 3 else MUTED, bold=(j == 3), align=PP_ALIGN.CENTER, line_spacing=0.90)

    rect(slide, 0.55, 5.63, 7.62, 1.24, fill="163A43", line=TEAL, line_width=1.2)
    add_text(slide, 0.78, 5.76, 1.40, 0.28, "真正的新意", size=11.5, color=TEAL, bold=True)
    add_rich_text(
        slide,
        0.78,
        6.06,
        7.05,
        0.60,
        [
            ("共同输出空间：", 11.5, WHITE, True),
            ("不用 3D token 改 action forward，而用 task-centric relative 2D/3D consequence 同时监督真实预测的 edit 与 action；teacher/head 全部 training-only。", 10.8, WHITE, False),
        ],
        valign=MSO_ANCHOR.TOP,
    )
    rect(slide, 8.35, 5.63, 4.43, 1.24, fill="3B2733", line=CORAL, line_width=1.2)
    add_text(slide, 8.58, 5.76, 1.72, 0.28, "当前不能声称", size=11.5, color=CORAL, bold=True)
    add_text(
        slide,
        8.58,
        6.08,
        3.91,
        0.56,
        "不是 4D / 完整动力学；不是 action-conditioned rollout；尚未证明 3D 必要，也未证明 random/OOD 鲁棒性提升。",
        size=10.3,
        color=WHITE,
        valign=MSO_ANCHOR.TOP,
        line_spacing=0.93,
    )
    add_footer(
        slide,
        1,
        "一手来源：Bai et al., Bridge-WA (arXiv:2607.02195) · Pan et al., SelfWAM (2608.00725) · Zhao et al., SG-WAM* (2608.01397)",
    )
    add_notes(
        slide,
        """
讲稿（约 1.5–2 分钟）

这页的核心不是声称 GeoEffect 比三篇工作更强，而是把研究问题的位置讲清楚。Bridge-WA 将一个先训练好的 5B future-change teacher 蒸馏成 future token、change map 和 motion-flow map，并在部署时保留 lightweight predictor 与 WorldBridge，让 action transformer 显式读取这些 priors。SelfWAM 更接近我们的“后果绑定”动机：训练时让 future visual query 读取 clean demonstration action，预测未来 RGB 与 robot self-mask；但 action query 被隔离，不读取 clean action 或 future token，作用主要通过共享模型训练间接发生。SG-WAM 则在 policy representation 内预测 action-conditioned dynamics tokens，用同一 policy 的 EMA 分支产生未来 target，并用 VGGT teacher 塑造几何感知 image tokens。

GeoEffect 的区别是：不预测一套可部署的 world prior，也不改 action forward；它从模型当前预测的 endpoint edit 与 action chunk 各自读出后果，并把两者对齐到同一个解析的 task-centric g*。g* 是相对 2D moments 加 sparse world-frame delta xyz。这个接口直接监督最终两条输出，但在推理时完全删除。

必须保守：当前方法不是 4D world model，不做完整动力学或多模态 rollout；现有实验也不能证明 3D 必要或 random/OOD 更鲁棒。

引用与链接
[1] Bai et al., “Bridge-WA: Predicting Where and How the World Changes for Robotic Action”, 2026. https://arxiv.org/abs/2607.02195
[2] Pan et al., “SelfWAM: A Self-Grounded Unified World Action Model for Fast Robot Control”, 2026. https://arxiv.org/abs/2608.00725
[3] Zhao et al., “SG-WAM: Self-Guided World Modeling in Geometry-Aware Policy Space”, 2026. https://arxiv.org/abs/2608.01397

消歧说明：这里的 SG-WAM 指 arXiv:2608.01397（Self-Guided World Modeling in Geometry-Aware Policy Space），不是同年另一篇 arXiv:2608.08839 “Text-Grounded and Spatial-aware Semantic Guidance for World-Action Models”。
""",
    )
    return slide


def slide_2(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(NAVY)
    add_title(
        slide,
        2,
        "最新结果：Clean +5 pp，Random 0 pp",
        "RoboTwin 15 tasks × 20 frozen seeds / phase · 5 data epochs · same initialization / split / inference contract",
    )

    # Clean card
    rect(slide, 0.55, 1.38, 6.03, 1.85, fill=PANEL, line=TEAL, line_width=1.3)
    add_text(slide, 0.82, 1.55, 1.20, 0.32, "CLEAN", size=11.5, color=TEAL, bold=True)
    add_rich_text(
        slide,
        2.08,
        1.45,
        3.92,
        0.55,
        [("87.0", 27, MUTED, True), ("  →  ", 20, MUTED_2, False), ("92.0%", 27, TEAL, True)],
        align=PP_ALIGN.RIGHT,
    )
    add_text(slide, 0.82, 1.96, 5.20, 0.31, "ImageWAM                                      GeoEffect", size=9.2, color=MUTED_2)
    rect(slide, 0.82, 2.36, 5.24, 0.10, fill=GRID, radius=True)
    rect(slide, 0.82, 2.36, 5.24 * 0.87, 0.10, fill=MUTED_2, radius=True)
    rect(slide, 0.82, 2.56, 5.24, 0.10, fill=GRID, radius=True)
    rect(slide, 0.82, 2.56, 5.24 * 0.92, 0.10, fill=TEAL, radius=True)
    add_text(slide, 0.82, 2.76, 4.55, 0.27, "paired flips  GeoEffect 24  /  ImageWAM 9", size=10.0, color=WHITE, bold=True)
    add_text(slide, 5.18, 2.76, 0.88, 0.27, "+5.0 pp", size=11.2, color=TEAL, bold=True, align=PP_ALIGN.RIGHT)

    # Random card
    rect(slide, 6.76, 1.38, 6.02, 1.85, fill=PANEL, line=YELLOW, line_width=1.3)
    add_text(slide, 7.03, 1.55, 1.35, 0.32, "RANDOM", size=11.5, color=YELLOW, bold=True)
    add_rich_text(
        slide,
        8.25,
        1.45,
        3.96,
        0.55,
        [("89.33", 27, MUTED, True), ("  =  ", 20, MUTED_2, False), ("89.33%", 27, YELLOW, True)],
        align=PP_ALIGN.RIGHT,
    )
    add_text(slide, 7.03, 1.96, 5.18, 0.31, "ImageWAM                                      GeoEffect", size=9.2, color=MUTED_2)
    rect(slide, 7.03, 2.36, 5.24, 0.10, fill=GRID, radius=True)
    rect(slide, 7.03, 2.36, 5.24 * 0.8933, 0.10, fill=MUTED_2, radius=True)
    rect(slide, 7.03, 2.56, 5.24, 0.10, fill=GRID, radius=True)
    rect(slide, 7.03, 2.56, 5.24 * 0.8933, 0.10, fill=YELLOW, radius=True)
    add_text(slide, 7.03, 2.76, 4.55, 0.27, "paired flips  GeoEffect 9  /  ImageWAM 9", size=10.0, color=WHITE, bold=True)
    add_text(slide, 11.40, 2.76, 0.87, 0.27, "0.0 pp", size=11.2, color=YELLOW, bold=True, align=PP_ALIGN.RIGHT)

    # Task deltas
    rect(slide, 0.55, 3.45, 6.03, 2.70, fill=PANEL, line=GRID)
    add_text(slide, 0.82, 3.61, 2.75, 0.30, "Clean：收益集中在关系 / 长时任务", size=11.8, color=TEAL, bold=True)
    add_text(slide, 4.98, 3.61, 1.10, 0.30, "Δ success", size=8.5, color=MUTED_2, bold=True, align=PP_ALIGN.RIGHT)
    add_delta_bar(slide, 0.82, 4.05, 5.22, "open_microwave", 35)
    add_delta_bar(slide, 0.82, 4.49, 5.22, "place_can_basket", 15)
    add_delta_bar(slide, 0.82, 4.93, 5.22, "handover_block", 10)
    add_delta_bar(slide, 0.82, 5.37, 5.22, "stack_bowls_three", 10)
    add_text(slide, 0.84, 5.83, 5.15, 0.22, "其余任务多为 ceiling / 小幅正负变化；不是全任务统一提速。", size=8.6, color=MUTED_2)

    rect(slide, 6.76, 3.45, 6.02, 2.70, fill=PANEL, line=GRID)
    add_text(slide, 7.03, 3.61, 3.05, 0.30, "Random：正向与退化相互抵消", size=11.8, color=YELLOW, bold=True)
    add_text(slide, 11.18, 3.61, 1.10, 0.30, "Δ success", size=8.5, color=MUTED_2, bold=True, align=PP_ALIGN.RIGHT)
    add_delta_bar(slide, 7.03, 4.15, 5.20, "place_can_basket", 20)
    add_delta_bar(slide, 7.03, 4.72, 5.20, "open_microwave", -10)
    add_delta_bar(slide, 7.03, 5.29, 5.20, "stack_bowls_three", -15)
    add_text(slide, 7.05, 5.83, 5.10, 0.22, "paired 9 / 9，exact McNemar p=1.0：当前没有净鲁棒性增益。", size=8.6, color=MUTED_2)

    rect(slide, 0.55, 6.36, 12.23, 0.67, fill="3C3320", line=YELLOW, line_width=1.1)
    add_text(slide, 0.78, 6.47, 1.12, 0.24, "归因边界", size=10.8, color=YELLOW, bold=True)
    add_text(
        slide,
        1.93,
        6.43,
        10.50,
        0.36,
        "当前是 GeoEffect package（Mask + 2D + 3D） vs ImageWAM；Mask 对照与 architecture-matched 2D-only 尚未完成，+5 pp 不能归因给 3D。",
        size=10.4,
        color=WHITE,
        bold=True,
    )
    add_footer(slide, 2, "本地证据：15-task frozen-seed paired eval · 300 episodes / phase · epoch-5 step 2345 · 2026-08-20")
    add_notes(
        slide,
        """
讲稿（约 1.5 分钟）

这是目前最重要、也最需要克制解读的一页。严格 frozen-seed paired clean 结果中，ImageWAM 是 87.0%，GeoEffect package 是 92.0%，净提升 5 个百分点。逐条配对有 24 条是 GeoEffect 成功而 ImageWAM 失败，反向只有 9 条；exact McNemar p=0.0135。任务分层 bootstrap 95% 区间仍为约 [-0.33, +12] pp，跨任务不确定性还没有完全消失。

收益主要集中在 open_microwave、place_can_basket、handover_block 和 stack_bowls_three。它更像救回容易超时或停在边界附近的轨迹，而不是所有任务统一提速。

Random 条件下，两者都是 89.33%，配对翻转 9 比 9。place_can_basket 有 +20 pp，但 open_microwave 和 stack_bowls_three 分别退化 10 和 15 pp。这个结果不能支持“鲁棒性提升”。

最关键的实验边界：现在比较的是完整 GeoEffect package，即 target mask prediction + 2D effect + 3D effect，对比纯 ImageWAM。Mask-ImageWAM 仍在训练，2D-only attribution 也未完成。因此 clean 的 +5 pp 是 package-level positive signal，不能归因给 mask、effect 或 3D 中的任何单项。

本地来源
- /data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1/imagewam_vs_geoeffect_clean_random_detailed.json
- evaluate_results/robotwin/.../closed_loop_{imagewam,geoeffect_imagewam}_{clean,random}_epoch5_v1/summary.json
""",
    )
    return slide


def slide_3(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(NAVY)
    add_title(
        slide,
        3,
        "GeoEffect 的实际作用：提高“跨过成功边界”的概率",
        "它是有方向的归纳偏置：增强 consequence binding，但压缩了后果表达，并可能干扰 imitation。",
    )

    # Editable mini pipeline
    rect(slide, 0.68, 1.37, 2.20, 0.56, fill=PANEL_2, line=BLUE)
    add_text(slide, 0.78, 1.48, 2.00, 0.28, "predicted endpoint edit", size=10.4, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    rect(slide, 3.17, 1.37, 1.62, 0.56, fill=PANEL, line=BLUE)
    add_text(slide, 3.24, 1.48, 1.48, 0.28, "Edit Effect Head", size=9.8, color=BLUE, bold=True, align=PP_ALIGN.CENTER)
    connector(slide, 2.88, 1.65, 3.12, 1.65, color=BLUE, width=1.5)
    triangle(slide, 3.02, 1.58, fill=BLUE)
    rect(slide, 0.68, 2.07, 2.20, 0.56, fill=PANEL_2, line=CORAL)
    add_text(slide, 0.78, 2.18, 2.00, 0.28, "predicted action chunk", size=10.4, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    rect(slide, 3.17, 2.07, 1.62, 0.56, fill=PANEL, line=CORAL)
    add_text(slide, 3.24, 2.18, 1.48, 0.28, "Action Effect Head", size=9.6, color=CORAL, bold=True, align=PP_ALIGN.CENTER)
    connector(slide, 2.88, 2.35, 3.12, 2.35, color=CORAL, width=1.5)
    triangle(slide, 3.02, 2.28, fill=CORAL)

    rect(slide, 5.28, 1.53, 2.45, 0.94, fill="163A43", line=TEAL, line_width=1.4)
    add_text(slide, 5.46, 1.65, 2.08, 0.32, "共同 teacher  g*", size=13.0, color=TEAL, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, 5.46, 1.99, 2.08, 0.26, "12D relative 2D / 3D effect", size=8.9, color=WHITE, align=PP_ALIGN.CENTER)
    connector(slide, 4.79, 1.65, 5.23, 1.82, color=BLUE, width=1.4)
    connector(slide, 4.79, 2.35, 5.23, 2.18, color=CORAL, width=1.4)
    triangle(slide, 5.13, 1.74, fill=BLUE)
    triangle(slide, 5.13, 2.10, fill=CORAL)

    rect(slide, 8.20, 1.37, 4.46, 1.26, fill=PANEL, line=GRID)
    add_text(slide, 8.44, 1.48, 1.48, 0.30, "训练信号已生效", size=11.4, color=YELLOW, bold=True)
    add_rich_text(
        slide,
        8.44,
        1.83,
        3.92,
        0.48,
        [
            ("shuffled action gap  ", 10.0, MUTED, False),
            ("+0.0446", 14.5, YELLOW, True),
            ("\nAction Head 未完全忽略 action", 9.3, WHITE, True),
        ],
        valign=MSO_ANCHOR.TOP,
    )
    add_text(slide, 11.25, 1.44, 1.05, 0.24, "TRAIN ONLY", size=7.5, color=TEAL, bold=True, align=PP_ALIGN.RIGHT)

    # Two analysis columns
    rect(slide, 0.55, 2.94, 6.03, 3.18, fill="15333B", line=TEAL, line_width=1.2)
    add_text(slide, 0.82, 3.10, 1.85, 0.34, "带来了什么", size=14.0, color=TEAL, bold=True)
    add_bullet(slide, 0.84, 3.55, 5.38, "跨输出后果绑定", "predicted edit 与 predicted action 不再各自拟合，而要描述同一 g*。", accent=TEAL)
    add_bullet(slide, 0.84, 4.28, 5.38, "救回临界失败", "Clean 的 24/9 翻转主要减少 timeout / 徘徊；不是普遍让成功轨迹更快。", accent=TEAL)
    add_bullet(slide, 0.84, 5.01, 5.38, "部署图受保护", "teacher、K/T、visual hull、Effect Heads 全部移除；标准 action-only inference 无新增模块。", accent=TEAL)

    rect(slide, 6.76, 2.94, 6.02, 3.18, fill="3A2732", line=CORAL, line_width=1.2)
    add_text(slide, 7.03, 3.10, 2.30, 0.34, "损害 / 局限", size=14.0, color=CORAL, bold=True)
    add_bullet(slide, 7.05, 3.52, 5.38, "12D effect 过粗", "只有 centroid / area / translation；缺 orientation、contact、articulation、phase 与 object roles。", accent=CORAL, body_size=10.3)
    add_bullet(slide, 7.05, 4.27, 5.38, "单一 endpoint 偏置", "每条 demonstration 只给一个未来；对多种合理 action / future 可能形成刚性约束。", accent=CORAL, body_size=10.3)
    add_bullet(slide, 7.05, 5.02, 5.38, "噪声 + 梯度竞争", "遮挡/多物体使 teacher 更噪；末期 weighted effect=0.0037 > action=0.0021，λ=0.02 仍不弱。", accent=CORAL, body_size=10.3)

    rect(slide, 0.55, 6.31, 12.23, 0.70, fill=PANEL_2, line=GRID)
    add_text(slide, 0.79, 6.43, 1.12, 0.28, "当前结论", size=10.9, color=YELLOW, bold=True)
    add_text(slide, 1.95, 6.39, 10.45, 0.38, "增强了 clean consequence binding；尚未证明 random robustness、3D necessity 或完整动力学建模。下一步应升级 effect 结构，不应盲目增大权重。", size=10.6, color=WHITE, bold=True)
    add_footer(slide, 3, "证据：末期 train log · shuffled-action diagnostic · 15-task paired clean/random · 共同成功 252 条 clean 轨迹完成步数近乎不变")
    add_notes(
        slide,
        """
讲稿（约 1.5–2 分钟）

GeoEffect 的作用可以概括为一种“有方向的归纳偏置”。上方流程说明它不是把 g* 作为推理输入，而是在训练时从当前预测出的 endpoint edit 和 action chunk 分别读出 g_edit 与 g_action，再让两者同时靠近同一个解析 teacher g*。因此损失会穿过 heads 回到 edit 与 action 两条主干。

一个重要诊断是末期 correct action 相比 batch 内 shuffled action 的 teacher error gap 为 +0.0446，说明 Action Effect Head 并没有完全绕开 action、仅凭 context 猜 effect。Clean 的 24 对正向翻转说明它确实能救回一些边界失败。与此同时，双方共同成功的 252 条 clean 轨迹，完成步数整体近乎不变，因此收益主要是改变“成/败边界”，而非普遍提速。

代价也很明确。当前 12D g* 只有每视角质心/面积变化和世界坐标中心平移；它不包含旋转、抓取接触、铰链状态、阶段或对象角色。单一 demonstration endpoint 还可能压制多种合理未来。遮挡或多个目标合并时 teacher 会更噪。最后，lambda_effect 虽然只有 0.02，但末期加权后的 effect loss 约 0.0037，action loss 约 0.0021，说明辅助目标在标量上并不弱，存在梯度竞争风险。

因此，当前最准确的结论是：GeoEffect 提升了 clean consequence binding，但还没有证明 random robustness 或 3D necessity。下一步应该增加结构化 effect 表达和更强归因实验，而不是简单把 loss 权重调大。

本地来源
- docs/geoeffect_imagewam.md，尤其 §5–§8、§14–§17
- /data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1/logs/train_geoeffect_imagewam.log
- imagewam_vs_geoeffect_clean_random_detailed.json
""",
    )
    return slide


def slide_4(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(NAVY)
    add_title(
        slide,
        4,
        "后续：先隔离贡献，再升级表示，最后扩量",
        "所有 claim 都由 matched control 解锁；不靠继续加 step 或盲目扫权重换取结论。",
    )

    cards = [
        {
            "x": 0.55,
            "c": CORAL,
            "letter": "A",
            "tag": "NOW",
            "title": "完成三路主对照",
            "body": "ImageWAM\nMask-ImageWAM\nGeoEffect-3D",
            "gate": "隔离 Mask / Effect",
        },
        {
            "x": 3.05,
            "c": YELLOW,
            "letter": "B",
            "tag": "ATTRIBUTION",
            "title": "补 architecture-matched 2D",
            "body": "同 head / budget / seed\n只关闭 xyz teacher weight",
            "gate": "隔离 3D 增量",
        },
        {
            "x": 5.55,
            "c": TEAL,
            "letter": "C",
            "tag": "METHOD V2",
            "title": "Role / Phase-aware effect",
            "body": "manipuland–goal 分槽\nrotation / articulation\ncontact / task phase",
            "gate": "避免 coarse endpoint 偏置",
        },
        {
            "x": 8.05,
            "c": BLUE,
            "letter": "D",
            "tag": "MECHANISM",
            "title": "压力测试与因果证据",
            "body": "clean→random · view drop\nK/T corruption · confidence\nmatched intervention",
            "gate": "验证 geometry-action response",
        },
        {
            "x": 10.55,
            "c": PURPLE,
            "letter": "E",
            "tag": "SCALE",
            "title": "RoboTwin-50 + seeds",
            "body": "15-task primary 正向后\n扩 full-clean 50 tasks\n再补多 optimization seeds",
            "gate": "形成最终主表",
        },
    ]
    for i, card in enumerate(cards):
        x = card["x"]
        c = card["c"]
        rect(slide, x, 1.48, 2.23, 3.88, fill=PANEL, line=c, line_width=1.3)
        circle(slide, x + 0.17, 1.67, 0.48, fill=c)
        add_text(slide, x + 0.17, 1.69, 0.48, 0.38, card["letter"], size=16, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, x + 0.77, 1.70, 1.20, 0.22, card["tag"], size=7.3, color=c, bold=True, align=PP_ALIGN.RIGHT)
        add_text(slide, x + 0.18, 2.29, 1.87, 0.68, card["title"], size=11.4, color=WHITE, bold=True, valign=MSO_ANCHOR.TOP, line_spacing=0.92)
        connector(slide, x + 0.19, 3.00, x + 2.04, 3.00, color=GRID, width=0.8)
        add_text(slide, x + 0.18, 3.17, 1.87, 1.15, card["body"], size=9.7, color=MUTED, valign=MSO_ANCHOR.TOP, line_spacing=1.03)
        rect(slide, x + 0.15, 4.57, 1.93, 0.52, fill="223C5C", line=None)
        add_text(slide, x + 0.23, 4.65, 1.77, 0.32, card["gate"], size=8.2, color=c, bold=True, align=PP_ALIGN.CENTER)
        if i < len(cards) - 1:
            connector(slide, x + 2.23, 3.43, x + 2.47, 3.43, color=MUTED_2, width=1.5)
            triangle(slide, x + 2.37, 3.36, fill=MUTED_2)

    rect(slide, 0.55, 5.63, 12.23, 1.26, fill=PANEL_2, line=GRID)
    add_text(slide, 0.79, 5.80, 1.30, 0.28, "Claim ladder", size=11.3, color=YELLOW, bold=True)
    stages = [
        ("GeoEffect > Mask", "effect binding", TEAL),
        ("3D > 2D", "3D value", YELLOW),
        ("Δgeometry → Δaction", "causal response", BLUE),
        ("50-task + seeds", "benchmark claim", PURPLE),
    ]
    sx = 2.12
    for i, (top, bottom, c) in enumerate(stages):
        rect(slide, sx, 5.76, 2.32, 0.88, fill=NAVY_2, line=c, line_width=1.0)
        add_text(slide, sx + 0.10, 5.84, 2.12, 0.26, top, size=9.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
        add_text(slide, sx + 0.10, 6.17, 2.12, 0.20, bottom, size=8.0, color=c, bold=True, align=PP_ALIGN.CENTER)
        if i < len(stages) - 1:
            connector(slide, sx + 2.32, 6.20, sx + 2.54, 6.20, color=MUTED_2, width=1.2)
            triangle(slide, sx + 2.44, 6.13, fill=MUTED_2)
        sx += 2.54
    add_text(slide, 0.79, 6.34, 1.11, 0.23, "原则", size=8.6, color=CORAL, bold=True)
    add_text(slide, 0.79, 6.57, 1.14, 0.18, "不过度归因", size=8.2, color=MUTED)
    add_footer(slide, 4, "执行优先级：A → B 为当前论文结论的必要归因；C/D 提升方法与机制证据；E 只在 15-task primary 正向后启动")
    add_notes(
        slide,
        """
讲稿（约 1.5 分钟）

后续工作按 claim 解锁，而不是把所有实验平铺并行。

A 是最高优先级：等待 Mask-ImageWAM 完成后，在完全相同的 clean/random frozen seeds 上完成 ImageWAM、Mask-ImageWAM、GeoEffect-3D 三路配对。ImageWAM 到 Mask 隔离 mask supervision，Mask 到 GeoEffect 才是 effect binding 的 primary comparison。

B 是 architecture-matched GeoEffect-2D：保持 head 宽度、参数量、训练预算、数据与 seed 不变，只把 xyz teacher 槽位权重设为零。只有 3D 版本稳定优于它，才能说 world-frame 3D supervision 有额外价值。

C 是方法升级，但应在 attribution 后进行。当前最有价值的升级不是调大 lambda，而是把 effect 从整体质心提升为角色与阶段相关的关系：manipuland 与 goal/partner 分槽，加入 rotation、articulation、contact state 与 task phase。

D 是机制与鲁棒性证据：clean 到 random、view drop、K/T corruption、teacher confidence 分层，以及 matched physical intervention。后者直接测量物理关系变化是否引发可预测的动作响应。

E 最后扩到 RoboTwin-50 和多个 optimization seeds。只有 15-task primary 对照正向，再投入 full-50 和多 seed，避免把有限资源用于尚未成立的方向。

本地来源
- docs/geoeffect_imagewam.md，§14–§17
""",
    )
    return slide


def write_notes_markdown() -> None:
    notes = """# GeoEffect 四页分析 PPT — Speaker Notes

对应文件：`geoeffect_4slide_analysis_20260821.pptx`

## 第 1 页：Novelty——从“预测未来”到“绑定同一后果”

这页的核心不是声称 GeoEffect 比三篇工作更强，而是把研究问题的位置讲清楚。Bridge-WA 将一个先训练好的 5B future-change teacher 蒸馏成 future token、change map 和 motion-flow map，并在部署时保留 lightweight predictor 与 WorldBridge，让 action transformer 显式读取这些 priors。SelfWAM 更接近我们的“后果绑定”动机：训练时让 future visual query 读取 clean demonstration action，预测未来 RGB 与 robot self-mask；但 action query 被隔离，不读取 clean action 或 future token，作用主要通过共享模型训练间接发生。SG-WAM 则在 policy representation 内预测 action-conditioned dynamics tokens，用同一 policy 的 EMA 分支产生未来 target，并用 VGGT teacher 塑造几何感知 image tokens。

GeoEffect 的区别是：不预测一套可部署的 world prior，也不改 action forward；它从模型当前预测的 endpoint edit 与 action chunk 各自读出后果，并把两者对齐到同一个解析的 task-centric g*。g* 是相对 2D moments 加 sparse world-frame delta xyz。这个接口直接监督最终两条输出，但在推理时完全删除。

不能声称：GeoEffect 不是 4D world model，不做完整动力学或多模态 rollout；当前实验也不能证明 3D 必要或 random/OOD 更鲁棒。

引用：

- Bai et al., “Bridge-WA: Predicting Where and How the World Changes for Robotic Action”, 2026. https://arxiv.org/abs/2607.02195
- Pan et al., “SelfWAM: A Self-Grounded Unified World Action Model for Fast Robot Control”, 2026. https://arxiv.org/abs/2608.00725
- Zhao et al., “SG-WAM: Self-Guided World Modeling in Geometry-Aware Policy Space”, 2026. https://arxiv.org/abs/2608.01397

消歧：本页 SG-WAM 是 arXiv:2608.01397，不是 arXiv:2608.08839 的 Text-Grounded and Spatial-aware Semantic Guidance for World-Action Models。

## 第 2 页：最新实验结果

严格 frozen-seed paired clean 结果中，ImageWAM 是 87.0%，GeoEffect package 是 92.0%，净提升 5 pp。逐条配对翻转是 24 比 9；exact McNemar p=0.0135，但 task-stratified bootstrap 95% CI 约为 [-0.33, +12] pp，跨任务不确定性仍需更多任务/seed。

收益主要集中在 open_microwave、place_can_basket、handover_block 和 stack_bowls_three。Random 条件下两者都是 89.33%，翻转 9 比 9；place_can_basket 正向，但 open_microwave 和 stack_bowls_three 退化，因此不能支持鲁棒性提升。

当前是 GeoEffect package（Mask + 2D + 3D）对纯 ImageWAM。Mask-ImageWAM 与 2D-only attribution 未完成，+5 pp 不能归因给 3D。

本地证据：

- `/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1/imagewam_vs_geoeffect_clean_random_detailed.json`
- `evaluate_results/robotwin/.../closed_loop_{imagewam,geoeffect_imagewam}_{clean,random}_epoch5_v1/summary.json`

## 第 3 页：GeoEffect 带来了什么、损害了什么

GeoEffect 是有方向的归纳偏置。它从当前预测的 endpoint edit 与 action chunk 分别读取 effect，再对齐到同一个 g*；梯度会回到 edit/action 主干。末期 shuffled-action gap 为 +0.0446，说明 Action Effect Head 未完全忽略 action。Clean 的配对翻转说明它能救回边界失败；共同成功的 252 条 clean 轨迹完成步数近乎不变，表明主要改变成败边界，不是普遍提速。

局限是 12D g* 过粗：没有 rotation、contact、articulation、phase 和 object roles；单一 demonstration endpoint 可能压制多种合理未来；遮挡/多物体时 visual-hull teacher 更噪。虽然 lambda_effect=0.02，末期 weighted effect loss 约 0.0037，高于 action loss 约 0.0021，因此不能把它视为无影响的微弱正则。

当前结论：clean consequence binding 有正向信号；random robustness、3D necessity 和完整动力学均未被证明。

本地证据：`docs/geoeffect_imagewam.md`、`train_geoeffect_imagewam.log`、paired detailed JSON。

## 第 4 页：后续工作

按 claim 逐级解锁：

1. 完成 ImageWAM / Mask-ImageWAM / GeoEffect-3D 的 matched clean+random，隔离 mask 与 effect。
2. 跑 architecture-matched GeoEffect-2D，隔离 world-frame 3D 增量。
3. 如果 effect binding 成立，升级 role/phase-aware relational effect：manipuland–goal/partner 分槽，加入 rotation、articulation、contact-state；不要盲目增加 loss 权重。
4. 做 clean→random、view drop、K/T corruption、teacher confidence 与 matched intervention。
5. 只有 15-task primary 为正，再扩 RoboTwin-50 和多个 optimization seeds。

本地来源：`docs/geoeffect_imagewam.md` §14–§17。
"""
    (OUT_DIR / "geoeffect_4slide_analysis_20260821_notes.md").write_text(notes, encoding="utf-8")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.title = "GeoEffect 当前结论：Novelty、实验、分析与后续"
    prs.core_properties.subject = "GeoEffect-ImageWAM four-slide analysis"
    prs.core_properties.author = "GeoEffect-ImageWAM Team"
    prs.core_properties.keywords = "GeoEffect, ImageWAM, RoboTwin, world-action model, 3D supervision"
    slide_1(prs)
    slide_2(prs)
    slide_3(prs)
    slide_4(prs)
    assert len(prs.slides) == 4
    prs.save(PPTX_PATH)
    write_notes_markdown()
    print(PPTX_PATH)


if __name__ == "__main__":
    main()
