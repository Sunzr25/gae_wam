# 双视角 attention：提高显示阈值

保留外部相机和腕部相机的拼接布局，以及原来的四个固定示例。只改变透明度，不改变 attention 数值或统计。

- `attention_comparison_q90.png`：以全部 160 个观测、两个模型的原生 RGB 条件概率合并分布的第 90 百分位为阈值。
- `attention_comparison_q95.png`：更严格的第 95 百分位版本。
- 阈值跨模型、跨图像、跨相机共享；不是每张图各选前 10%/5%，每个面板实际保留比例可不同。
- 小于阈值的覆盖层透明，直接显示原 RGB；不将保留部分重新归一化。两档使用相同的原始色标上限。
- 差异由未阈值化的原始 map 相减，再对绝对差异取共享阈值；正负变化同等处理。
- 空间插值仅用于展示（两相机边界不跨界插值），不增加原生 14×28 attention 的定位精度。
- 标题中的目标占比和 RGB attention 质量仍是原始完整值；不把阈值图当成新的模型性能证据。

复现：`python scripts/analysis/render_geoeffect_attention_thresholded.py`（CPU，无需新推理）。具体阈值见 `display_settings.json`。
