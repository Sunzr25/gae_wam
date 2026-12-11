# EffectWAM mechanism analysis: paper figure package

Open the HTML report (not included in this archive). Main figure: `figures/mechanism_viewpoint_main.pdf`.

All figures use existing records only. See [中文报告](report_zh.md), [captions](captions_en.md), [view probe blockers](view_probe/README.md), and `validation_report.json`.

CPU reproduction from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/prepare_mechanism_paper_20260915.py \
--output artifacts/mechanism_analysis/reproduce_new --bootstrap-samples 20000
```

Outputs refuse overwrite. New output files are readable; source files and ongoing experiments are not modified.
