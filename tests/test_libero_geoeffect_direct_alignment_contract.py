from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_direct_alignment_launcher_is_from_init_and_never_loads_teacher_sidecars():
    launcher = (
        REPO_ROOT
        / "scripts/flux2/run_libero_geoeffect_direct_from_init_30k_8gpu.sh"
    ).read_text(encoding="utf-8")

    assert "STEPS=30000" in launcher
    assert '"resume=null"' in launcher
    assert "libero_flux2_klein_4b_geoeffect_direct_from_init_imagewam" in launcher
    assert "action_dit_flux2_4b_libero_init.pt" in launcher
    assert "mask_sidecar_dir=" not in launcher
    assert "geometry_sidecar_dir=" not in launcher
    assert "BASE_CHECKPOINT" not in launcher


def test_direct_alignment_pipeline_trains_then_runs_paired_plain_imagewam_eval():
    pipeline = (
        REPO_ROOT
        / "scripts/flux2/run_libero_geoeffect_direct_from_init_train_eval_8gpu.sh"
    ).read_text(encoding="utf-8")
    evaluator = (
        REPO_ROOT
        / "scripts/flux2/run_eval_libero_geoeffect_direct_from_init_8gpu.sh"
    ).read_text(encoding="utf-8")

    assert pipeline.index("direct_from_init_30k_8gpu.sh") < pipeline.index(
        "run_eval_libero_geoeffect_direct_from_init_8gpu.sh"
    )
    assert "TASK=libero_flux2_klein_4b_base_imagewam" in evaluator
    assert "EVALUATION.mask_provider=none" in evaluator
    assert "--arm \"imagewam=" in evaluator
    assert "--arm \"direct_alignment=" in evaluator

