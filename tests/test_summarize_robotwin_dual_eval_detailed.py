from scripts.analysis.summarize_robotwin_dual_eval_detailed import render_markdown


def test_render_markdown_handles_task_with_no_successful_episode():
    efficiency = {
        "mean_action_steps": 800.0,
        "median_action_steps": 800.0,
        "p90_action_steps": 800.0,
        "mean_action_steps_success": None,
        "mean_action_steps_failure": 800.0,
        "timeout_count": 1,
        "timeout_fraction": 1.0,
    }
    arm = {
        "successes": 0,
        "episodes": 1,
        "success_rate": 0.0,
        "wilson_95ci": [0.0, 0.79],
        "efficiency": efficiency,
    }
    report = {
        "phases": {
            "clean": {
                "arms": {"imagewam": arm, "geoeffect_imagewam": arm},
                "paired": {
                    "success_rate_delta": 0.0,
                    "geoeffect_wins": 0,
                    "geoeffect_losses": 0,
                    "ties": 1,
                    "exact_mcnemar_p": 1.0,
                    "task_stratified_bootstrap_95ci": [0.0, 0.0],
                },
                "contract": {
                    "tasks": 1,
                    "episodes_per_task": 1,
                    "action_horizon": 16,
                    "replan_steps": 16,
                    "num_inference_steps": 10,
                },
                "per_task": {
                    "handover_block": {
                        "episodes": 1,
                        "imagewam_successes": 0,
                        "geoeffect_successes": 0,
                        "imagewam_success_rate": 0.0,
                        "geoeffect_success_rate": 0.0,
                        "paired_delta": 0.0,
                        "geoeffect_wins": 0,
                        "geoeffect_losses": 0,
                        "imagewam_efficiency": efficiency,
                        "geoeffect_efficiency": efficiency,
                    }
                },
            }
        }
    }

    markdown = render_markdown(report)
    assert "| handover_block | — | — |" in markdown
