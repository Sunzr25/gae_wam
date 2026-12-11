from __future__ import annotations

import ast
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_get_max_steps(*, libero_pro: bool):
    source = (PROJECT_ROOT / "experiments/libero/eval_libero_single.py").read_text(
        encoding="utf-8"
    )
    module = ast.parse(source)
    function = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "_get_max_steps"
    )
    namespace = {"is_libero_pro": lambda: libero_pro}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "<max_steps>", "exec"), namespace)
    return namespace["_get_max_steps"]


@pytest.mark.parametrize(
    ("suite", "expected"),
    [
        ("libero_spatial", 400),
        ("libero_object", 400),
        ("libero_goal", 400),
        ("libero_10", 700),
        ("libero_90", 700),
        ("libero_goal_object", 400),
    ],
)
def test_standard_libero_step_budget_accepts_official_and_axis_suites(
    suite: str, expected: int
) -> None:
    assert _load_get_max_steps(libero_pro=False)(suite) == expected


@pytest.mark.parametrize(
    ("suite", "expected"),
    [
        ("libero_spatial", 220),
        ("libero_object", 280),
        ("libero_goal", 300),
        ("libero_10", 520),
        ("libero_goal_env", 300),
    ],
)
def test_libero_pro_step_budget_accepts_official_and_axis_suites(
    suite: str, expected: int
) -> None:
    assert _load_get_max_steps(libero_pro=True)(suite) == expected
