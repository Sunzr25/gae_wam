from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scripts.setup.audit_robotwin2_planner_readiness import (
    EXPECTED_CUROBO_COMMIT,
    EXPECTED_CUROBO_TAG,
    PlannerReadinessError,
    inspect_curobo_source,
    inspect_planner_configs,
)
from scripts.setup.prepare_robotwin2_planner_configs import (
    PlannerConfigSetupError,
    materialize_configs,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _planner_config(root: Path, side: str) -> dict:
    prefix = "fl" if side == "left" else "fr"
    links = [f"{prefix}_base_link"] + [f"{prefix}_link{i}" for i in range(1, 9)]
    links.append(f"{side}_camera")
    return {
        "robot_cfg": {
            "kinematics": {
                "use_usd_kinematics": False,
                "urdf_path": (
                    "${ASSETS_PATH}/assets/embodiments/aloha-agilex/"
                    "urdf/arx5_description_isaac.urdf"
                ),
                "asset_root_path": None,
                "base_link": f"{prefix}_base_link",
                "ee_link": f"{prefix}_link6",
                "collision_link_names": links,
                "collision_spheres": (
                    "${ASSETS_PATH}/assets/embodiments/aloha-agilex/"
                    f"collision_aloha_{side}.yml"
                ),
                "mesh_link_names": links,
                "cspace": {
                    "joint_names": [f"{prefix}_joint{i}" for i in range(1, 9)]
                },
            }
        },
        "planner": {"frame_bias": [0.0, 0.0, 0.0]},
    }


def _write_fixture(root: Path) -> Path:
    embodiment = root / "assets" / "embodiments" / "aloha-agilex"
    (embodiment / "urdf").mkdir(parents=True)
    (embodiment / "meshes").mkdir()
    (embodiment / "meshes" / "arm.STL").write_bytes(b"solid arm\nendsolid arm\n")

    link_xml = []
    for side, prefix in (("left", "fl"), ("right", "fr")):
        names = [f"{prefix}_base_link"] + [f"{prefix}_link{i}" for i in range(1, 9)]
        for name in names:
            link_xml.append(
                f'<link name="{name}"><collision><geometry><mesh '
                'filename="aloha_maniskill_sim/meshes/arm.STL"/>'
                "</geometry></collision></link>"
            )
        link_xml.append(
            f'<link name="{side}_camera"><collision><geometry>'
            '<box size="0.1 0.1 0.1"/></geometry></collision></link>'
        )
    (embodiment / "urdf" / "arx5_description_isaac.urdf").write_text(
        "<robot name=\"fixture\">" + "".join(link_xml) + "</robot>",
        encoding="utf-8",
    )

    for side, prefix in (("left", "fl"), ("right", "fr")):
        config = _planner_config(root, side)
        (embodiment / f"curobo_{side}_tmp.yml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        links = config["robot_cfg"]["kinematics"]["collision_link_names"]
        spheres = {
            name: [{"center": [0.0, 0.0, 0.0], "radius": 0.02}]
            for name in links
        }
        (embodiment / f"collision_aloha_{side}.yml").write_text(
            yaml.safe_dump({"collision_spheres": spheres}), encoding="utf-8"
        )
    return embodiment


def test_materializer_is_exact_atomic_and_idempotent(tmp_path: Path) -> None:
    embodiment = _write_fixture(tmp_path)
    first = materialize_configs(tmp_path)
    second = materialize_configs(tmp_path)
    assert [entry["result"] for entry in first["configs"]] == ["created", "created"]
    assert [entry["result"] for entry in second["configs"]] == [
        "reused_exact",
        "reused_exact",
    ]
    for side in ("left", "right"):
        text = (embodiment / f"curobo_{side}.yml").read_text(encoding="utf-8")
        assert "${ASSETS_PATH}" not in text
        assert str(tmp_path.resolve()) in text


def test_materializer_refuses_to_overwrite_conflict(tmp_path: Path) -> None:
    embodiment = _write_fixture(tmp_path)
    target = embodiment / "curobo_right.yml"
    target.write_text("user-owned: true\n", encoding="utf-8")
    with pytest.raises(PlannerConfigSetupError, match="Refusing to overwrite"):
        materialize_configs(tmp_path)
    assert target.read_text(encoding="utf-8") == "user-owned: true\n"
    assert not (embodiment / "curobo_left.yml").exists()


def test_static_config_audit_checks_urdf_spheres_and_collision_meshes(
    tmp_path: Path,
) -> None:
    embodiment = _write_fixture(tmp_path)
    materialize_configs(tmp_path)
    report = inspect_planner_configs(tmp_path)
    assert report["official_template_transform_exact"] is True
    assert [side["collision_spheres"] for side in report["sides"]] == [10, 10]
    assert all(side["collision_meshes"] for side in report["sides"])

    (embodiment / "meshes" / "arm.STL").write_bytes(b"")
    with pytest.raises(PlannerReadinessError, match="collision mesh"):
        inspect_planner_configs(tmp_path)


def test_checked_out_curobo_source_is_the_pinned_official_tag() -> None:
    report = inspect_curobo_source(REPO_ROOT / "third_party" / "RoboTwin")
    assert report["tag"] == EXPECTED_CUROBO_TAG
    assert report["commit"] == EXPECTED_CUROBO_COMMIT
    assert report["origin"].removesuffix(".git") == "https://github.com/NVlabs/curobo"
