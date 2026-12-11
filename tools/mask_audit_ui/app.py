"""Streamlit application for SAM3 mask quality review."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

from tools.mask_audit_ui.audit_service import (
    load_audit,
    run_existing_audit,
    task_coverage_rows,
)
from tools.mask_audit_ui.database import (
    ERROR_TYPES,
    REVIEW_STATUSES,
    AuditDatabase,
    build_repair_plan,
    export_repair_plan,
    export_reviews,
)
from tools.mask_audit_ui.sampling import (
    SamplingFilters,
    candidate_pairs,
    create_sample_manifest,
)
from tools.mask_audit_ui.store import (
    MaskStore,
    StoreError,
    VideoFrameCache,
    render_views,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = Path("/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2")
DEFAULT_STORE = DEFAULT_DATA_ROOT / "libero_sam3_masks_final_8gpu" / "merged"
DEFAULT_DB = REPO_ROOT / "var" / "mask_audit" / "mask_audit.sqlite3"


st.set_page_config(
    page_title="SAM3 Mask Audit",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
      .block-container {padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1800px;}
      [data-testid="stMetric"] {background:#f7f8fa; border:1px solid #e3e6ea; padding:.6rem .8rem; border-radius:.35rem;}
      [data-testid="stAlert"] {padding:.65rem .9rem;}
      .audit-meta {font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:.78rem; color:#4a5568;}
      .status-pass {color:#147d42; font-weight:650;}
      .status-fail {color:#b42318; font-weight:650;}
      div[data-testid="stImage"] img {border:1px solid #d7dce2;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _path_env(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, str(default))).expanduser().resolve()


STORE_PATH = _path_env("MASK_AUDIT_STORE", DEFAULT_STORE)
DATA_ROOT = _path_env("MASK_AUDIT_DATA_ROOT", DEFAULT_DATA_ROOT)
DB_PATH = _path_env("MASK_AUDIT_DB", DEFAULT_DB)
EXPORT_DIR = _path_env("MASK_AUDIT_EXPORT_DIR", DB_PATH.parent / "exports")


@st.cache_resource(show_spinner="打开 mmap store…")
def get_store(store_path: str, data_root: str) -> MaskStore:
    return MaskStore(store_path, data_root)


@st.cache_resource
def get_database(path: str) -> AuditDatabase:
    return AuditDatabase(path)


@st.cache_resource
def get_video_cache(max_frames: int = 96) -> VideoFrameCache:
    return VideoFrameCache(max_frames=max_frames)


def fail_page(message: str) -> None:
    st.error(message)
    st.code(
        f"MASK_AUDIT_STORE={STORE_PATH}\nMASK_AUDIT_DATA_ROOT={DATA_ROOT}\nMASK_AUDIT_DB={DB_PATH}"
    )
    st.stop()


try:
    store = get_store(str(STORE_PATH), str(DATA_ROOT))
    database = get_database(str(DB_PATH))
except (StoreError, OSError, ValueError) as exc:
    fail_page(f"平台初始化失败：{exc}")


DERIVED_AUDIT = DB_PATH.parent / f"audit_{store.mask_version_hash[:16]}.json"


def sidebar() -> str:
    with st.sidebar:
        st.subheader("SAM3 Mask Audit")
        page = st.radio(
            "工作区",
            ("自动审计", "抽检批次", "样本审计", "报告与纠错规划"),
            label_visibility="collapsed",
        )
        if store.complete:
            st.success("COMPLETE · 可进入最终训练质检")
        else:
            st.error("INCOMPLETE · 仅供预览，禁止作为最终训练数据")
        st.caption(f"Store: `{store.root}`")
        st.caption(f"Data: `{store.data_root}`")
        st.caption(f"DB: `{database.path}`")
        st.caption(f"Version: `{store.mask_version_hash[:16]}`")
        if st.button("刷新 store / 清理视频缓存", width="stretch"):
            get_video_cache().clear()
            get_store.clear()
            st.rerun()
        return page


def audit_report() -> tuple[dict[str, Any] | None, str | None]:
    return load_audit(store, DERIVED_AUDIT)


def frame_filters(prefix: str, *, compact: bool = False) -> SamplingFilters:
    suites = sorted({episode.suite for episode in store.episodes})
    tasks = sorted({episode.task for episode in store.episodes})
    if compact:
        suite_values = st.multiselect("Suite", suites, key=f"{prefix}_suite")
        task_values = st.multiselect("Task", tasks, key=f"{prefix}_task")
    else:
        c1, c2, c3 = st.columns((1, 2.2, 1))
        suite_values = c1.multiselect("Suite", suites, key=f"{prefix}_suite")
        task_values = c2.multiselect("Task", tasks, key=f"{prefix}_task")
        camera_values = c3.multiselect(
            "Camera", ("external", "wrist"), key=f"{prefix}_camera"
        )
    if compact:
        camera_values = st.multiselect(
            "Camera", ("external", "wrist"), key=f"{prefix}_camera"
        )
    c1, c2, c3 = st.columns(3)
    validity = c1.selectbox(
        "有效性", ("all", "valid", "invalid"), key=f"{prefix}_validity"
    )
    confidence = c2.slider(
        "Confidence", 0.0, 1.0, (0.0, 1.0), 0.01, key=f"{prefix}_confidence"
    )
    area_ceiling = max(0.5, float(store.manifest.get("max_area_ratio", 0.5)))
    area = c3.slider(
        "Area ratio",
        0.0,
        area_ceiling,
        (0.0, area_ceiling),
        0.001,
        key=f"{prefix}_area",
    )
    episode_text = st.text_input(
        "Episode position（可选，逗号分隔）",
        key=f"{prefix}_episodes",
        placeholder="例如 0, 17, 120",
    )
    try:
        episode_positions = tuple(
            int(value.strip()) for value in episode_text.split(",") if value.strip()
        )
    except ValueError:
        st.warning("Episode position 只能是逗号分隔的整数；本次忽略该过滤器。")
        episode_positions = ()
    return SamplingFilters(
        suites=tuple(suite_values),
        tasks=tuple(task_values),
        cameras=tuple(camera_values),
        validity=validity,
        min_confidence=confidence[0] if confidence[0] > 0 else None,
        max_confidence=confidence[1] if confidence[1] < 1 else None,
        min_area_ratio=area[0] if area[0] > 0 else None,
        max_area_ratio=area[1] if area[1] < area_ceiling else None,
        episode_positions=episode_positions,
    )


def quality_histogram(name: str, low: float, high: float) -> dict[str, list[Any]]:
    edges = np.linspace(low, high, 25)
    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    for start, end in store.iter_chunks():
        observed = np.asarray(
            store.arrays["processed"][start:end], dtype=np.bool_
        ).copy()
        observed &= np.asarray(store.arrays["valid"][start:end], dtype=np.bool_)
        values = np.asarray(store.arrays[name][start:end])[observed]
        if values.size:
            counts += np.histogram(values, bins=edges)[0]
    labels = [
        f"{edges[index]:.3f}–{edges[index + 1]:.3f}" for index in range(len(counts))
    ]
    return {"bin": labels, "count": counts.tolist()}


def automatic_audit_page() -> None:
    st.title("自动审计")
    if not store.complete:
        st.error(
            "当前 store 状态为 incomplete。页面允许只读预览正在生成的 shard，但统计会随生成进度变化，"
            "且该 store 不可作为最终训练输入。"
        )
    audit, audit_error = audit_report()
    processed_fraction = (
        float(audit["processed_fraction"])
        if audit and "processed_fraction" in audit
        else float(np.asarray(store.arrays["processed"]).mean())
    )
    observed = np.asarray(store.arrays["processed"], dtype=np.bool_)
    valid_fraction = (
        float(audit["valid_fraction_processed"])
        if audit and "valid_fraction_processed" in audit
        else float(np.asarray(store.arrays["valid"])[observed].mean())
        if observed.any()
        else 0.0
    )
    metrics = st.columns(6)
    metrics[0].metric("Store mode", "FINAL" if store.complete else "LIVE")
    metrics[1].metric("Processed", f"{processed_fraction:.2%}")
    metrics[2].metric("Valid / processed", f"{valid_fraction:.2%}")
    metrics[3].metric(
        "Endpoint pair valid",
        f"{float((audit or {}).get('endpoint_pair_valid_fraction', 0.0)):.2%}",
    )
    metrics[4].metric(
        "Missing prompt stats", int((audit or {}).get("missing_prompt_stats_count", 0))
    )
    metrics[5].metric(
        "Low-quality prompts", int((audit or {}).get("low_quality_prompt_count", 0))
    )
    left, right = st.columns((2, 1))
    with left:
        if store.prompt_stats_error:
            st.warning(store.prompt_stats_error)
        if audit_error:
            st.warning(audit_error)
        elif audit:
            st.caption(
                f"已读取审计报告：{DERIVED_AUDIT if DERIVED_AUDIT.exists() else store.root / 'audit.json'}"
            )
    with right:
        if st.button("调用 canonical audit 重新审计", type="primary", width="stretch"):
            with st.spinner("运行 scripts/mask/audit_mask_store.py…"):
                report, error = run_existing_audit(
                    store,
                    REPO_ROOT / "scripts" / "mask" / "audit_mask_store.py",
                    DERIVED_AUDIT,
                )
            if error:
                st.error(error)
            else:
                st.success(f"审计完成：{DERIVED_AUDIT}")
            if report is not None:
                st.rerun()

    st.subheader("40-task 覆盖与问题")
    rows = task_coverage_rows(store, audit)
    st.dataframe(
        rows,
        width="stretch",
        hide_index=True,
        height=min(720, 38 + 35 * len(rows)),
        column_config={
            "processed_fraction": st.column_config.ProgressColumn(format="percent"),
            "valid_fraction": st.column_config.ProgressColumn(format="percent"),
        },
    )

    st.subheader("质量分布")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Confidence · valid processed samples")
        st.bar_chart(quality_histogram("confidence", 0.0, 1.0), x="bin", y="count")
    with c2:
        st.caption("Area ratio · valid processed samples")
        st.bar_chart(quality_histogram("area_ratio", 0.0, 1.0), x="bin", y="count")
    if audit:
        c1, c2 = st.columns(2)
        c1.json(audit.get("confidence_quantiles_valid", {}), expanded=True)
        c2.json(audit.get("area_ratio_quantiles_valid", {}), expanded=True)
    else:
        st.info("运行 canonical audit 后显示 confidence / area quantiles。")

    with st.expander("按帧筛选与分页浏览", expanded=False):
        filters = frame_filters("dashboard")
        try:
            pairs = candidate_pairs(store, filters)
        except Exception as exc:
            st.error(f"筛选失败：{exc}")
            return
        st.caption(f"匹配 {len(pairs):,} 个已处理 frame-camera 样本。")
        page_size = st.selectbox("每页", (25, 50, 100, 200), index=1)
        max_page = max((len(pairs) - 1) // page_size, 0)
        page = st.number_input("页码（从 1 开始）", 1, max_page + 1, 1) - 1
        subset = pairs[int(page) * page_size : (int(page) + 1) * page_size]
        table = [store.sample_metadata(int(row[0]), int(row[1])) for row in subset]
        for item in table:
            item.pop("prompts", None)
        st.dataframe(table, width="stretch", hide_index=True, height=520)


def batches_page() -> None:
    st.title("抽检批次")
    if not store.complete:
        st.warning(
            "批次将记录 incomplete store 的版本哈希，仅用于预览；合并后应为 final store 新建批次。"
        )
    left, right = st.columns((1.35, 1))
    with left:
        st.subheader("创建可复现批次")
        strategy = st.radio(
            "采样策略", ("task-balanced", "failure-driven", "random"), horizontal=True
        )
        c1, c2, c3 = st.columns(3)
        default_count = 240 if strategy == "task-balanced" else 120
        count = c1.number_input("样本数", 1, 5000, default_count)
        seed = c2.number_input("Seed", 0, 2**31 - 1, 20260715)
        exclude_reviewed = c3.checkbox("排除已审计", value=True)
        name = st.text_input("批次名称", placeholder="例如 final-v1-task-balanced")
        with st.expander("筛选条件", expanded=False):
            filters = frame_filters("batch", compact=True)
        if st.button("创建并保存 sample manifest", type="primary"):
            excluded = (
                database.reviewed_pairs(store.mask_version_hash)
                if exclude_reviewed
                else set()
            )
            with st.spinner("按分层构建样本清单…"):
                manifest = create_sample_manifest(
                    store, strategy, int(count), int(seed), filters, excluded
                )
                batch_id = database.create_batch(name, manifest)
                path = database.save_batch_manifest(batch_id, EXPORT_DIR / "batches")
            st.session_state["active_batch_id"] = batch_id
            st.success(f"创建 {manifest['actual_count']} 个样本；manifest: {path}")
    with right:
        st.subheader("策略说明")
        st.markdown(
            "- **task-balanced**：先覆盖 task、双相机、episode 前/中/后三段，再补充随机样本。\n"
            "- **failure-driven**：优先 invalid、低置信度、面积异常、prompt 低质量和 endpoint 失败。\n"
            "- **random**：从全部过滤后候选中无放回随机采样，不依赖 episodes.jsonl 顺序。"
        )
    st.subheader("已保存批次")
    batches = database.list_batches()
    if not batches:
        st.info("尚无抽检批次。")
        return
    display = [
        {
            "batch_id": row["batch_id"],
            "name": row["name"],
            "strategy": row["strategy"],
            "seed": row["seed"],
            "samples": row["actual_count"],
            "reviewed": row["reviewed_count"],
            "created_at": row["created_at"],
            "current_version": row["mask_version_hash"] == store.mask_version_hash,
        }
        for row in batches
    ]
    st.dataframe(display, width="stretch", hide_index=True, height=420)


def _batch_options() -> tuple[list[str], dict[str, dict[str, Any]]]:
    batches = database.list_batches()
    lookup = {row["batch_id"]: row for row in batches}
    options = [row["batch_id"] for row in batches]
    return options, lookup


def _image_for_frame(
    global_frame: int, camera_index: int
) -> tuple[Image.Image, Image.Image, Image.Image]:
    location = store.locate(global_frame)
    path = store.video_path(location.episode, camera_index)
    rgb = get_video_cache().read(path, location.local_frame)
    mask = store.decode_mask(global_frame, camera_index)
    return render_views(rgb, mask)


def _sequence_gif(global_frame: int, camera_index: int, radius: int = 4) -> bytes:
    location = store.locate(global_frame)
    start = max(location.episode.global_start, global_frame - radius)
    end = min(location.episode.global_end, global_frame + radius + 1)
    global_frames = list(range(start, end))
    local_frames = [value - location.episode.global_start for value in global_frames]
    path = store.video_path(location.episode, camera_index)
    decoded = get_video_cache().read_many(path, local_frames)
    frames: list[Image.Image] = []
    for current, local_frame in zip(global_frames, local_frames, strict=True):
        mask = store.decode_mask(current, camera_index)
        _, overlay, _ = render_views(decoded[local_frame], mask)
        frame = overlay.copy()
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 132, 18), fill=(0, 0, 0))
        draw.text((4, 3), f"global {current}", fill=(255, 255, 255))
        frames.append(frame)
    output = io.BytesIO()
    frames[0].save(
        output,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=180,
        loop=0,
    )
    return output.getvalue()


def review_page() -> None:
    st.title("样本审计")
    options, lookup = _batch_options()
    if not options:
        st.info("请先在“抽检批次”创建一个批次。")
        return
    default_batch = st.session_state.get("active_batch_id")
    default_index = options.index(default_batch) if default_batch in options else 0
    batch_id = st.selectbox(
        "抽检批次",
        options,
        index=default_index,
        format_func=lambda value: (
            f"{lookup[value]['name']} · {lookup[value]['actual_count']} samples · {value[:8]}"
        ),
    )
    st.session_state["active_batch_id"] = batch_id
    batch = database.get_batch(batch_id)
    if batch is None or not batch["samples"]:
        st.warning("该批次没有样本。")
        return
    version_matches = batch["mask_version_hash"] == store.mask_version_hash
    if not version_matches:
        st.error(
            "该批次属于不同 mask 版本。为避免把旧审计写到当前版本，页面只显示批次信息；请切换对应 store 或新建批次。"
        )
        st.json(
            {
                "batch_version": batch["mask_version_hash"],
                "current_version": store.mask_version_hash,
            }
        )
        return
    reviewer = st.text_input(
        "Reviewer", value=os.environ.get("MASK_AUDIT_REVIEWER", "researcher")
    )
    index_key = f"review_index_{batch_id}"
    if index_key not in st.session_state:
        st.session_state[index_key] = 0
    index = min(max(int(st.session_state[index_key]), 0), len(batch["samples"]) - 1)
    anchor = batch["samples"][index]
    episode = store.episodes[int(anchor["episode_position"])]
    nav1, nav2, nav3, nav4 = st.columns((1, 1, 2, 1))
    if nav1.button("← 上一个", width="stretch", disabled=index == 0):
        st.session_state[index_key] = index - 1
        st.rerun()
    if nav2.button(
        "下一个 →", width="stretch", disabled=index + 1 >= len(batch["samples"])
    ):
        st.session_state[index_key] = index + 1
        st.rerun()
    nav3.progress(
        (index + 1) / len(batch["samples"]),
        text=f"{index + 1} / {len(batch['samples'])}",
    )
    jump = nav4.number_input(
        "跳转", 1, len(batch["samples"]), index + 1, label_visibility="collapsed"
    )
    if int(jump) - 1 != index:
        st.session_state[index_key] = int(jump) - 1
        st.rerun()

    camera_index = int(anchor["camera_index"])
    timeline_key = f"timeline_{batch_id}_{index}"
    if timeline_key not in st.session_state:
        st.session_state[timeline_key] = int(anchor["global_frame"])

    def step_timeline(delta: int) -> None:
        current = int(st.session_state[timeline_key])
        st.session_state[timeline_key] = min(
            episode.global_end - 1,
            max(episode.global_start, current + delta),
        )

    c1, c2, c3 = st.columns((1, 5, 1))
    c1.button("−1 帧", width="stretch", on_click=step_timeline, args=(-1,))
    current_global = c2.slider(
        "Episode 时间轴（global frame）",
        episode.global_start,
        episode.global_end - 1,
        key=timeline_key,
    )
    c3.button("+1 帧", width="stretch", on_click=step_timeline, args=(1,))
    sample = store.sample_metadata(current_global, camera_index)
    try:
        rgb, overlay, mask_only = _image_for_frame(current_global, camera_index)
        view_columns = st.columns(3)
        view_columns[0].image(rgb, caption="RGB", width="stretch")
        view_columns[1].image(overlay, caption="Overlay · alpha 0.38", width="stretch")
        view_columns[2].image(mask_only, caption="Mask only", width="stretch")
    except (FileNotFoundError, IndexError, RuntimeError, StoreError) as exc:
        st.error(f"样本图像无法显示：{exc}")

    meta1, meta2, meta3, meta4, meta5 = st.columns(5)
    meta1.metric("Camera", sample["camera"])
    meta2.metric("Frame", f"{sample['local_frame']} / {episode.length - 1}")
    meta3.metric("Confidence", f"{sample['confidence']:.4f}")
    meta4.metric("Area ratio", f"{sample['area_ratio']:.5f}")
    meta5.metric("Valid", "YES" if sample["valid"] else "NO")
    st.markdown(
        f"<div class='audit-meta'>suite={sample['suite']} · task={sample['task']} · "
        f"episode={sample['episode_index']} (position {sample['episode_position']}) · "
        f"local/global={sample['local_frame']}/{sample['global_frame']} · "
        f"mask_version={sample['mask_version_hash'][:16]} · manifest={sample['manifest_sha'][:16]} · "
        f"prompt_map={sample['prompt_map_sha'][:16]} · checkpoint={sample['checkpoint_sha'][:16]}</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Prompt: " + (sample["prompt"] or "（该 episode-camera 尚无 prompt stats）")
    )

    seq_col, reason_col = st.columns((1, 2))
    with seq_col:
        if st.button("播放短时序（±4 帧 GIF）"):
            try:
                st.image(
                    _sequence_gif(current_global, camera_index),
                    caption="用于检查 drift / flicker",
                )
            except (FileNotFoundError, IndexError, RuntimeError, StoreError) as exc:
                st.error(f"时序解码失败：{exc}")
    with reason_col:
        if anchor.get("sampling_reasons"):
            st.info("Failure-driven 原因：" + ", ".join(anchor["sampling_reasons"]))

    existing = (
        database.get_review(
            store.mask_version_hash, current_global, camera_index, reviewer.strip()
        )
        if reviewer.strip()
        else None
    )
    widget_suffix = (
        f"{store.mask_version_hash}_{current_global}_{camera_index}_{reviewer}"
    )
    with st.form(f"review_form_{widget_suffix}"):
        status = st.radio(
            "审计状态",
            REVIEW_STATUSES,
            index=REVIEW_STATUSES.index(
                existing["status"] if existing else "unreviewed"
            ),
            horizontal=True,
        )
        errors = st.multiselect(
            "错误类型",
            ERROR_TYPES,
            default=existing["error_types"] if existing else [],
        )
        severity = st.select_slider(
            "严重程度（0=无，4=阻断）",
            options=(0, 1, 2, 3, 4),
            value=int(existing["severity"] if existing else 0),
        )
        notes = st.text_area("备注", value=existing["notes"] if existing else "")
        suggested_prompt = st.text_input(
            "建议 prompt", value=existing["suggested_prompt"] if existing else ""
        )
        needs_regeneration = st.checkbox(
            "需要定向重新生成",
            value=bool(existing["needs_regeneration"] if existing else False),
        )
        save, save_next = st.columns(2)
        save_clicked = save.form_submit_button("保存", width="stretch")
        next_clicked = save_next.form_submit_button(
            "保存并下一个", type="primary", width="stretch"
        )
    if save_clicked or next_clicked:
        try:
            database.upsert_review(
                sample,
                reviewer,
                status,
                errors,
                severity,
                notes,
                suggested_prompt,
                needs_regeneration,
                batch_id,
            )
        except ValueError as exc:
            st.error(str(exc))
        else:
            if next_clicked and index + 1 < len(batch["samples"]):
                st.session_state[index_key] = index + 1
                st.rerun()
            st.success("审计记录已 upsert 到独立 SQLite；原始 store 未修改。")


def reports_page() -> None:
    st.title("报告与纠错规划")
    include_old = st.checkbox("包含旧 mask 版本记录", value=False)
    reviews = database.list_reviews(None if include_old else store.mask_version_hash)
    current_count = sum(
        row["mask_version_hash"] == store.mask_version_hash for row in reviews
    )
    old_count = len(reviews) - current_count
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", len(reviews))
    c2.metric("Pass", sum(row["status"] == "pass" for row in reviews))
    c3.metric("Fail", sum(row["status"] == "fail" for row in reviews))
    c4.metric("Old-version", old_count)
    if reviews:
        table = []
        for row in reviews:
            value = dict(row)
            value["error_types"] = ", ".join(value["error_types"])
            table.append(value)
        st.dataframe(table, width="stretch", hide_index=True, height=500)
    else:
        st.info("当前范围没有审计记录。")

    st.subheader("失败聚合")
    failures = [row for row in reviews if row["status"] == "fail"]
    aggregate: dict[tuple[str, str, str, str], int] = {}
    for row in failures:
        errors = row["error_types"] or ["unspecified"]
        for error in errors:
            key = (row["task"], row["prompt"], row["camera"], error)
            aggregate[key] = aggregate.get(key, 0) + 1
    st.dataframe(
        [
            {
                "task": key[0],
                "prompt": key[1],
                "camera": key[2],
                "error_type": key[3],
                "count": value,
            }
            for key, value in sorted(aggregate.items(), key=lambda item: -item[1])
        ],
        width="stretch",
        hide_index=True,
        height=360,
    )

    report_col, repair_col = st.columns(2)
    with report_col:
        if st.button("导出 JSON / CSV / Markdown", type="primary", width="stretch"):
            paths = export_reviews(reviews, EXPORT_DIR)
            st.success("\n".join(f"{name}: {path}" for name, path in paths.items()))
    with repair_col:
        if st.button("导出 repair_plan.json", width="stretch"):
            path = export_repair_plan(reviews, EXPORT_DIR / "repair_plan.json")
            st.success(f"已导出：{path}")
    plan = build_repair_plan(reviews)
    st.subheader("建议重新生成的 task（仅规划，不会启动 GPU）")
    if plan["suggested_regeneration_tasks"]:
        st.code("\n".join(plan["suggested_regeneration_tasks"]))
    else:
        st.caption("暂无已确认需要重新生成的 task。")
    with st.expander("Repair plan 预览"):
        st.json(plan, expanded=False)


page = sidebar()
if page == "自动审计":
    automatic_audit_page()
elif page == "抽检批次":
    batches_page()
elif page == "样本审计":
    review_page()
else:
    reports_page()
