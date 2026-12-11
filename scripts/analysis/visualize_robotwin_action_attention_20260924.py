"""RoboTwin Action->RGB maps using the unchanged LIBERO observational observer."""
import argparse
import csv
import gc
import html
import json
from pathlib import Path
import time
import zipfile
from types import SimpleNamespace

import av
from hydra.utils import instantiate
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import pyarrow.parquet as pq
import torch

from scripts.analysis.visualize_geoeffect_action_attention import Capture, LAYERS, observational_attention, self_test, write_json
from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from gae_wam.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
from experiments.robotwin.imagewam_policy.deploy_policy import _filter_model_cfg_for_target, WorldActionRobotWinPolicy

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'artifacts/robotwin_closed_loop_gallery/20260917_r1'
DATA = Path('/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified')
TASKS = ('adjust_bottle', 'beat_block_hammer', 'blocks_ranking_rgb', 'blocks_ranking_size', 'handover_block', 'move_stapler_pad')
FRACTIONS = (.10, .35, .60, .85)
ARMS = ('imagewam', 'effectwam')
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
CAMERA_LABELS = ('head_camera', 'left_camera (wrist)', 'right_camera (wrist)')

RECTS = ((0, 0, 256, 192), (0, 192, 128, 288), (128, 192, 256, 288))


def read_rgb(video, timestamp):
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        container.seek(max(0, int(timestamp/float(stream.time_base))), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            actual = float(frame.pts*stream.time_base)
            if actual >= timestamp - .5/30:
                if abs(actual-timestamp) > .5/30 + 1e-5:
                    raise ValueError(f'RGB/state timestamp mismatch: {video}: {actual} vs {timestamp}')
                return frame.to_ndarray(format='rgb24'), actual
    raise ValueError(f'No video frame at {timestamp}: {video}')


def prepare(out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    sources = json.loads((SOURCE/'source_manifest.json').read_text())
    cfgs = {a: OmegaConf.load(SOURCE/f'resolved_configs/{a}_clean.yaml') for a in ARMS}
    assert OmegaConf.to_container(cfgs['imagewam'].model) == OmegaConf.to_container(cfgs['effectwam'].model)
    processors = {}
    for arm in ARMS:
        assert cfgs[arm].model.qwen_context_len == 128 and not cfgs[arm].model.mask_enabled
        assert cfgs[arm].EVALUATION.robotwin_camera_layout == 'compact_288x256'
        assert Path(sources[arm]['checkpoint']['checkpoint']).is_file()
        processors[arm] = instantiate(cfgs[arm].data.train.processor).eval()
        processors[arm].set_normalizer_from_stats(load_dataset_stats_from_json(sources[arm]['checkpoint']['stats']))
    columns = ['episode_index', 'data/chunk_index', 'data/file_index', 'tasks', 'length']
    for cam in CAMERAS:
        columns += [f'videos/observation.images.{cam}/{k}' for k in ('chunk_index', 'file_index', 'from_timestamp')]
    episodes = pq.read_table(DATA/'meta/episodes/chunk-000/file-000.parquet', columns=columns).to_pylist()
    train_ids = set(json.loads((DATA.parent/'imagewam_prepared/lerobot_v3_index_clean_train.json').read_text())['roots'][0]['episodes'])
    samples = []
    for task in TASKS:

        episode_id = OFFICIAL_TASK_NAMES.index(task)*550
        ep = episodes[episode_id]
        assert ep['episode_index'] == episode_id and len(ep['tasks']) == 1
        parquet = DATA/f'data/chunk-{ep["data/chunk_index"]:03d}/file-{ep["data/file_index"]:03d}.parquet'
        table = pq.read_table(parquet, columns=['episode_index', 'frame_index', 'timestamp', 'observation.state'],
                              filters=[('episode_index', '=', episode_id)]).to_pylist()
        rows = {r['frame_index']: r for r in table}
        assert len(rows) == ep['length']
        for fraction in FRACTIONS:
            frame_index = round((ep['length']-1)*fraction)
            row = rows[frame_index]
            assert row['episode_index'] == episode_id
            state = torch.tensor(row['observation.state'], dtype=torch.float32)[None]
            normalized = []
            for arm in ARMS:
                p = processors[arm]
                batch = p.action_state_transform({'state': {'default': state.clone()}})
                normalized.append(p.normalizer.forward(batch)['state']['default'])
            assert torch.equal(*normalized), 'Different effective proprio normalization'
            sid = f'{task}__ep{episode_id:05d}__f{frame_index:04d}'
            dest = out/'inputs'/sid
            dest.mkdir(parents=True)
            images, frame_sources = [], []
            for cam, rect, label in zip(CAMERAS, RECTS, CAMERA_LABELS):
                prefix = f'videos/observation.images.{cam}'
                video = DATA/f'{prefix}/chunk-{ep[prefix+"/chunk_index"]:03d}/file-{ep[prefix+"/file_index"]:03d}.mp4'
                timestamp = ep[prefix+'/from_timestamp'] + row['timestamp']
                native, actual = read_rgb(video, timestamp)
                Image.fromarray(native).save(dest/f'{cam}.png')
                images.append(np.asarray(Image.fromarray(native).resize((rect[2]-rect[0], rect[3]-rect[1]), Image.Resampling.BILINEAR)))
                frame_sources.append(dict(camera=label, dataset_camera=cam, video=str(video),
                                          requested_timestamp=timestamp, actual_timestamp=actual,
                                          native_shape=list(native.shape), mosaic_rectangle=rect))
            rgb = np.concatenate([images[0], np.concatenate(images[1:], axis=1)], axis=0)
            assert rgb.shape == (288, 256, 3)
            Image.fromarray(rgb).save(dest/'rgb.png')
            np.savez_compressed(dest/'input.npz', rgb=rgb, raw_state=state.numpy(), proprio=normalized[0].numpy())
            samples.append(dict(identity_id=sid, task=task, episode=episode_id, frame=frame_index,
                                fraction=fraction, timestamp=row['timestamp'], language=ep['tasks'][0],
                                prompt=DEFAULT_PROMPT.format(task=ep['tasks'][0]), data_parquet=str(parquet),
                                source_split='training' if episode_id in train_ids else 'validation',
                                camera_sources=frame_sources, evaluation_seed=None, outcome=None))
        print(f'Prepared {task}: episode={episode_id}, {ep["tasks"][0]}', flush=True)
    (out/'resolved_configs').mkdir()
    for arm in ARMS:
        OmegaConf.save(cfgs[arm], out/f'resolved_configs/{arm}.yaml')
    manifest = dict(benchmark='RoboTwin', source='Existing clean demonstration RGB + same-frame proprio',
                    selection='Six previously browsed task types; first clean episode; fixed 10/35/60/85% frame indices, before seeing maps. No outcome/attention filtering.',
                    task_mapping_source=str(ROOT/'scripts/geometry/export_robotwin2_official_raw.py'),
                    arms=sources, training_seed=42, inference_noise_seed=42, evaluation_seed=None,
                    qwen_context=128, mask_input=False, teacher_used=False,
                    camera_layout='compact_288x256', native_attention_grid=[18,16],
                    action_horizon=16, denoising_steps=10, layers_zero_indexed=LAYERS,
                    attention='Same LIBERO observer: FP32 post-RoPE QK softmax beside unchanged SDPA; all heads averaged; retain layer/denoise/action-query dimensions.',
                    effective_proprio_exact_equal=True, samples=samples)
    write_json(out/'source_manifest.json', manifest)


def infer(out, arm):
    torch.set_num_threads(4)
    manifest = json.loads((out/'source_manifest.json').read_text())
    dest = out/arm
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(dest)
    dest.mkdir(exist_ok=True)
    cfg = OmegaConf.load(out/f'resolved_configs/{arm}.yaml')
    config = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    config.load_text_encoder = arm == 'imagewam'

    config = _filter_model_cfg_for_target(config)
    started = time.monotonic()
    print(f'Loading {arm} on {torch.cuda.get_device_name(0)}', flush=True)
    model = instantiate(config, model_dtype=torch.bfloat16, device='cuda:0')
    model.load_checkpoint(manifest['arms'][arm]['checkpoint']['checkpoint'])
    model = model.to('cuda:0').eval()
    audit = model.last_checkpoint_load_audit
    assert audit['source'] == 'mot' and not audit['missing_keys'] and not audit['unexpected_keys']
    assert audit['proprio_encoder'] == 'loaded_strict'
    assert not model.geometric_effect_enabled and not model.target_module_enabled
    write_json(dest/'effective_model_config.json', OmegaConf.to_container(config, resolve=True))
    load_seconds = time.monotonic()-started
    print(f'Loaded {arm} in {load_seconds:.1f}s; strict action-path weights passed', flush=True)
    contexts = {}
    (out/'text_context').mkdir(exist_ok=True)
    for sample in manifest['samples']:
        if sample['task'] in contexts:
            continue
        path = out/'text_context'/f'{sample["task"]}.pt'
        if arm == 'imagewam':
            with torch.no_grad():
                context, mask = model._prepare_flux2_infer_text(sample['prompt'], None, None)
            assert context.shape[1] == mask.shape[1] == 128
            payload = dict(context=context.cpu(), mask=mask.cpu(), prompt=sample['prompt'])
            torch.save(payload, path)
        else:
            payload = torch.load(path, map_location='cpu', weights_only=True)
            assert payload['prompt'] == sample['prompt']
        contexts[sample['task']] = payload
    original = observational_attention(model.mot)
    checks = []
    torch.cuda.reset_peak_memory_stats()
    infer_start = time.monotonic()
    for index, sample in enumerate(manifest['samples']):
        sid = sample['identity_id']
        with np.load(out/'inputs'/sid/'input.npz') as inp:
            rgb, proprio = inp['rgb'].copy(), inp['proprio'].copy()
        payload = contexts[sample['task']]
        image = torch.from_numpy(rgb).permute(2,0,1)[None].to('cuda:0', dtype=torch.bfloat16)
        image = image*(2.0/255.0)-1.0
        kwargs = dict(prompt=None, input_image=image, proprio=torch.from_numpy(proprio),
                      context=payload['context'], context_mask=payload['mask'],
                      action_horizon=16, num_inference_steps=10,
                      sigma_shift=cfg.EVALUATION.get('sigma_shift'), seed=42, rand_device='cpu')
        normal = None
        if index == 0:
            model.mot._mixed_attention = original
            with torch.no_grad():
                normal = model.infer_action_flux2(**kwargs)['action']
            observational_attention(model.mot)
        capture = Capture()
        model.mot.action_attention_capture = capture
        with torch.no_grad():
            action = model.infer_action_flux2(**kwargs)['action']
        delattr(model.mot, 'action_attention_capture')
        assert torch.isfinite(action).all() and capture.grid == (18,16)
        if normal is not None:
            error = float((normal-action).abs().max())
            assert torch.equal(normal, action), 'Observer changed original SDPA action outputs'
            checks.append(dict(identity_id=sid, max_abs_action_error=error, exact_equal=True))
            print(f'Pilot passed: {arm} exact action equality, error={error}', flush=True)
        rows = sorted(capture.rows, key=lambda r: (r['layer'],r['step']))
        assert len(rows) == 60
        maps = np.stack([r['map'] for r in rows]).reshape(6,10,16,18,16)
        masses = {k: np.stack([r[k] for r in rows]).reshape(6,10,16)
                  for k in ('text_proprio_mass','action_self_mass')}
        assert np.allclose(maps.sum((-1,-2))+masses['text_proprio_mass']+masses['action_self_mass'], 1, atol=2e-6)
        np.savez_compressed(dest/f'{sid}.npz', maps=maps, action=action.float().cpu().numpy(), **masses)
        print(f'{arm} {index+1}/{len(manifest["samples"])} elapsed={time.monotonic()-infer_start:.1f}s', flush=True)
    write_json(dest/'inference_audit.json', dict(checkpoint=manifest['arms'][arm]['checkpoint']['checkpoint'],
               checkpoint_load_audit=audit, equivalence_checks=checks, load_seconds=load_seconds,
               inference_seconds=time.monotonic()-infer_start, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               samples=len(manifest['samples']), text='Identical shared Qwen128 tensors encoded once from local official encoder'))
    model.mot._mixed_attention = original
    del model, original
    gc.collect()
    torch.cuda.empty_cache()


def upscale(value):
    assert value.shape == (18,16)
    dense = np.zeros((288,256), dtype=np.float32)
    for x0,y0,x1,y1 in RECTS:
        tile = value[y0//16:y1//16,x0//16:x1//16]
        dense[y0:y1,x0:x1] = np.asarray(Image.fromarray(tile.astype(np.float32)).resize((x1-x0,y1-y0), Image.Resampling.BILINEAR))
    return dense


def render(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm, TwoSlopeNorm
    manifest = json.loads((out/'source_manifest.json').read_text())
    maps, metrics = {}, []
    policy = SimpleNamespace(model=SimpleNamespace(device='cpu', torch_dtype=torch.bfloat16),
                             robotwin_camera_layout='compact_288x256')
    for sample in manifest['samples']:
        sid = sample['identity_id']
        source = out/'inputs'/sid
        obs = {'observation': {cam: {'rgb': np.asarray(Image.open(source/f'{raw}.png'))}
                               for cam,raw in zip(('head_camera','left_camera','right_camera'),CAMERAS)}}
        formal = WorldActionRobotWinPolicy._build_robotwin_image_tensor(policy,obs)
        rgb = np.asarray(Image.open(source/'rgb.png')).copy()
        actual = torch.from_numpy(rgb).permute(2,0,1)[None].to(torch.bfloat16)*(2./255.)-1.
        assert torch.equal(formal,actual), sid
        maps[sid] = {}
        for arm in ARMS:
            with np.load(out/arm/f'{sid}.npz') as payload:
                assert payload['maps'].shape == (6,10,16,18,16)
                raw = payload['maps'].astype(np.float64).mean((0,1,2))
                assert np.isfinite(raw).all() and raw.sum() > 0
                maps[sid][arm] = raw/raw.sum()
                metric = dict(identity_id=sid, task=sample['task'], frame=sample['frame'], method=arm,
                              rgb_mass=float(raw.sum()), text_proprio_mass=float(payload['text_proprio_mass'].mean()),
                              action_self_mass=float(payload['action_self_mass'].mean()))
                for label, rect in zip(CAMERAS,RECTS):
                    x0,y0,x1,y1 = rect
                    metric[label+'_mass'] = float(raw[y0//16:y1//16,x0//16:x1//16].sum())
                metrics.append(metric)
    pooled = np.concatenate([m.ravel() for pair in maps.values() for m in pair.values()])
    diffs = np.concatenate([(p['effectwam']-p['imagewam']).ravel() for p in maps.values()])
    vmax, dmax = float(pooled.max()), float(abs(diffs).max())
    norm, dnorm = PowerNorm(.5, vmin=0, vmax=vmax), TwoSlopeNorm(vmin=-dmax, vcenter=0, vmax=dmax)
    settings = dict(normalization='P(patch | all RGB); no per-view normalization, no post-threshold renormalization',
                    thresholds={}, vmax=vmax, difference_vmax=dmax,
                    population='All 24 common observations x both methods x 18x16 RGB patches',
                    interpolation='Bilinear separately within each camera; never across seams')
    metrics_by_key = {(r['identity_id'],r['method']):r for r in metrics}
    figures = out/'figures'

    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10, 'pdf.fonttype':42})
    def draw(selected, name, quantile):
        threshold = float(np.percentile(pooled, quantile)) if quantile else 0
        difference_threshold = float(np.percentile(abs(diffs), quantile)) if quantile else 0
        settings['thresholds'][str(quantile)] = dict(attention=threshold, absolute_difference=difference_threshold)
        fig, axes = plt.subplots(len(selected),4, figsize=(13.5,3.8*len(selected)+1.0), squeeze=False)
        for ri, sample in enumerate(selected):
            sid=sample['identity_id']
            rgb=np.asarray(Image.open(out/'inputs'/sid/'rgb.png'))
            for ci, ax in enumerate(axes[ri]):
                ax.imshow(rgb)
                if ci in (1,2):
                    arm=ARMS[ci-1]
                    dense=upscale(maps[sid][arm])
                    im=ax.imshow(dense,cmap='magma',norm=norm,alpha=np.where(dense>=threshold,.78,0),interpolation='nearest')
                    ax.set_title(f'{"ImageWAM" if ci==1 else "EffectWAM"}\nRGB mass {metrics_by_key[sid,arm]["rgb_mass"]:.1%}')
                elif ci==3:
                    dense=upscale(maps[sid]['effectwam']-maps[sid]['imagewam'])
                    dim=ax.imshow(dense,cmap='coolwarm',norm=dnorm,alpha=np.where(abs(dense)>=difference_threshold,.78,0),interpolation='nearest')
                    ax.set_title('EffectWAM - ImageWAM\nRed: more / Blue: less')
                else:
                    ax.set_title(f'{sample["task"]}\nDemo {sample["episode"]}, frame {sample["frame"]} ({sample["fraction"]:.0%})',fontsize=9)
                ax.axhline(191.5,color='white',lw=.6)
                ax.plot([127.5,127.5],[191.5,287.5],color='white',lw=.6)
                for x,y,text in ((5,8,'Head'),(4,202,'Left wrist'),(132,202,'Right wrist')):
                    ax.text(x,y,text,color='white',fontsize=7,va='top',bbox=dict(facecolor='black',alpha=.60,pad=1,edgecolor='none'))
                ax.axis('off')
        fig.suptitle(f'RoboTwin | Action-to-RGB attention | {"Unthresholded" if not quantile else "Shared Q"+str(quantile)}',fontsize=15,y=.995)
        fig.subplots_adjust(left=.02,right=.99,top=.95,bottom=.09,hspace=.22,wspace=.06)
        ca=fig.add_axes([.20,.055,.27,.01]);fig.colorbar(im,cax=ca,orientation='horizontal',ticks=[0,vmax/4,vmax/2,vmax],format='%.3f',label='Conditional RGB patch probability')
        ca=fig.add_axes([.62,.055,.27,.01]);fig.colorbar(dim,cax=ca,orientation='horizontal',ticks=[-dmax,0,dmax],format='%.3f',label='Signed conditional probability difference')
        fig.text(.5,.009,'Same observation, proprio, prompt and noise; 6 layers / 10 denoise steps / 16 action queries / all heads averaged.\nNative grid 18 x 16; camera-wise interpolation for display only. Attention is not causal attribution or rollout success.',ha='center',fontsize=8)
        stem=f'{name}_q{quantile}'
        fig.savefig(figures/f'{stem}.png',dpi=160,bbox_inches='tight')
        fig.savefig(figures/f'{stem}.pdf',bbox_inches='tight')
        plt.close(fig)
        return stem
    stems=[]
    for task in TASKS:
        selected=[s for s in manifest['samples'] if s['task']==task]
        for q in (0,90,95):
            stems.append(draw(selected,task,q))

    overview=draw([s for s in manifest['samples'] if s['fraction']==.60], 'overview',95)
    with (out/'attention_metrics.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(metrics[0]));writer.writeheader();writer.writerows(metrics)
    write_json(out/'display_settings.json',settings)
    body=['<!doctype html><meta charset="utf-8"><title>RoboTwin attention</title>',
          '<style>body{font:16px sans-serif;background:#eee;margin:24px}img{max-width:1150px;width:100%}section{margin:24px 0}a{margin:8px}</style>',
          '<h1>RoboTwin: ImageWAM / EffectWAM attention</h1>',
          '<p>三视角保持同一拼图。固定 24 个 clean 示范观测；不是闭环 rollout 或成功率证据。Q0=完整，Q90/Q95=全体样本和两模型共享阈值。颜色尺度全图共享。</p>',
          '<p><a href="README.md">说明与来源</a><a href="source_manifest.json">Manifest</a></p>',
          f'<a href="figures/{overview}.png"><img src="figures/{overview}.png"></a>']
    for task in TASKS:
        body += [f'<section><h2>{html.escape(task)}</h2>']
        for q in (0,90,95):
            body += [f'<a href="figures/{task}_q{q}.png">Q{q} PNG</a><a href="figures/{task}_q{q}.pdf">Q{q} PDF</a>']
        body += [f'<p><a href="figures/{task}_q95.png"><img loading="lazy" src="figures/{task}_q95.png"></a></p></section>']
        for sample in (s for s in manifest['samples'] if s['task']==task):
            sid=sample['identity_id']
            body += [f'<p>Demo frame {sample["frame"]}: '+
                     ' '.join(f'<a href="inputs/{sid}/{cam}.png">{label}</a>'
                              for cam,label in zip(CAMERAS,CAMERA_LABELS))+'</p>']
    (out/'index.html').write_text('\n'.join(body))
    audits={a:json.loads((out/a/'inference_audit.json').read_text()) for a in ARMS}
    write_json(out/'validation_report.json',dict(passed=True, paired_observations=24, tasks=6,
               original_outputs_exact_equal={a:audits[a]['equivalence_checks'] for a in ARMS},
               grid=[18,16], raw_frame_timestamp_tolerance_seconds=.5/30,
               formal_image_preprocessing_exact_equal=True,
               source_frames_and_states_matched=True, effective_proprio_exact_equal=True,
               text_tensors_shared=True, shared_color_scales=True, source_weights_modified=False,
               new_training=False,new_rollouts=False, offline_action_inferences=50,
               png_figures=len(stems)+1,pdf_figures=len(stems)+1))
    (out/'README.md').write_text('''# RoboTwin 三视角 Action→RGB attention

沿用 LIBERO 的 `visualize_geoeffect_action_attention.py` 的 Capture 与 observational_attention。
不是旧 Target3D attention，也不生成模拟热力图。

## 协议

- 使用此前主比较 ImageWAM / EffectWAM 的 train seed42、最终 30k checkpoint，**不是 E3/I1**。精确路径见 source_manifest.json。
- 六任务来自此前浏览过的任务类型；每任务固定第一个 clean 示范的 10%、35%、60%、85% 帧，共 24 个公共输入。不按本次 attention 优劣筛选。
- 这 24 帧都属于训练集示范，不是 held-out 测试；本轮使用当前可核实代码的 action-only 离线前向，不冒称历史 rollout 的逐条复现。
- 帧百分比只是示范进度，不冒称已标注的接近/接触/放置阶段。任务集合属于事后选择，不能代表全 50 任务总体统计。
- 保留正式 RoboTwin Qwen128（不是 LIBERO 的 Qwen512）、BF16、16 action horizon、10 去噪步、原 sigma shift，CPU noise seed42。这里没有 evaluation seed 或新闭环 outcome。
- 原始示范视频的准确 timestamp 解码，与同 frame_index 的 14 维关节状态对应。两个模型使用完全相同的归一化 proprio、三路 RGB、指令和 Qwen128 张量。
- head_camera 在上，left_camera/right_camera 腕部在下，保持正式输入 288×256 拼图。完整原始分辨率三路图保存在 inputs 下。
- 只走 action-only 部署路径：不运行 effect head、mask、teacher 或未来图像生成。
- 原 SDPA 输出不变，旁路计算 FP32 post-RoPE softmax(QK/sqrt(d))。6 层 0/4/9/14/19/24，全部 heads、10 去噪步、16 action queries 的平均。
- 每种方法首样本与无 observer 的动作结果逐元素一致，误差及严格权重加载审计见 inference_audit.json。

## 看图

- index.html 可离线浏览；figures 每任务有完整四帧 Q0/Q90/Q95 的 PNG 和 PDF。overview 是每任务固定 60% 帧，不按效果挑选。
- 四列依次为真实 RGB、ImageWAM、EffectWAM、差值。红色=EffectWAM 更多，蓝色=更少。不是“成功/错误”标签。
- attention 以全部 RGB token 质量归一化，标题额外显示 RGB 原始 attention 总质量。三个视角不分别归一化。
- 阈值由全部 24 输入×两模型的原生 patch 值统一计算，色标上限也全体共享；只改变透明度，不重新归一化。原数值完整保留。
- 仅在每个相机内插值，不跨拼图边界；原生 token 网格 18×16，不能视作像素级定位。
- 本轮不使用目标 mask，因此不提供“目标关注准确率”，不把注意力位置解释为因果或动作正确性；也不能推断 clean/random 闭环性能。

## 文件与复现

source_manifest.json 给出来源；attention_metrics.csv 是未阈值化的视角质量；每方法 *.npz 保留全部层/步/query 的 attention 和真实离线动作输出。

在项目根目录，使用已分配单卡、新输出目录：

```bash
PYTHONPATH=.:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 /data/user/mask3dimagewam/.target3d_venv/bin/python scripts/analysis/visualize_robotwin_action_attention_20260924.py all --output /path/to/new/output
```

支持 self-test / prepare / infer --arm imagewam / infer --arm effectwam / render。图来自真实离线前向；没有训练、模拟器回放、闭环 rollout、权重/主表覆盖或其他作业操作。
''')
    with zipfile.ZipFile(out/'robotwin_attention_gallery.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file() and path.suffix in ('.png','.pdf','.html','.md','.csv','.json','.yaml'):
                archive.write(path,path.relative_to(out))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['self-test','prepare','infer','render','all'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--arm',choices=ARMS)
    args=parser.parse_args()
    if args.stage=='self-test':
        self_test()
        x=np.zeros((18,16));x[:12]=1;x[12:,:8]=2;x[12:,8:]=3
        dense=upscale(x)
        for value,(x0,y0,x1,y1) in enumerate(RECTS,1):
            assert np.all(dense[y0:y1,x0:x1]==value)
        print('PASS three-camera mapping and no interpolation across seams')
    if args.stage in ('prepare','all'):
        prepare(args.output)
    if args.stage in ('infer','all'):
        if args.stage=='infer' and args.arm is None:
            parser.error('infer requires --arm')
        for arm in ARMS if args.stage=='all' else [args.arm]:
            infer(args.output,arm)
    if args.stage in ('render','all'):
        render(args.output)
