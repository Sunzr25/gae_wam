import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gae_wam.datasets.lerobot.partial_mask_store import validate_partial_mask_store
from scripts.data.robotwin_full50_partial_teacher_20260908 import exclude_unaccepted, existing_replay
from scripts.analysis.audit_robotwin_partial_teacher_20260908 import effect_teacher


def store(root):
    root.mkdir()
    arrays = dict(masks=np.ones((40,3,4,1), np.uint8)*255, valid=np.ones((40,3), bool),
        confidence=np.ones((40,3), np.float16), processed=np.ones((2,3), bool), excluded=np.zeros((2,3), bool),
        selected_episode_indices=np.array([0,1], np.int64), selected_stored_starts=np.array([0,20], np.int64),
        episode_starts=np.array([0,20], np.int64), episode_ends=np.array([20,40], np.int64),
        source_frame_indices=np.arange(40,dtype=np.int64), episode_coverage=np.ones(2,bool))
    arrays['processed'][0,1] = False
    arrays['processed'][1] = False
    exclude_unaccepted(arrays, 0, 0, 20)
    exclude_unaccepted(arrays, 1, 20, 20)
    for key,value in arrays.items():
        np.save(root / (key+'.npy'), value)
    ledger = [dict(selected_row=int(r), camera_index=int(c), global_episode=int(r),
                   reason='rgb_alignment_gate_failed', evidence='toy_replay.json')
              for r,c in np.argwhere(arrays['excluded'])]
    (root / 'exclusion_ledger.json').write_text(json.dumps(ledger))
    manifest = dict(status='complete_with_exclusions', format='packed_frames_subset_v1',
        exclusion_policy='reject_camera_keep_training_window_v1', height=4, width=8, num_cameras=3,
        num_frames=40, num_stored_frames=40, observation_offsets=[0,16],
        files={**{key:key+'.npy' for key in arrays}, 'exclusion_ledger':'exclusion_ledger.json'})
    (root / 'manifest.json').write_text(json.dumps(manifest))
    return manifest, arrays


def test_rejections_keep_all_frames_and_preserve_accepted_cameras(tmp_path):
    mm,a = store(tmp_path / 'masks')
    report = validate_partial_mask_store(tmp_path / 'masks', mm, check_masks=True)
    assert report['accepted_episode_cameras'] == 2
    assert report['excluded_episode_cameras'] == 4
    assert report['training_episodes_retained'] == 2
    assert a['processed'].tolist() == [[True,False,True],[False,False,False]]
    assert (a['masks'][:20,[0,2]] == 255).all()
    assert len(a['masks']) == 40 and a['episode_coverage'].all()


@pytest.mark.parametrize('failure', ['pending','overlap','active_valid','active_confidence','active_mask','nan','ledger_missing','ledger_duplicate'])
def test_partial_store_rejects_false_completion(tmp_path, failure):
    root = tmp_path / 'masks'
    mm,a = store(root)
    if failure == 'pending': a['excluded'][1,0] = False
    if failure == 'overlap': a['excluded'][0,0] = True
    if failure == 'active_valid': a['valid'][20,0] = True
    if failure == 'active_confidence': a['confidence'][20,0] = 1
    if failure == 'active_mask': a['masks'][20,0] = 255
    if failure == 'nan': a['confidence'][0,0] = float('nan')
    for key,value in a.items(): np.save(root / (key+'.npy'), value)
    ledger = json.loads((root / 'exclusion_ledger.json').read_text())
    if failure == 'ledger_missing': ledger.pop()
    if failure == 'ledger_duplicate': ledger.append(ledger[0])
    (root / 'exclusion_ledger.json').write_text(json.dumps(ledger))
    with pytest.raises(ValueError): validate_partial_mask_store(root, mm, check_masks=True)


def test_actual_processor_loads_all_invalid_window_without_dropping_it(tmp_path):
    from gae_wam.datasets.lerobot.processors.imagewam_processor import ImageWAMProcessor
    root = tmp_path / 'masks'
    store(root)
    processor = object.__new__(ImageWAMProcessor)
    processor.mask_sidecar_dir = root
    processor.mask_required = True
    masks,valid,confidence = processor._load_packed_mask_sidecar(20, num_cameras=3, num_steps=2, height=4, width=8)
    assert masks.shape == (3,2,1,4,8)
    assert not masks.any() and not valid.any() and not confidence.any()
    assert processor._open_packed_mask_store()['episode_coverage'].all()
    _,valid,_ = processor._load_packed_mask_sidecar(0, num_cameras=3, num_steps=2, height=4, width=8)
    assert valid.tolist() == [[True,True],[False,False],[True,True]]


@pytest.mark.parametrize('remaining_views', [0,1,2])
def test_real_teacher_and_loss_keep_base_supervision_when_masks_invalid(remaining_views):
    from test_geometric_effect_imagewam_integration import _effect_only_imagewam, _effect_sample
    from gae_wam.models.backbones.imagewam import ImageWAM
    torch.manual_seed(42)
    model = _effect_only_imagewam()
    sample = _effect_sample()
    for key in ('target_masks','target_mask_valid','target_mask_confidence'):
        sample[key][:, remaining_views:] = 0
    video = torch.randn(2,6,4, requires_grad=True)
    action = torch.randn(2,4,3, requires_grad=True)
    loss,_ = model._geometric_effect_training_loss(pred_video=video, pred_action=action,
        noisy_latent=torch.randn_like(video), noisy_action=torch.randn_like(action),
        timestep_video=torch.full((2,),500.), timestep_action=torch.full((2,),500.),
        inputs=dict(ref_image_latents=torch.randn_like(video), action_is_pad=torch.zeros(2,4,dtype=torch.bool)), sample=sample)
    native_image = video.reshape(2,1,2,3,4)
    base_image = ImageWAM._compute_video_loss_per_sample(model,native_image,torch.zeros_like(native_image),None,False).mean()
    base_action = ImageWAM._compute_action_loss_per_sample(model,action,torch.zeros_like(action),None).mean()
    assert torch.isfinite(loss) and torch.isfinite(base_image+base_action+loss)
    if remaining_views == 0: assert loss.item() == 0
    else: assert loss.item() > 0
    (base_image+base_action+loss).backward()
    assert all(x.grad.flatten(1).abs().sum(1).gt(0).all() for x in (video,action))


def test_real_v1_3d_teacher_all_invalid_is_finite():
    from test_geometric_effect_alignment import _teacher_inputs
    inputs = _teacher_inputs(views=3)
    for side in ('current','endpoint'):
        inputs[side+'_masks'].zero_()
        inputs[side+'_mask_validity'].zero_()
        inputs[side+'_mask_confidence'].zero_()
    teacher,cfg = effect_teacher()
    output = teacher(**inputs)
    assert teacher.enable_3d and cfg['alignment']['agreement_weight'] == .5
    assert not output.validity.any() and not output.weights.any()
    assert torch.isfinite(output.values).all()


def test_reuse_requires_actual_receipt_and_does_not_pick_success(tmp_path):
    previous,legacy = tmp_path/'r5',tmp_path/'r3'
    (legacy/'tasks').mkdir(parents=True)
    (legacy/'tasks/29.json').write_text(json.dumps(dict(failed_stage='pilot_rgb_alignment')))
    directory = previous/'code/third_party/RoboTwin/data/place_empty_cup/demo_clean_target_mask'
    (directory/'data').mkdir(parents=True)
    (directory/'data/episode0.hdf5').write_bytes(b'existence alone is insufficient')
    assert existing_replay(previous,legacy,29,'place_empty_cup',0) is None
    (directory/'native_episode_status').mkdir()
    (directory/'native_episode_status/episode0.json').write_text(json.dumps(dict(status='FAIL')))
    assert existing_replay(previous,legacy,29,'place_empty_cup',0)[2] is False
    (legacy/'tasks/29.json').write_text(json.dumps(dict(failed_stage='full_rgb_alignment')))

    assert existing_replay(previous,legacy,29,'place_empty_cup',0)[2] is False
    assert existing_replay(previous,legacy,29,'place_empty_cup',1)[2] is True


def test_cpu_continuation_does_not_gate_remaining_episodes_on_failed_camera(tmp_path, monkeypatch):
    import h5py
    import io
    import sys
    import zipfile
    from PIL import Image
    import scripts.data.robotwin_full50_partial_teacher_20260908 as partial
    run,code,prep,previous,legacy = [tmp_path/name for name in ('run','code','prep','r5','r3')]
    (run/'logs').mkdir(parents=True)
    previous.mkdir(); (legacy/'tasks').mkdir(parents=True)
    original = prep/'robotwin_target_masks_geoeffect_full50_clean_v1'
    original.mkdir(parents=True)
    indices = np.array([t*550+i for t in range(50) for i in range(50)], np.int64)
    arrays = dict(masks=np.ones((2500,3,4,1),np.uint8)*255, valid=np.ones((2500,3),bool),
        confidence=np.ones((2500,3),np.float16), processed=np.ones((2500,3),bool),
        selected_episode_indices=indices, selected_stored_starts=np.arange(2500,dtype=np.int64),
        source_frame_indices=indices, episode_starts=np.arange(27500,dtype=np.int64),
        episode_ends=np.arange(27500,dtype=np.int64)+1)
    arrays['processed'][1450:1452] = False
    for key in ('masks','valid','confidence'): arrays[key][1450:1452] = 0
    for key,value in arrays.items(): np.save(original/(key+'.npy'),value)
    mm = dict(source=partial.SOURCE, target_policy=partial.TARGET, height=4,width=8,num_cameras=3,
        rgb_alignment=dict(required=True,sampled_frames_per_episode_camera=3,max_mae=2.0,min_psnr=35.0),
        files={key:key+'.npy' for key in arrays})
    (original/'manifest.json').write_text(json.dumps(mm))
    (previous/'summary.json').write_text(json.dumps(dict(status='FAIL',mask_root=str(original))))
    (legacy/'tasks/29.json').write_text(json.dumps(dict(failed_stage='pilot_rgb_alignment')))
    scenes = {f'episode_{i}': {'info':{}} for i in range(50)}
    directory = previous/'code/third_party/RoboTwin/data/place_empty_cup/demo_clean_target_mask'
    (directory/'native_episode_status').mkdir(parents=True)
    (directory/'data').mkdir()
    (directory/'scene_info.json').write_text(json.dumps(scenes))
    (directory/'native_episode_status/episode0.json').write_text(json.dumps(dict(status='PASS',check_success=True)))
    def episode_bytes(bad=False):
        stream = io.BytesIO()
        with h5py.File(stream,'w') as f:
            f.create_dataset('joint_action/vector',data=np.zeros((2,14)))
            for index,camera in enumerate(partial.RAW_CAMERA_NAMES):
                img = io.BytesIO()
                Image.fromarray(np.full((4,8,3),200 if bad and index == 2 else 20,np.uint8)).save(img,format='JPEG')
                f.create_dataset(f'observation/{camera}/rgb',data=np.array([img.getvalue()]*2))
                f.create_dataset(f'observation/{camera}/target_mask',data=np.ones((2,4,8),np.uint8))
        return stream.getvalue()
    (directory/'data/episode0.hdf5').write_bytes(episode_bytes(bad=True))
    archive_path = prep/'official_raw_clean/place_empty_cup/aloha-agilex_clean_50.zip'
    archive_path.parent.mkdir(parents=True)
    with zipfile.ZipFile(archive_path,'w') as z:
        z.writestr('aloha-agilex_clean_50/scene_info.json',json.dumps(scenes))
        for ep in range(50): z.writestr(f'aloha-agilex_clean_50/data/episode{ep}.hdf5',episode_bytes())
    calls = []
    def fake_run(command,**kwargs):
        calls.append(command)
        if command[1].endswith('collect_data.py'):
            requested = json.loads(Path(kwargs['env']['ROBOTWIN_REPLAY_EPISODES']).read_text())
            assert requested == [1]
            dest = code/'third_party/RoboTwin/data/place_empty_cup/demo_clean_target_mask'
            (dest/'native_episode_status').mkdir(parents=True); (dest/'data').mkdir()
            (dest/'scene_info.json').write_text(json.dumps(scenes))
            (dest/'native_episode_status/episode1.json').write_text(json.dumps(dict(status='PASS',check_success=True)))
            (dest/'data/episode1.hdf5').write_bytes(episode_bytes())
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(partial.subprocess,'run',fake_run)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0,1,2,3,4,5,6,7')
    monkeypatch.setattr(sys,'argv',['partial','--run',str(run),'--repo',str(code),'--prep',str(prep),
                                  '--previous-run',str(previous),'--legacy-run',str(legacy)])
    partial.main()
    output = prep/partial.STORE_NAME
    final = json.loads((output/'manifest.json').read_text())
    assert final['status'] == 'complete_with_exclusions'
    report = validate_partial_mask_store(output,final,check_masks=True)
    assert report['accepted_episode_cameras'] == 7499 and report['excluded_episode_cameras'] == 1
    ledger = json.loads((output/'exclusion_ledger.json').read_text())
    assert ledger[0]['source_episode'] == 0 and ledger[0]['camera_index'] == 2
    for key,value in arrays.items(): np.testing.assert_array_equal(np.load(original/(key+'.npy')),value)
    assert (output/'masks.npy').stat().st_ino != (original/'masks.npy').stat().st_ino
    assert len(calls) == 3
