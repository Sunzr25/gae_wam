"""Bounded, paired real-window SAM diagnostic; no production masks or training."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw

from scripts.mask.astribot_reuse_session import WindowSessionReuse
from scripts.mask.generate_astribot_sam3_masks import detect_tube_box_prompts, prompt_specs
from scripts.mask.generate_libero_sam3_masks import annotate_video, build_predictor


class VisualBoxPrompt:
    """Diagnostic only: use SAM's explicit visual-only API when a box exists."""
    def __init__(self, predictor):
        self.predictor = predictor

    def handle_request(self, request):
        if request['type'] == 'add_prompt' and request.get('bounding_boxes'):
            request = {**request, 'text': 'visual'}
        return self.predictor.handle_request(request)

    def handle_stream_request(self, request):
        yield from self.predictor.handle_stream_request(request)


def decode_window(video, start, end, output):
    import av
    frames = []
    with av.open(str(video)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i >= end:
                break
            if i >= start:
                rgb = frame.to_ndarray(format='rgb24')
                Image.fromarray(rgb).save(output / f'{i-start:06d}.jpg', quality=95)
                frames.append(rgb)
    if len(frames) != end-start:
        raise ValueError('Incomplete source window')
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--case-index', type=int, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--sam3-repo', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    args = p.parse_args()
    import torch
    case = json.loads(args.cases.read_text())['cases'][args.case_index]
    out = args.output_dir / f'case-{args.case_index:02d}'
    out.mkdir(parents=True, exist_ok=False)
    config = argparse.Namespace(sam3_repo=args.sam3_repo, checkpoint=args.checkpoint,
        sam_version='sam3', compile=False, use_fa3=False, height=288, width=512,
        video_input_mode='direct', confidence_threshold=.5, min_area_ratio=.00003,
        max_area_ratio=.6)
    predictor = build_predictor(config)
    results = []
    masks_by_variant = {}
    valid_by_variant = {}
    conf_by_variant = {}
    with tempfile.TemporaryDirectory(prefix='astribot_budget_probe_') as temp:
        frame_dir = Path(temp)
        frames = decode_window(case['video'], case['start'], case['end'], frame_dir)
        n = len(frames)
        seeds = sorted({round(x*(n-1)) for x in (0., .2, .4, .6, .8)})
        boxes, box_audit = detect_tube_box_prompts(frame_dir, seeds,
            min_instances=3 if case['camera']=='head' else 1)
        prompts = prompt_specs(profile='test_tubes', task=case['task'],
            camera_name=case['camera'], use_box_prior=True)
        for variant in ('legacy', 'reuse', 'visual_box', 'no_hotstart_diagnostic'):
            torch.manual_seed(20260907)
            torch.cuda.manual_seed_all(20260907)
            reuse = WindowSessionReuse(predictor)
            wrapped = predictor if variant=='legacy' else reuse
            if variant == 'visual_box':
                wrapped = VisualBoxPrompt(reuse)
            variant_prompts = prompts
            old_delay = predictor.model.hotstart_delay
            if variant == 'no_hotstart_diagnostic':

                predictor.model.hotstart_delay = 0
                variant_prompts = [replace(s, candidates=(replace(s.candidates[0], seed_fractions=(0.,)),)) for s in prompts]
            torch.cuda.synchronize()
            started = time.monotonic()
            try:
                masks, valid, confidence, stats = annotate_video(wrapped, frame_dir,
                    variant_prompts, n, config, bounding_boxes_by_frame=boxes)
                state = None if reuse.session_id is None else predictor._all_inference_states[reuse.session_id]['state']
                rankmeta = {} if state is None else state['tracker_metadata'].get('rank0_metadata', {})
                removed = sorted(map(int, rankmeta.get('removed_obj_ids', [])))
                torch.cuda.synchronize()
                elapsed = time.monotonic()-started
            finally:
                reuse.close()
                predictor.model.hotstart_delay = old_delay
            masks_by_variant[variant] = masks
            valid_by_variant[variant] = valid
            conf_by_variant[variant] = confidence
            attempts = [a for s in stats for c in s['candidates'] for a in c['seed_attempts']]
            row = {'variant': variant, 'seconds': elapsed, 'valid_fraction': float(valid.mean()),
                'attempts': len(attempts), 'physical_sessions':len(attempts) if variant=='legacy' else reuse.starts,
                'reset_calls':reuse.resets, 'removed_ids_final_attempt':removed,
                'no_propagated_detection_attempts': sum(a['forward_detected_frame_count']+a['backward_detected_frame_count']==0 for a in attempts),
                'stats': stats}
            results.append(row)
            np.savez_compressed(out/f'{variant}.npz', masks=masks, valid=valid, confidence=confidence)
            print(json.dumps({'case':args.case_index, **{k:v for k,v in row.items() if k!='stats'}}), flush=True)
        equivalence = {'mask_equal': bool(np.array_equal(masks_by_variant['legacy'], masks_by_variant['reuse'])),
            'valid_equal':bool(np.array_equal(valid_by_variant['legacy'], valid_by_variant['reuse'])),
            'confidence_max_abs_error':float(np.abs(conf_by_variant['legacy']-conf_by_variant['reuse']).max())}
        canvas = Image.new('RGB', (320*5, 210*len(results)), (25,25,25))
        draw = ImageDraw.Draw(canvas)
        for row, result in enumerate(results):
            variant=result['variant']
            for col, index in enumerate(np.linspace(0,n-1,5).astype(int)):
                im=Image.fromarray(frames[index]).resize((320,180))
                mask=np.array(Image.fromarray(masks_by_variant[variant][index]).resize((320,180),Image.Resampling.NEAREST))
                rgb=np.array(im);rgb[mask]=(.45*rgb[mask]+.55*np.array([0,240,170])).astype(np.uint8)
                canvas.paste(Image.fromarray(rgb),(320*col,210*row+30))
                draw.text((320*col+4,210*row+5),f'{variant} f={case["start"]+index} v={int(valid_by_variant[variant][index])}',fill='white')
        canvas.save(out/'comparison.jpg')
    report={'case':case, 'box_audit':box_audit, 'results':results, 'reuse_equivalence':equivalence,
        'scope':'purposive diagnostic windows, not independent accuracy evaluation; no production writes'}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'case':args.case_index,'reuse_equivalence':equivalence}),flush=True)


if __name__ == '__main__':
    main()
