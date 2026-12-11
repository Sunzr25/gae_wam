"""Inspect raw SAM outputs and hot-start removals on one frozen failing window."""
import argparse
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from scripts.analysis.probe_astribot_mask_budget_v4 import decode_window
from scripts.mask.generate_astribot_sam3_masks import detect_tube_box_prompts
from scripts.mask.generate_libero_sam3_masks import build_predictor, parse_frame_instances


def main():
    import torch
    base=Path('/data/user/mask3dimagewam')
    report=base/'maskimagewam/artifacts/reports/astribot_mask_budget_v4_20260907'
    case=json.loads((report/'probe_cases.json').read_text())['cases'][2]
    predictor=build_predictor(SimpleNamespace(sam3_repo=base/'third_party/sam3',
        checkpoint=base/'checkpoints/sam3_modelscope/sam3.pt',sam_version='sam3',compile=False,use_fa3=False))
    results=[]
    with tempfile.TemporaryDirectory(prefix='astribot_tube_trace_') as temp:
        path=Path(temp);frames=decode_window(case['video'],case['start'],case['end'],path)
        boxes, _=detect_tube_box_prompts(path,[0],min_instances=1)
        assert 0 in boxes, 'Frozen trace requires an automatic seed box'
        for variant in ['legacy','no_hotstart_diagnostic']:
            old_delay=predictor.model.hotstart_delay
            if variant=='no_hotstart_diagnostic':predictor.model.hotstart_delay=0
            sid=predictor.handle_request({'type':'start_session','resource_path':str(path),'offload_video_to_cpu':True})['session_id']
            initial=predictor.handle_request({'type':'add_prompt','session_id':sid,'frame_index':0,
                'text':'all transparent test tubes with turquoise caps','bounding_boxes':[boxes[0]],
                'bounding_box_labels':[1],'output_prob_thresh':.5})
            initial_ids=list(parse_frame_instances(initial['outputs'],.5))
            trace=[];valid=0;removed_ever=set();suppressed_ever=set()
            started=time.monotonic()
            for response in predictor.handle_stream_request({'type':'propagate_in_video','session_id':sid,
                'propagation_direction':'forward','start_frame_index':0,'output_prob_thresh':.5}):
                output=response['outputs']; valid+=bool(parse_frame_instances(output,.5))
                state=predictor._all_inference_states[sid]['state']
                meta=state['tracker_metadata']['rank0_metadata']
                removed=set(map(int,meta.get('removed_obj_ids',[])));removed_ever|=removed
                suppressed=set(map(int,meta.get('suppressed_obj_ids',{}).get(response['frame_index'],[])));suppressed_ever|=suppressed
                if response['frame_index']<35 or response['frame_index']>=155:
                    trace.append({'frame':int(response['frame_index']),
                        'raw_ids':np.asarray(output.get('out_obj_ids',[])).tolist(),
                        'raw_probs':np.asarray(output.get('out_probs',[])).tolist(),
                        'raw_masks_nonzero':int(np.asarray(output.get('out_binary_masks',[])).sum()),
                        'removed_ids':sorted(removed),'suppressed_ids':sorted(suppressed)})
            row={'variant':variant,'initial_ids':initial_ids,'propagated_valid_frames':valid,
                'removed_ever':sorted(removed_ever),'suppressed_ever':sorted(suppressed_ever),
                'seconds':time.monotonic()-started,'trace':trace}
            results.append(row);print(json.dumps({k:v for k,v in row.items() if k!='trace'}),flush=True)
            predictor.handle_request({'type':'close_session','session_id':sid})
            predictor.model.hotstart_delay=old_delay
    (report/'propagation_trace.json').write_text(json.dumps({'case':case,'results':results,
        'no_hotstart_is_diagnostic_only':True},indent=2)+'\n')


if __name__=='__main__':main()
