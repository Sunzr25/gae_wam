"""Diagnose tiny cap text failure on a selected real frame; never change production labels."""
import argparse
import json
from pathlib import Path
import sys

import av
import numpy as np
from PIL import Image, ImageDraw
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection-manifest', type=Path, required=True)
    p.add_argument('--sam3-repo', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.sam3_repo))
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    row=json.loads(args.selection_manifest.read_text().splitlines()[0]);root=Path(row['root'])
    info=json.loads((root/'meta/info.json').read_text())
    video=root/info['video_path'].format(episode_chunk=0,episode_index=row['episode_index'],video_key='images_dict.head.rgb')
    with av.open(str(video)) as c: original=next(c.decode(video=0)).to_image()
    model=build_sam3_image_model(checkpoint_path=str(args.checkpoint),load_from_HF=False)
    processor=Sam3Processor(model,confidence_threshold=.5)
    prompts=['pen caps','cap','small plastic caps','pink cap','orange cap','dark blue cap']


    crop=(420,220,820,550)
    canvas=Image.new('RGB',(640*2,210*(len(prompts)+1)),(20,20,20));draw=ImageDraw.Draw(canvas)
    results=[]
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        for ci,(name,image) in enumerate([('full',original),('manual_table_crop',original.crop(crop))]):
            state=processor.set_image(image)
            for pi,prompt in enumerate(prompts+['MANUAL pink cap box']):
                processor.reset_all_prompts(state)
                if prompt.startswith('MANUAL'):
                    x0,y0,x1,y1=525,365,559,405
                    if ci: x0-=crop[0];x1-=crop[0];y0-=crop[1];y1-=crop[1]
                    box=[(x0+x1)/2/image.width,(y0+y1)/2/image.height,(x1-x0)/image.width,(y1-y0)/image.height]
                    output=processor.add_geometric_prompt(box,True,state)
                else:
                    output=processor.set_text_prompt(prompt,state)
                masks=output['masks'].cpu().numpy();scores=output['scores'].float().cpu().numpy()
                union=np.any(masks[:,0],axis=0) if len(masks) else np.zeros((image.height,image.width),dtype=bool)
                rgb=np.array(image).copy();rgb[union]=(.4*rgb[union]+.6*np.array([0,235,255])).astype(np.uint8)
                cell=Image.fromarray(rgb);cell.thumbnail((640,180));canvas.paste(cell,(ci*640,pi*210+26))
                draw.text((ci*640+4,pi*210+5),f'{name}: {prompt} n={len(scores)}',fill='white')
                result={'view':name,'prompt':prompt,'count':len(scores),'scores':scores.tolist(),'boxes':output['boxes'].float().cpu().tolist()}
                results.append(result);print(json.dumps(result),flush=True)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'probe.json').write_text(json.dumps({'episode':row,'frame':0,'manual_diagnostic_crop':crop,'results':results},indent=2)+'\n')
    canvas.save(args.output_dir/'preview.jpg')


if __name__=='__main__':main()
