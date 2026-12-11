"""Small CPU source-data review: 2 fixed train examples/object, head RGB only."""
import html
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw
from scripts.analysis.prepare_astribot_pnp_mix_20260922 import PACKET,PROMPTS,load,paths,write


def main():
    cv2.setNumThreads(1)
    output=PACKET/'visual_review'
    output.mkdir(exist_ok=False)
    rows=load(PACKET/'selection.json')['splits']['train']
    chosen=[r for p in PROMPTS for r in [x for x in rows if x['task']==p][:2]]
    manifest=[]
    pages=[]
    for start in range(0,len(chosen),2):
        canvas=Image.new('RGB',(1280,454),'#eeeeee');draw=ImageDraw.Draw(canvas)
        for ri,r in enumerate(chosen[start:start+2]):
            source=paths(r)['head']; cap=cv2.VideoCapture(str(source),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            draw.text((5,ri*227+4),f"{r['task']} | {Path(r['root']).name} / ep {r['episode_index']}",fill='black')
            indices=[0,r['frames']//3,2*r['frames']//3,r['frames']-1]
            try:
                for col,idx in enumerate(indices):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,bgr=cap.read()
                    if not ok:raise ValueError(f'Missing review frame: {source} / {idx}')
                    im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));im.thumbnail((320,180))
                    canvas.paste(im,(col*320,ri*227+26))
                    draw.text((col*320+4,ri*227+208),f'video frame {idx}; outcome unlabelled',fill='black')
            finally:cap.release()
            manifest.append(dict(task=r['task'],source=str(source),episode=r['episode_index'],frames=indices,
                                 success='unknown',page=f'page_{start//2+1:02d}.jpg'))
        name=f'page_{start//2+1:02d}.jpg';canvas.save(output/name,quality=92);pages.append(name)
    write(output/'manifest.json',manifest)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>PnP source spot review — not success certification</h1>'+''.join(f'<p><a href="{html.escape(n)}"><img width="1280" src="{html.escape(n)}"></a></p>' for n in pages))
    print(json.dumps(dict(episodes=len(chosen),pages=len(pages),output=str(output))))


if __name__=='__main__':main()
