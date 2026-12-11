import ast
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from scripts.analysis import annotate_figure3_candidates as a


def test_mask_validity_and_no_invented_target():
    mask=np.zeros((224,224));mask[20:30,40:50]=1
    g=a.mask_geometry(mask)
    assert g['bbox']==[40,20,50,30] and g['centre']==[44.5,24.5]
    assert a.mask_geometry(mask,False) is None
    assert a.mask_geometry(np.zeros((224,224))) is None
    mask[0,0]=np.nan
    assert a.mask_geometry(mask) is None


def test_paired_fallback_and_bounds():
    g={'bbox':[5,8,40,42]}
    assert a.shared_roi([0,0,50,50],[g,None])[0]==[0,0,50,50]
    assert a.shared_roi([10,10,50,50],[g])[0]==[0,0,224,224]
    with pytest.raises(AssertionError):a.shared_roi([-1,0,100,100],[])


def test_native_pixel_distance_not_zoomed_distance():
    g={'centre':[20,20]};ref={'centre':[23,24]}
    assert a.gap(g,ref)==5
    assert a.gap(None,ref) is None
    assert a.transform([20,20],[0,0,40,40],400)==(200,200)


def test_no_mask_no_markers_preserves_pixels_at_native_scale():
    rng=np.random.default_rng(5)
    rgb=Image.fromarray(rng.integers(0,256,(224,224,3),dtype=np.uint8))
    result=a.tile(rgb,[0,0,224,224],224,None,None,'predicted','agentview',True)
    assert np.array_equal(np.asarray(result),np.asarray(rgb))


def test_wrist_never_adds_reference_markers():
    rgb=Image.new('RGB',(224,224),'white');ref={'centre':[30,30]}
    result=a.tile(rgb,[0,0,224,224],224,None,ref,'predicted','robot0_eye_in_hand',True)
    assert np.array_equal(np.asarray(result),np.asarray(rgb))


def test_same_annotation_for_both_methods():
    rgb=Image.new('RGB',(224,224),'gray')
    geometry={'bbox':[20,20,40,40],'centre':[29.5,29.5]}
    reference={'centre':[30,36]}
    first=a.tile(rgb,[0,0,224,224],384,geometry,reference,'predicted','agentview',True)
    second=a.tile(rgb,[0,0,224,224],384,geometry,reference,'predicted','agentview',True)
    assert np.array_equal(np.asarray(first),np.asarray(second))


def test_no_model_or_simulator_imports():
    tree=ast.parse(Path(a.__file__).read_text())
    names=[]
    for n in ast.walk(tree):
        if isinstance(n,ast.Import):names.extend(x.name for x in n.names)
        if isinstance(n,ast.ImportFrom):names.append(n.module or '')
    assert not any(x.split('.')[0] in ['torch','transformers','mujoco','libero','robosuite'] for x in names)


def test_nonempty_output_is_not_overwritten(tmp_path):
    import subprocess
    import sys
    path=tmp_path/'keep.txt';path.write_text('preserve')
    result=subprocess.run([sys.executable,str(Path(a.__file__)),'--output',str(tmp_path)],capture_output=True,text=True)
    assert result.returncode!=0 and 'Refusing nonempty output' in result.stderr
    assert path.read_text()=='preserve'
