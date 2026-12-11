import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.analysis.astribot_selfcalibration_20260907 import K, correction, inv_t, relative_f, sampson, residual, temporal_residual, summarize, triangulation_summary


def test_empty_episode_summary_is_explicit_not_nan():
    assert summarize(np.array([]))['n']==0
    assert summarize(np.array([]))['median'] is None


def test_rigid_transform_inverse():
    t=correction(np.array([.2,-.3,.4,.1,-.2,.3]))
    np.testing.assert_allclose(inv_t(t)@t,np.eye(4),atol=1e-12)
    np.testing.assert_allclose(inv_t(np.stack([t,t])),np.stack([inv_t(t),inv_t(t)]))


def test_sampson_exact_correspondences_and_swapped_views():
    h=np.eye(4);w=correction(np.array([.05,-.12,.03,.3,.1,.05]))
    points=np.array([[.1,.2,1.2,1.],[-.2,.1,1.5,1.]])
    p=(K[0]@inv_t(h)[:3]@points.T).T;p/=p[:,2:]
    q=(K[1]@inv_t(w)[:3]@points.T).T;q/=q[:,2:]
    f=relative_f(h,w)
    np.testing.assert_allclose(sampson(f,p,q),0.,atol=1e-10)
    np.testing.assert_allclose(sampson(f.T,q,p),sampson(f,p,q),atol=1e-12)
    assert np.mean(abs(sampson(f,p,q+np.array([0,4,0]))))>1.


def test_synthetic_multimotion_mount_recovery():
    rng=np.random.default_rng(17);poses=[];p=[];q=[];ids=[]
    truth=np.array([.02,-.035,.025,.008,-.009,.012,-.02,.015,.03,-.006,.011,.01])
    for i in range(16):
        h=correction(np.r_[rng.normal(0,.1,3),rng.normal(0,.1,3)])
        w=correction(np.r_[rng.normal(0,.2,3),[.3,0,0]+rng.normal(0,.1,3)])
        poses.append([h,np.eye(4),w])
        points=np.c_[rng.normal(0,.25,(20,2)),rng.uniform(1,2,20),np.ones(20)]
        a=(K[0]@inv_t(h@correction(truth[:6]))[:3]@points.T).T;a/=a[:,2:]
        b=(K[1]@inv_t(w@correction(truth[6:]))[:3]@points.T).T;b/=b[:,2:]
        p.extend(a);q.extend(b);ids.extend([i]*len(a))
    poses,p,q,ids=np.array(poses),np.array(p),np.array(q),np.array(ids)
    fitted=least_squares(lambda x:residual(x,poses,ids,p,q),np.zeros(12),max_nfev=100)
    np.testing.assert_allclose(fitted.x,truth,atol=2e-6)
    assert np.max(abs(fitted.fun))<1e-6


def test_temporal_static_scene_constraints():
    x=np.array([0.,0,0,0,0,0,.1,-.12,.03,.04,-.03,.02])
    c0=correction(np.array([.03,-.05,.1,.1,0,0]))
    c1=correction(np.array([.15,-.1,-.05,.3,.1,.03]))
    poses=np.array([[np.eye(4),np.eye(4),c0],[np.eye(4),np.eye(4),c1]])
    world=np.array([[.1,.2,1.2,1.],[-.2,.1,1.5,1.]])
    p=(K[1]@inv_t(c0@correction(x[6:]))[:3]@world.T).T;p/=p[:,2:]
    q=(K[1]@inv_t(c1@correction(x[6:]))[:3]@world.T).T;q/=q[:,2:]
    err=temporal_residual(x,poses,np.zeros(2,int),np.ones(2,int),p,q)
    np.testing.assert_allclose(err,0.,atol=1e-10)
    assert abs(temporal_residual(np.zeros(12),poses,np.zeros(2,int),np.ones(2,int),p,q)).mean()>.1


def test_wrong_baseline_sign_can_pass_epipolar_but_fail_positive_depth():
    head = np.eye(4); wrist = np.eye(4); wrist[0,3] = .3
    points = np.array([[.1,.2,1.2,1.],[-.2,.1,1.5,1.]])
    p = (K[0] @ inv_t(head)[:3] @ points.T).T; p /= p[:,2:]
    q = (K[1] @ inv_t(wrist)[:3] @ points.T).T; q /= q[:,2:]
    poses = np.array([[head, np.eye(4), wrist]])
    ids = np.zeros(2,int)
    assert triangulation_summary(np.zeros(12),poses,ids,p,q)['positive_depth_fraction'] == 1.
    poses[0,2,0,3] *= -1
    np.testing.assert_allclose(residual(np.zeros(12),poses,ids,p,q),0.,atol=1e-10)
    assert triangulation_summary(np.zeros(12),poses,ids,p,q)['positive_depth_fraction'] == 0.
