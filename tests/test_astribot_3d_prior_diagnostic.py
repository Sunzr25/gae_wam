import numpy as np

from scripts.analysis.diagnose_astribot_3d_prior import triangulate


def test_triangulation_and_independent_third_view_projection():
    k = np.asarray([[300.,0,160],[0,300,90],[0,0,1]])
    transforms = np.tile(np.eye(4),(3,1,1))
    transforms[1,0,3] = -.2
    transforms[2,1,3] = -.1
    projections = k @ transforms[:,:3]
    point = np.asarray([.08,.03,1.2,1.])
    image = projections @ point
    centers = image[:,:2]/image[:,2:]
    recovered = triangulate(projections,centers,[0,1])
    np.testing.assert_allclose(recovered,point,atol=1e-10)
    heldout = projections[2] @ recovered
    np.testing.assert_allclose(heldout[:2]/heldout[2],centers[2],atol=1e-10)


def test_parallel_rays_do_not_produce_finite_point():
    projections = np.tile(np.eye(4)[:3],(2,1,1))
    projections[1,0,3] = -.2
    assert triangulate(projections,np.zeros((2,2)),[0,1]) is None
