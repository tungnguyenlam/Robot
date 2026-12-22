import numpy as np

from robot.data.geometry import box_corners, estimate_up, project, scale_intrinsics, transform_points
from robot.data.schema import Annotations, Clip, SequenceMeta
from robot.data.transforms import CenterCrop, Compose, Resize


def test_transforms_keep_projection_consistent():
    """After resizing and cropping, projecting 3D joints with the new K must still land on the
    transformed 2D joints."""
    K = np.array([[1000, 0, 960], [0, 1000, 540], [0, 0, 1]], np.float32)
    meta = SequenceMeta("toy", "s", "v", 30, 10, 1920, 1080, 1, intrinsics=K.tolist())
    ann = Annotations.empty(np.arange(2), 30)
    j3d = np.random.default_rng(0).uniform([-0.2, -0.1, 0.4], [0.2, 0.1, 0.8], (2, 21, 3)).astype(np.float32)
    h = ann.hands["left"]
    h.joints_3d[:] = j3d
    h.joints_2d[:] = project(j3d, K)
    h.valid[:] = True
    clip = Clip(meta, np.zeros((2, 1080, 1920, 3), np.uint8), K, ann)
    clip = Compose([Resize(256), CenterCrop(256, 256)])(clip)
    assert clip.frames.shape == (2, 256, 256, 3)
    np.testing.assert_allclose(project(h.joints_3d, clip.K), clip.annotations.hands["left"].joints_2d, atol=0.05)


def test_transforms_without_frames_match_with_frames():
    """Resize + CenterCrop must transform 2D labels and K identically when frames/depth/seg are None."""
    K = np.array([[1000, 0, 960], [0, 1000, 540], [0, 0, 1]], np.float32)
    meta = SequenceMeta("toy", "s", "v", 30, 10, 1920, 1080, 1, intrinsics=K.tolist())

    def make_clip(with_frames: bool) -> Clip:
        ann = Annotations.empty(np.arange(2), 30)
        ann.hands["right"].bbox_2d[:] = [700, 300, 1100, 700]
        ann.gaze_2d = np.array([[960.0, 540.0], [1000.0, 600.0]], np.float32)
        frames = np.zeros((2, 1080, 1920, 3), np.uint8) if with_frames else None
        return Clip(meta, frames, K.copy(), ann)

    tf = Compose([Resize(256), CenterCrop(256, 256)])
    c_rgb = tf(make_clip(True))
    c_no = tf(make_clip(False))
    np.testing.assert_allclose(c_no.K, c_rgb.K, atol=1e-5)
    np.testing.assert_allclose(c_no.annotations.hands["right"].bbox_2d, c_rgb.annotations.hands["right"].bbox_2d, atol=1e-5)
    np.testing.assert_allclose(c_no.annotations.gaze_2d, c_rgb.annotations.gaze_2d, atol=1e-5)


def test_scale_intrinsics_pixel_centres():
    K = np.array([[100, 0, 49.5], [0, 100, 49.5], [0, 0, 1]], np.float32)  # centre of a 100 px image
    K2 = scale_intrinsics(K, 0.5, 0.5)
    assert np.isclose(K2[0, 2], 24.5)  # centre of a 50 px image


def test_box_corners_transform():
    c = box_corners(np.array([2, 4, 6]))
    assert c.shape == (8, 3) and np.allclose(c.max(0), [1, 2, 3])
    T = np.eye(4)
    T[:3, 3] = [0, 0, 5]
    assert np.allclose(transform_points(T, c).mean(0), [0, 0, 5])


def test_estimate_up_finds_the_table_and_not_the_wall():
    rng = np.random.default_rng(1)
    up = np.array([0.1, -0.7, -0.7]) / np.linalg.norm([0.1, -0.7, -0.7])
    a = np.cross(up, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    uv = lambda n: rng.uniform(-0.5, 0.5, (2, n, 1))  # noqa: E731
    u, v = uv(3000)
    table = u * a + v * b + [0, 0.2, 1.0]
    u, v = uv(6000)  # a larger wall standing on the table must lose
    wall = u * a + v * up + [0, 0.0, 1.5]
    pts = np.concatenate([table, wall]) + rng.normal(0, 0.002, (9000, 3))
    got, share = estimate_up(pts)
    assert np.degrees(np.arccos(min(1.0, float(got @ up)))) < 1.0
    assert 0.25 < share < 0.45
    assert estimate_up(np.zeros((5, 3))) == (None, 0.0)
