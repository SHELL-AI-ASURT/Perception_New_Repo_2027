import numpy as np

from sensor_fusion.fusion_node import (R_BODY_TO_OPTICAL, match_objects_to_boxes,
                                       parse_objects, project_points,
                                       quat_to_rot, transform_points)

W, H = 2560, 720
FX = W / 2 / np.tan(1.91986 / 2)
K = np.array([[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]])


def to_uv(xyz):
    pc = transform_points(xyz, np.eye(3), np.zeros(3)) @ R_BODY_TO_OPTICAL.T
    return project_points(pc, K)


def test_parse():
    ids, xyz, r = parse_objects([0, 1, 2, 3, 0.5, 1, 4, 5, 6, 0.2])
    assert list(ids) == [0, 1]
    assert np.allclose(xyz[1], [4, 5, 6])


def test_behind_camera_not_matched():
    uv, d = to_uv(np.array([[-5.0, 0.0, 0.0]]))
    assert match_objects_to_boxes(uv, d, np.array([[W / 2, H / 2, W, H]]), W, H) == {}


def test_point_in_box_matches():
    uv, d = to_uv(np.array([[8.0, 0.0, 0.0]]))
    box = np.array([[uv[0, 0], uv[0, 1], 40, 60]])
    assert match_objects_to_boxes(uv, d, box, W, H) == {0: 0}


def test_near_object_wins_occlusion():
    uv = np.array([[100.0, 100.0], [112.0, 100.0]])
    d = np.array([40.0, 5.0])
    assert match_objects_to_boxes(uv, d, np.array([[100, 100, 60, 60]]), W, H) == {1: 0}


def test_quat_identity():
    assert np.allclose(quat_to_rot(0, 0, 0, 1), np.eye(3))
