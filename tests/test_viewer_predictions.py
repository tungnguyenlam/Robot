"""Tests for the viewer's prediction-vs-GT overlay endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from robot.data.geometry import project
from robot.data.schema import Annotations, Clip, HandTrack, ObjectTrack, SequenceMeta
from robot.paths import runs_root
from robot.viewer import app as viewer_app


def _make_clip(
    dataset: str,
    sequence_id: str,
    frame_indices: list[int],
    *,
    with_object: bool = True,
) -> Clip:
    fi = np.asarray(frame_indices, dtype=np.int64)
    T = len(fi)
    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    meta = SequenceMeta(
        dataset=dataset,
        sequence_id=sequence_id,
        video_path="dummy.mp4",
        fps=30.0,
        num_frames=300,
        width=1280,
        height=720,
        duration_s=10.0,
        intrinsics=K.tolist(),
        has_hand_pose=True,
        has_object_pose=with_object,
    )
    ann = Annotations.empty(fi, fps=30.0)

    # Synthetic valid right hand in front of camera (z = 0.5m).
    rh = HandTrack.empty("right", T)
    rh.valid[:] = True
    for t in range(T):
        base = np.array([0.05 + 0.005 * t, 0.02, 0.5], dtype=np.float32)
        offsets = np.stack([
            np.linspace(0.0, 0.06, 21, dtype=np.float32),
            np.linspace(0.0, -0.04, 21, dtype=np.float32),
            np.zeros(21, dtype=np.float32),
        ], axis=-1)
        rh.joints_3d[t] = base + offsets
        rh.joints_2d[t] = project(rh.joints_3d[t], K)
    ann.hands["right"] = rh

    if with_object:
        obj = ObjectTrack.empty("obj0", "Mug", T)
        obj.valid[:] = True
        obj.dimensions[:] = np.array([0.08, 0.08, 0.10], dtype=np.float32)
        for t in range(T):
            T_co = np.eye(4, dtype=np.float32)
            T_co[:3, 3] = [0.0, 0.0, 0.6 + 0.01 * t]
            obj.T_cam_obj[t] = T_co
            obj.bbox_2d[t] = [580.0, 300.0, 700.0, 420.0]
        ann.objects.append(obj)

    return Clip(meta=meta, frames=None, K=K, annotations=ann)


@pytest.fixture
def synthetic_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(viewer_app, "RUNS_ROOT", tmp_path)

    # Run A: two windows for hoi4d/seq_a + metrics.json
    run_a = tmp_path / "20261201-100000-mock-run-a"
    _make_clip("hoi4d", "seq_a", [0, 1, 2, 3], with_object=True).save(
        run_a / "predictions" / "hoi4d" / "seq_a" / "0000000"
    )
    _make_clip("hoi4d", "seq_a", [10, 11], with_object=True).save(
        run_a / "predictions" / "hoi4d" / "seq_a" / "0000010"
    )
    (run_a / "metrics.json").write_text(json.dumps({
        "extractor": "mock_ext",
        "split": "hoi4d_smoke",
        "overall": {
            "count": 1,
            "num_clips": 1,
            "mpjpe_m": 0.032,
            "pa_mpjpe_m": 0.012,
            "rte_m": 0.018,
            "penetration_depth_m": 0.001,
            "contact_f1": 0.85,
            "acc_err_mps2": 2.1,
        },
        "per_clip": [
            {
                "dataset": "hoi4d",
                "sequence_id": "seq_a",
                "num_frames": 6,
                "metrics": {
                    "mpjpe_m": 0.031,
                    "pa_mpjpe_m": 0.011,
                    "rte_m": 0.017,
                    "penetration_depth_m": 0.0008,
                    "contact_f1": 0.88,
                    "acc_err_mps2": 1.9,
                },
            }
        ],
    }))

    # Run B: different dataset, no metrics.json
    run_b = tmp_path / "20261202-120000-mock-run-b"
    _make_clip("epic_kitchens", "seq_b", [5, 6, 7], with_object=False).save(
        run_b / "predictions" / "epic_kitchens" / "seq_b" / "0000005"
    )

    # Run C: no predictions directory at all (should be skipped by /api/runs)
    (tmp_path / "20261203-130000-no-preds").mkdir()

    return tmp_path


@pytest.fixture
def client() -> TestClient:
    return TestClient(viewer_app.create_app())


def test_runs_discovery_and_filtering(synthetic_runs: Path, client: TestClient) -> None:
    r = client.get("/api/runs")
    assert r.status_code == 200
    runs = r.json()
    assert [x["run_id"] for x in runs] == ["20261202-120000-mock-run-b", "20261201-100000-mock-run-a"]

    run_a = runs[1]
    assert run_a["extractor"] == "mock_ext"
    assert run_a["split"] == "hoi4d_smoke"
    assert run_a["overall"]["mpjpe_m"] == pytest.approx(0.032, abs=1e-3)
    assert run_a["sequences"] == [{"dataset": "hoi4d", "sequence_id": "seq_a"}]

    run_b = runs[0]
    assert run_b["extractor"] is None
    assert run_b["overall"] is None

    # Filter by dataset + sequence_id
    r_filt = client.get("/api/runs", params={"dataset": "hoi4d", "sequence_id": "seq_a"})
    assert r_filt.status_code == 200
    filt = r_filt.json()
    assert len(filt) == 1
    assert filt[0]["run_id"] == "20261201-100000-mock-run-a"
    assert filt[0]["sequence_metrics"]["mpjpe_m"] == pytest.approx(0.031, abs=1e-3)
    assert filt[0]["sequence_metrics"]["contact_f1"] == pytest.approx(0.88, abs=1e-3)

    # Filter with no match
    r_none = client.get("/api/runs", params={"dataset": "hoi4d", "sequence_id": "nonexistent"})
    assert r_none.status_code == 200
    assert r_none.json() == []


def test_prediction_multi_window_and_projection(synthetic_runs: Path, client: TestClient) -> None:
    r = client.get("/api/prediction/20261201-100000-mock-run-a/hoi4d/seq_a")
    assert r.status_code == 200
    data = r.json()

    assert data["run_id"] == "20261201-100000-mock-run-a"
    assert data["extractor"] == "mock_ext"
    assert data["frame_indices"] == [0, 1, 2, 3, 10, 11]
    assert data["windows"] == [[0, 3], [10, 11]]

    # Hand projection: frame 0 wrist is [0.05, 0.02, 0.5] -> u = 1000*0.05/0.5 + 640 = 740, v = 1000*0.02/0.5 + 360 = 400
    assert "right" in data["hands"]
    assert "left" not in data["hands"]
    rh = data["hands"]["right"]
    assert len(rh["valid"]) == 6 and all(rh["valid"])
    assert rh["joints_2d"][0][0] == pytest.approx([740.0, 400.0], abs=0.5)

    # Object 3D box projection
    assert len(data["objects"]) == 1
    obj = data["objects"][0]
    assert obj["label"] == "Mug"
    assert len(obj["corners_2d"]) == 6
    assert len(obj["corners_2d"][0]) == 8
    assert all(pt[0] is not None and pt[1] is not None for pt in obj["corners_2d"][0])

    # Sequence metrics from metrics.json
    assert data["sequence_metrics"]["pa_mpjpe_m"] == pytest.approx(0.011, abs=1e-3)
    assert len(data["per_frame"]["mpjpe_mm"]) == 6


def test_prediction_path_traversal_and_404(synthetic_runs: Path, client: TestClient) -> None:
    # Handler-level traversal validation rejects '..' and backslashes with 400.
    for bad_url in (
        "/api/prediction/%2e%2e/hoi4d/seq_a",
        "/api/prediction/..%5cetc/hoi4d/seq_a",
        "/api/prediction/20261201-100000-mock-run-a/%2e%2e/seq_a",
        "/api/prediction/20261201-100000-mock-run-a/hoi4d/%2e%2e",
    ):
        resp = client.get(bad_url)
        assert resp.status_code == 400, (bad_url, resp.status_code)

    # Slash-encoded traversal is blocked by router (404) or handler (400) — never 200.
    for bad_url in (
        "/api/prediction/..%2Fetc/hoi4d/seq_a",
        "/api/prediction/../foo/bar",
    ):
        resp = client.get(bad_url)
        assert resp.status_code in (400, 404), (bad_url, resp.status_code)

    # Direct helper check for '../' run_id.
    with pytest.raises(viewer_app.HTTPException) as exc:
        viewer_app._safe_run_dir("../etc")
    assert exc.value.status_code == 400

    # Missing run / missing predictions dir / missing sequence -> clean 404.
    assert client.get("/api/prediction/missing-run/hoi4d/seq_a").status_code == 404
    assert client.get("/api/prediction/20261203-130000-no-preds/hoi4d/seq_a").status_code == 404
    assert client.get("/api/prediction/20261201-100000-mock-run-a/hoi4d/missing_seq").status_code == 404


def test_real_smoke_run_prediction_vs_gt(client: TestClient) -> None:
    run_id = "20261206-164536-stablehand-hoi4d-smoke-oracle"
    sid = "ZY20210800002-H2-C2-N39-S30-s05-T3"
    run_dir = runs_root() / run_id
    if not (run_dir / "predictions" / "hoi4d" / sid).is_dir():
        pytest.skip(f"real cached smoke run not present at {run_dir}")

    r_runs = client.get("/api/runs", params={"dataset": "hoi4d", "sequence_id": sid})
    assert r_runs.status_code == 200
    matches = [x for x in r_runs.json() if x["run_id"] == run_id]
    assert len(matches) == 1
    assert matches[0]["extractor"] == "stablehand"

    r_pred = client.get(f"/api/prediction/{run_id}/hoi4d/{sid}")
    assert r_pred.status_code == 200
    data = r_pred.json()
    assert len(data["frame_indices"]) == 64
    assert data["frame_indices"][0] == 0 and data["frame_indices"][-1] == 63
    assert "right" in data["hands"]
    assert data["hands"]["right"]["has_mano"] is True

    # Projected 2D joints should be finite on valid frames
    valid_pts = [
        pt for v, j2d in zip(data["hands"]["right"]["valid"], data["hands"]["right"]["joints_2d"])
        if v for pt in j2d
    ]
    assert valid_pts and all(pt[0] is not None and pt[1] is not None for pt in valid_pts)

    # Per-frame MPJPE & RTE against real HOI4D GT should be populated and reasonable
    mpjpes = [v for v in data["per_frame"]["mpjpe_mm"] if v is not None]
    rtes = [v for v in data["per_frame"]["rte_mm"] if v is not None]
    assert len(mpjpes) > 0 and len(rtes) > 0
    assert all(0.0 <= v < 500.0 for v in mpjpes)
    assert data["sequence_metrics"]["mpjpe_m"] is not None
