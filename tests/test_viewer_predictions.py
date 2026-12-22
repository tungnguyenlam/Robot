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
    # The pose itself is sent for the 3D view, finer than the 3 decimals used elsewhere.
    T = np.array(obj["T_cam_obj"][0])
    assert T.shape == (3, 4) and np.allclose(T[:, :3] @ T[:, :3].T, np.eye(3), atol=1e-4)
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
    sid = "ZY20210800002-H2-C2-N39-S30-s05-T3"
    r_runs = client.get("/api/runs", params={"dataset": "hoi4d", "sequence_id": sid})
    assert r_runs.status_code == 200
    candidates = [x for x in r_runs.json() if x.get("extractor") in ("stablehand", "wilor_stablehand", "wilor")]
    if not candidates:
        pytest.skip(f"no real cached run for {sid} under {runs_root()}")
    chosen = candidates[0]
    run_id = chosen["run_id"]

    r_pred = client.get(f"/api/prediction/{run_id}/hoi4d/{sid}")
    assert r_pred.status_code == 200
    data = r_pred.json()
    assert len(data["frame_indices"]) >= 1
    assert "right" in data["hands"]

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

    # Handmesh endpoint must send Cache-Control: no-cache when MANO is available
    if data["hands"]["right"]["has_mano"]:
        hm = client.get(f"/api/prediction/{run_id}/hoi4d/{sid}/handmesh", params={"start": 0, "end": 16})
        assert hm.status_code == 200
        assert hm.headers.get("cache-control") == "no-cache"
        T_hm = len([f for f in data["frame_indices"] if 0 <= f < 16])
        assert len(hm.content) == 2 * T_hm * 778 * 3 * 2


def test_viewer_config_reload_and_infer_removed(synthetic_runs: Path, client: TestClient) -> None:
    # Old in-server GPU inference endpoints must be gone.
    assert client.post("/api/infer", json={"dataset": "hoi4d", "sequence_id": "x"}).status_code == 404
    assert client.get("/api/infer").status_code == 404

    cfg = client.get("/api/viewer/config")
    assert cfg.status_code == 200
    body = cfg.json()
    assert "wilor_stablehand" in body["extractors"]
    assert "wilor" in body["extractors"]
    assert {body["default_extractor"], *body["dataset_default_extractor"].values()} <= set(body["extractors"])
    assert body["default_chunk_size"] == 128
    assert Path(body["repo_root"]).is_dir()

    # Initially 2 valid runs discovered.
    assert len(client.get("/api/runs").json()) == 2

    # Atomic temp dir (.0000000.tmp-xxx) must be ignored.
    partial_run = synthetic_runs / "20261222-230000-infer-wilor-hoi4d-seq-c"
    _make_clip("hoi4d", "seq_c", [0, 1], with_object=False).save(
        partial_run / "predictions" / "hoi4d" / "seq_c" / ".0000000.tmp-abc123"
    )
    rel_ignored = client.post("/api/reload").json()
    assert rel_ignored["runs_count"] == 2
    assert rel_ignored["new_runs_count"] == 0

    # Once renamed into place, POST /api/reload discovers it immediately.
    (partial_run / "predictions" / "hoi4d" / "seq_c" / ".0000000.tmp-abc123").rename(
        partial_run / "predictions" / "hoi4d" / "seq_c" / "0000000"
    )
    (partial_run / "metrics.json").write_text(json.dumps({
        "extractor": "wilor",
        "split": "cli (0..1/300, cam=identity)",
        "status": "running",
        "updated_at": "2026-12-22T16:00:00Z",
        "overall": {"num_clips": 1, "num_windows_total": 2, "frames_done": 2, "frames_total": 4},
        "per_clip": [],
    }))
    rel = client.post("/api/reload").json()
    assert rel["runs_count"] == 3
    assert rel["new_runs_count"] == 1
    assert rel["new_run_ids"] == ["20261222-230000-infer-wilor-hoi4d-seq-c"]

    p1 = client.get("/api/prediction/20261222-230000-infer-wilor-hoi4d-seq-c/hoi4d/seq_c").json()
    assert p1["frame_indices"] == [0, 1]
    assert p1["status"] == "running"

    # Adding a second window and calling POST /api/reload must clear caches and expand frame_indices.
    _make_clip("hoi4d", "seq_c", [2, 3], with_object=False).save(
        partial_run / "predictions" / "hoi4d" / "seq_c" / "0000002"
    )
    (partial_run / "metrics.json").write_text(json.dumps({
        "extractor": "wilor",
        "split": "cli (0..3/300, cam=identity)",
        "status": "done",
        "overall": {"num_clips": 2, "num_windows_total": 2, "frames_done": 4, "frames_total": 4},
        "per_clip": [],
    }))
    client.post("/api/reload")
    p2 = client.get("/api/prediction/20261222-230000-infer-wilor-hoi4d-seq-c/hoi4d/seq_c").json()
    assert p2["frame_indices"] == [0, 1, 2, 3]
    assert p2["status"] == "done"


def test_prediction_summary_chunking_and_edge_runs(synthetic_runs: Path, client: TestClient) -> None:
    # Summary-only returns frame index & metadata without heavy pose arrays.
    s = client.get("/api/prediction/20261201-100000-mock-run-a/hoi4d/seq_a", params={"summary_only": True}).json()
    assert s["truncated"] is True
    assert s["frame_indices"] == [0, 1, 2, 3, 10, 11]
    assert s["hands"] == {}
    assert s["has_hands"] == ["right"]
    assert s["has_objects"] is True

    # Chunk slice returns only requested frame range.
    ch = client.get("/api/prediction/20261201-100000-mock-run-a/hoi4d/seq_a", params={"start": 10, "end": 12}).json()
    assert ch["frame_indices"] == [10, 11]
    assert len(ch["hands"]["right"]["valid"]) == 2

    # Handmesh 404 when prediction has no MANO params.
    hm_404 = client.get("/api/prediction/20261201-100000-mock-run-a/hoi4d/seq_a/handmesh")
    assert hm_404.status_code == 404

    # Corrupt metrics.json & overlapping windows must not crash /api/runs or /api/prediction.
    bad_run = synthetic_runs / "20261222-235900-bad-metrics"
    _make_clip("hoi4d", "seq_ov", [0, 1, 2], with_object=False).save(bad_run / "predictions" / "hoi4d" / "seq_ov" / "0000000")
    _make_clip("hoi4d", "seq_ov", [2, 3], with_object=False).save(bad_run / "predictions" / "hoi4d" / "seq_ov" / "0000002")
    (bad_run / "metrics.json").write_text("{not valid json")
    client.post("/api/reload")
    r_bad = client.get("/api/runs", params={"dataset": "hoi4d", "sequence_id": "seq_ov"}).json()
    assert len(r_bad) == 1 and r_bad[0]["extractor"] is None
    p_ov = client.get("/api/prediction/20261222-235900-bad-metrics/hoi4d/seq_ov").json()
    assert p_ov["frame_indices"] == [0, 1, 2, 3]


def test_viewer_unknown_dataset_and_range_validation(client: TestClient, tmp_path: Path) -> None:
    assert client.get("/api/sequences", params={"dataset": "does_not_exist"}).status_code == 404
    assert client.get("/api/sequence/does_not_exist/foo").status_code == 404

    dummy = tmp_path / "sample.mp4"
    dummy.write_bytes(b"0123456789")
    assert viewer_app._range_response(dummy, "bytes=abc-def").status_code == 416
    assert viewer_app._range_response(dummy, "bytes=20-30").status_code == 416
    assert viewer_app._range_response(dummy, "bytes=-").status_code == 416

    head = viewer_app._range_response(dummy, "bytes=0-3", head_only=True)
    assert head.status_code == 206
    assert head.headers["Content-Range"] == "bytes 0-3/10"
    assert head.headers["Content-Length"] == "4"

    # Full GET via TestClient-style reading on suffix & open-ended ranges
    from starlette.applications import Starlette
    from starlette.routing import Route

    mini = TestClient(Starlette(routes=[
        Route("/v", lambda req: viewer_app._range_response(dummy, req.headers.get("range"))),
    ]))
    assert mini.get("/v").content == b"0123456789"
    assert mini.get("/v", headers={"Range": "bytes=-4"}).content == b"6789"
    assert mini.get("/v", headers={"Range": "bytes=5-"}).content == b"56789"


def test_plan_windows_and_end_to_end_infer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import av
    from robot.extractors import infer as infer_mod

    s, e, ws = infer_mod.plan_windows(1000, start=100, max_frames=300, stride=2, chunk_size=64)
    assert (s, e) == (100, 400)
    assert sum(len(w) for w in ws) == 150
    assert [len(w) for w in ws] == [64, 64, 22]
    assert ws[0][0] == 100 and ws[0][1] == 102 and ws[-1][-1] == 398

    s2, e2, ws2 = infer_mod.plan_windows(300, start=0, max_frames=None, stride=1, chunk_size=0)
    assert (s2, e2) == (0, 300)
    assert len(ws2) == 1 and len(ws2[0]) == 300

    for bad in (
        dict(total_frames=0),
        dict(total_frames=100, stride=0),
        dict(total_frames=100, max_frames=0),
        dict(total_frames=100, chunk_size=-1),
        dict(total_frames=100, start=100),
        dict(total_frames=100, start=-1),
    ):
        with pytest.raises(ValueError):
            infer_mod.plan_windows(**bad)

    # Tiny synthetic mp4 for real end-to-end run_sequence_inference check.
    mp4 = tmp_path / "tiny.mp4"
    with av.open(str(mp4), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(6):
            arr = np.full((48, 64, 3), i * 30, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)

    meta = SequenceMeta(
        dataset="hoi4d",
        sequence_id="tiny_seq",
        video_path=str(mp4),
        fps=30.0,
        num_frames=6,
        width=64,
        height=48,
        duration_s=0.2,
    )

    class _FakeIndex:
        def __contains__(self, k: str) -> bool:
            return k == "tiny_seq"

        def __getitem__(self, k: str) -> SequenceMeta:
            return meta

    class _FakeAdapter:
        def video_path(self, _m: SequenceMeta) -> Path:
            return mp4

        def load_annotations(self, _m: SequenceMeta, fi: np.ndarray) -> Annotations:
            return Annotations.empty(np.asarray(fi, dtype=np.int64), fps=30.0)

    class _FakeExtractor:
        def extract(self, clip: Clip) -> Annotations:
            fi = clip.annotations.frame_indices
            ann = Annotations.empty(fi, fps=30.0)
            rh = HandTrack.empty("right", len(fi))
            rh.valid[:] = True
            rh.joints_3d[:] = np.array([0.0, 0.0, 0.5], dtype=np.float32)
            ann.hands["right"] = rh
            return ann

    class _BoomExtractor:
        def extract(self, _clip: Clip) -> Annotations:
            raise RuntimeError("boom on GPU")

    monkeypatch.setattr(infer_mod.SequenceIndex, "load", classmethod(lambda cls, _ds: _FakeIndex()))
    monkeypatch.setattr(infer_mod, "get_adapter", lambda _ds: _FakeAdapter())

    run_ok = tmp_path / "run_ok"
    infer_mod.run_sequence_inference(
        dataset="hoi4d",
        sequence_id="tiny_seq",
        extractor="wilor",
        chunk_size=4,
        run_dir=run_ok,
        extractor_instance=_FakeExtractor(),
    )
    seq_out = run_ok / "predictions" / "hoi4d" / "tiny_seq"
    assert sorted(p.name for p in seq_out.iterdir()) == ["0000000", "0000004"]
    m_ok = json.loads((run_ok / "metrics.json").read_text())
    assert m_ok["status"] == "done"
    assert m_ok["overall"]["frames_done"] == 6
    assert m_ok["overall"]["num_clips"] == 2
    assert "updated_at" in m_ok

    run_fail = tmp_path / "run_fail"
    with pytest.raises(RuntimeError, match="boom on GPU"):
        infer_mod.run_sequence_inference(
            dataset="hoi4d",
            sequence_id="tiny_seq",
            extractor="wilor",
            chunk_size=4,
            run_dir=run_fail,
            extractor_instance=_BoomExtractor(),
        )
    m_fail = json.loads((run_fail / "metrics.json").read_text())
    assert m_fail["status"] == "failed"
    assert "boom on GPU" in m_fail["error"]


def test_cli_infer_parses_args(monkeypatch: pytest.MonkeyPatch) -> None:
    from robot import cli
    from robot.extractors import infer as infer_mod

    captured: dict[str, object] = {}

    def _fake_run(**kwargs: object) -> Path:
        captured.update(kwargs)
        return Path("/tmp/fake")

    monkeypatch.setattr(infer_mod, "run_sequence_inference", _fake_run)
    cli.main([
        "infer",
        "--dataset", "epic_kitchens",
        "--sequence", "P01_01",
        "--extractor", "wilor",
        "--start", "10",
        "--max-frames", "64",
        "--stride", "2",
        "--chunk-size", "32",
        "--camera-mode", "identity",
        "--device", "cpu",
    ])
    assert captured["dataset"] == "epic_kitchens"
    assert captured["sequence_id"] == "P01_01"
    assert captured["extractor"] == "wilor"
    assert captured["start"] == 10
    assert captured["max_frames"] == 64
    assert captured["stride"] == 2
    assert captured["chunk_size"] == 32
    assert captured["camera_mode"] == "identity"
    assert captured["device"] == "cpu"
