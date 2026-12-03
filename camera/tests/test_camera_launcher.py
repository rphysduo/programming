"""Exercise the shared launcher and the browser calibration entry point."""

import json

from flask import Flask
import pytest

from camera.__main__ import main
from camera.calibration_tools import web_calibrate, web_tags
from camera.static_validation import validate_stereo_3d


@pytest.mark.parametrize("command, option", [
    (["preview"], "--display-width"),
    (["calibrate"], "--mode"),
    (["validate", "capture"], "--port"),
    (["validate", "label"], "--port"),
    (["record", "web"], "--calib-dir"),
    (["analyze", "annotate"], "--session"),
    (["diagnose"], "--roi-file"),
    (["flatness"], "--help"),
    (["demo"], "--output-dir"),
])
def test_launcher_forwards_subcommand_help(command, option, capsys):
    with pytest.raises(SystemExit) as result:
        main([*command, "--help"])
    assert result.value.code == 0
    assert option in capsys.readouterr().out


def test_preview_launcher_serves_both_cameras(monkeypatch):
    workers = []

    def register_worker(worker):
        workers.append(worker)

    def test_server(app, *, host, port, threaded):
        client = app.test_client()
        assert port == 5000
        page = client.get("/")
        assert b"/video/cam0" in page.data and b"/video/cam1" in page.data
        status = client.get("/status").get_json()
        assert status["cam0"]["label"] == "cam0 (4)"
        assert status["cam1"]["label"] == "cam1 (7)"

    monkeypatch.setattr(web_tags.CameraWorker, "start", register_worker)
    monkeypatch.setattr(Flask, "run", test_server)
    main(["preview", "--cam0", "4", "--cam1", "7"])
    assert len(workers) == 2
    assert all(worker._stop.is_set() for worker in workers)


@pytest.mark.parametrize("mode, board, cameras", [
    ("individual", "small", {"cam0"}),
    ("stereo", "small", {"cam0", "cam1"}),
    ("world", "long", {"cam0", "cam1"}),
])
def test_calibration_launcher_serves_browser_controls(mode, board, cameras, tmp_path, monkeypatch):
    runners = []
    app_calls = []

    # Use the real calibration setup and Flask routes with no camera thread.
    def register_runner(runner):
        runners.append(runner)

    monkeypatch.setattr(web_calibrate.CalibrationRunner, "start", register_runner)

    def test_server(app, *, host, port, threaded):
        app_calls.append(port)
        client = app.test_client()
        assert b"Capture Now" in client.get("/").data
        status = client.get("/status").get_json()
        assert status["mode"] == mode
        assert set(status["cams"]) == cameras
        assert client.post("/capture").get_json()["ok"]
        assert client.post("/finish").get_json()["ok"]

    monkeypatch.setattr(Flask, "run", test_server)
    roi = tmp_path / "roi.json"
    targets = {"camera"} if mode == "individual" else cameras
    roi.write_text(json.dumps({key: [[1, 1], [50, 1], [50, 40], [1, 40]] for key in targets}))
    output = tmp_path / "candidate.npz"
    main([
        "calibrate", "--mode", mode, "--board", board, "--roi-file", str(roi),
        "--output", str(output), "--world-output", str(output),
    ])

    assert app_calls == [5001]
    runner, = runners
    assert runner.capture_event.is_set()
    assert runner.finish_event.is_set()
    assert runner.stop_event.is_set()
    assert not output.exists()


def test_static_capture_launcher_serves_capture_control(wave_session, tmp_path, monkeypatch):
    workers = []
    session = tmp_path / "static"

    def register_worker(worker):
        workers.append(worker)

    def test_server(app, *, host, port, threaded, use_reloader):
        client = app.test_client()
        assert port == 5002
        assert b"Capture Pair" in client.get("/").data
        assert client.get("/status").get_json()["session"] == str(session)
        assert client.post("/capture").get_json()["ok"]

    monkeypatch.setattr(validate_stereo_3d.StereoCaptureWorker, "start", register_worker)
    monkeypatch.setattr(validate_stereo_3d.StereoCaptureWorker, "join", lambda self, timeout: None)
    monkeypatch.setattr(Flask, "run", test_server)
    assert main(["validate", "capture", "--calib-dir", str(wave_session / "calibration"),
                 "--session", str(session)]) == 0
    worker, = workers
    assert worker.state.capture_event.is_set()
    assert worker.state.stop_event.is_set()
