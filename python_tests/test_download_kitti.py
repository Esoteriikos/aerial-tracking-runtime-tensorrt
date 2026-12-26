import importlib.util
import zipfile
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "download_kitti", Path(__file__).resolve().parents[1] / "scripts" / "download_kitti.py"
)
kitti = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kitti)


def test_driving_north_moves_the_camera_forward():
    # The camera looks along the vehicle's x axis; yaw 90 degrees is north.
    camera_from_imu = kitti.rigid(np.array([0, -1, 0, 0, 0, -1, 1, 0, 0.0]), np.zeros(3))
    readings = [np.array([49.0 + k * 1e-5, 8.4, 110.0, 0, 0, np.pi / 2]) for k in range(3)]
    poses = kitti.camera_poses(readings, camera_from_imu)
    np.testing.assert_allclose(poses[0], np.eye(4), atol=1e-9)
    # 1e-5 degrees of latitude are 1.11 m.
    assert poses[2][2, 3] == pytest.approx(2.226, abs=0.01)
    assert abs(poses[2][0, 3]) < 1e-3


def test_calibration_lines_without_numbers_are_ignored():
    c = kitti.read_calibration("calib_time: 09-Jan-2012 14:00:15\nT: 1.0 2.0 3.0\n")
    assert list(c) == ["T"]
    assert c["T"].tolist() == [1, 2, 3]


def test_single_files_are_read_out_of_an_archive(tmp_path, monkeypatch):
    path = tmp_path / "a.zip"
    big = bytes(range(256)) * 500
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("folder/stored.bin", big)
        z.writestr("folder/packed.bin", big, compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("last.txt", "end")
    archive = path.read_bytes()
    asked = []

    def fetch(url, first, last):
        asked.append(last - first + 1)
        return archive[first : last + 1]

    monkeypatch.setattr(kitti, "fetch", fetch)
    monkeypatch.setattr(
        kitti.RemoteFile, "__init__", lambda s, u: s.__dict__.update(url=u, pos=0, size=len(archive))
    )
    z = kitti.RemoteZip("x")
    asked.clear()
    assert list(z.read_all(["folder/packed.bin", "folder/stored.bin"])) == [big, big]
    assert min(asked) < 3000  # the packed file does not cost its full size
    assert z.read("last.txt") == b"end"
