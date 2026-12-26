"""Fetch KITTI stereo sequences with ground-truth poses into data/kitti/.

Source: the KITTI raw recordings that the odometry benchmark was cut from, from
the archive the KITTI site links to. Only the grey images and the GPS/IMU
readings are read out of each archive, by byte range. KITTI is licensed
CC BY-NC-SA 3.0; no image or pose is part of this repository.

Output layout (``data/kitti/<sequence>/``), as in the odometry benchmark:
    image_0/000000.png ...   left grey camera
    image_1/000000.png ...   right grey camera
    times.txt                seconds from the first frame
    calib.txt                P0 and P1
    poses.txt                left camera to first frame, from the GPS/IMU unit

    python scripts/download_kitti.py --sequence 04
"""

from __future__ import annotations

import argparse
import io
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
DATA = Path(__file__).resolve().parents[1] / "data" / "kitti"
DAY = "2011_09_30"
# Odometry sequence: (drive, first frame, last frame), from the benchmark's development kit.
SEQUENCES = {
    "04": ("0016", 0, 270),
    "05": ("0018", 0, 2760),
    "06": ("0020", 0, 1100),
    "07": ("0027", 0, 1100),
    "09": ("0033", 0, 1590),
    "10": ("0034", 0, 1200),
}


class RemoteFile(io.RawIOBase):
    """A file on a web server, read in blocks as they are needed."""

    def __init__(self, url: str, block: int = 8 << 20) -> None:
        self.url, self.block, self.pos = url, block, 0
        self.blocks: dict[int, bytes] = {}
        with self._open(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    @staticmethod
    def _open(request: urllib.request.Request):  # noqa: ANN205
        for attempt in range(5):
            try:
                return urllib.request.urlopen(request, timeout=60)
            except (urllib.error.URLError, TimeoutError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        raise AssertionError

    def _block(self, i: int) -> bytes:
        if i not in self.blocks:
            last = min(self.size, (i + 1) * self.block) - 1
            request = urllib.request.Request(self.url, headers={"Range": f"bytes={i * self.block}-{last}"})
            with self._open(request) as r:
                data = r.read()
            while len(self.blocks) >= 4:
                self.blocks.pop(next(iter(self.blocks)))
            self.blocks[i] = data
        return self.blocks[i]

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        return self.pos

    def readinto(self, buffer) -> int:  # noqa: ANN001
        if self.pos >= self.size:
            return 0
        i, start = divmod(self.pos, self.block)
        part = self._block(i)[start : start + len(buffer)]
        buffer[: len(part)] = part
        self.pos += len(part)
        return len(part)


def open_remote(name: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(f"{URL}/{name}"), buffer_size=1 << 20))


def read_calibration(text: str) -> dict[str, np.ndarray]:
    out = {}
    for line in text.splitlines():
        key, _, values = line.partition(":")
        try:
            out[key] = np.array([float(v) for v in values.split()])
        except ValueError:
            continue
    return out


def rigid(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rotation.reshape(3, 3)
    t[:3, 3] = translation
    return t


def imu_pose(oxts: np.ndarray, scale: float) -> np.ndarray:
    """IMU to a flat map, by the Mercator projection of KITTI's development kit."""
    lat, lon, alt, roll, pitch, yaw = oxts[:6]
    radius = 6378137.0
    x = scale * lon * np.pi * radius / 180
    y = scale * radius * np.log(np.tan((90 + lat) * np.pi / 360))
    (cr, cp, cy), (sr, sp, sy) = np.cos([roll, pitch, yaw]), np.sin([roll, pitch, yaw])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rigid(rz @ ry @ rx, np.array([x, y, alt]))


def camera_poses(readings: list[np.ndarray], camera_from_imu: np.ndarray) -> np.ndarray:
    """Left camera of each frame in the coordinates of the first frame's."""
    scale = np.cos(readings[0][0] * np.pi / 180)
    world = [imu_pose(r, scale) for r in readings]
    to_first = camera_from_imu @ np.linalg.inv(world[0])
    return np.array([to_first @ w @ np.linalg.inv(camera_from_imu) for w in world])


def download(name: str) -> Path:
    drive, first, last = SEQUENCES[name]
    out = DATA / name
    if (out / "poses.txt").exists():
        print(f"{name}: already present")
        return out
    with open_remote(f"{DAY}_calib.zip") as z:
        cam = read_calibration(z.read(f"{DAY}/calib_cam_to_cam.txt").decode())
        velo = read_calibration(z.read(f"{DAY}/calib_velo_to_cam.txt").decode())
        imu = read_calibration(z.read(f"{DAY}/calib_imu_to_velo.txt").decode())
    camera_from_imu = (
        rigid(cam["R_rect_00"], np.zeros(3)) @ rigid(velo["R"], velo["T"]) @ rigid(imu["R"], imu["T"])
    )
    folder = f"{DAY}/{DAY}_drive_{drive}_sync"
    with open_remote(f"{DAY}_drive_{drive}/{DAY}_drive_{drive}_sync.zip") as z:
        for camera in ("0", "1"):
            (out / f"image_{camera}").mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(range(first, last + 1)):
                data = z.read(f"{folder}/image_0{camera}/data/{frame:010d}.png")
                (out / f"image_{camera}" / f"{i:06d}.png").write_bytes(data)
        stamps = z.read(f"{folder}/image_00/timestamps.txt").decode().split("\n")[first : last + 1]
        readings = [
            np.array(z.read(f"{folder}/oxts/data/{frame:010d}.txt").split(), dtype=float)
            for frame in range(first, last + 1)
        ]
    # Nanoseconds: more digits than datetime takes.
    clock = [datetime.fromisoformat(s.strip()[:26]) for s in stamps]
    (out / "times.txt").write_text("\n".join(f"{(c - clock[0]).total_seconds():.6f}" for c in clock) + "\n")
    rows = [" ".join(f"{v:.12e}" for v in cam[f"P_rect_0{c}"]) for c in ("0", "1")]
    (out / "calib.txt").write_text(f"P0: {rows[0]}\nP1: {rows[1]}\n")
    poses = camera_poses(readings, camera_from_imu)
    np.savetxt(out / "poses.txt", poses[:, :3].reshape(len(poses), 12), fmt="%.9e")
    travelled = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1).sum()
    print(f"{name}: {len(poses)} frames, {travelled:.0f} m -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequence", action="append", required=True, choices=sorted(SEQUENCES))
    for name in ap.parse_args().sequence:
        download(name)


if __name__ == "__main__":
    main()
