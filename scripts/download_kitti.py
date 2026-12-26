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
import http.client
import io
import struct
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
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


def fetch(url: str, first: int, last: int) -> bytes:
    """Bytes ``first`` to ``last`` of a file on a web server, both included."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                data = r.read()
            if len(data) == last - first + 1:
                return data
        except (OSError, http.client.HTTPException):
            if attempt == 5:
                raise
        time.sleep(2**attempt)
    raise OSError(f"{url}: could not read bytes {first} to {last}")


class RemoteFile(io.RawIOBase):
    """Enough of a file for ``zipfile`` to read the table of contents."""

    def __init__(self, url: str) -> None:
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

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
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        buffer[:n] = fetch(self.url, self.pos, self.pos + n - 1)
        self.pos += n
        return n


class RemoteZip:
    """A zip archive on a web server, of which only the wanted files are fetched."""

    def __init__(self, url: str) -> None:
        self.url = url
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=1 << 20)) as z:
            self.files = {f.filename: f for f in z.infolist()}

    def read(self, name: str) -> bytes:
        f = self.files[name]
        # The local header repeats the name and may carry more extra data than
        # the table of contents says, so ask for a little more than needed.
        room = 30 + len(name.encode()) + 256
        data = fetch(self.url, f.header_offset, f.header_offset + room + f.compress_size - 1)
        name_length, extra_length = struct.unpack("<HH", data[26:30])
        start = 30 + name_length + extra_length
        body = data[start : start + f.compress_size]
        if f.compress_type == zipfile.ZIP_DEFLATED:
            body = zlib.decompress(body, -15)
        if zlib.crc32(body) != f.CRC:
            raise OSError(f"{name}: checksum does not match")
        return body

    def read_all(self, names: list[str]) -> Iterator[bytes]:
        with ThreadPoolExecutor(12) as pool:
            yield from pool.map(self.read, names)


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
    z = RemoteZip(f"{URL}/{DAY}_calib.zip")
    cam = read_calibration(z.read(f"{DAY}/calib_cam_to_cam.txt").decode())
    velo = read_calibration(z.read(f"{DAY}/calib_velo_to_cam.txt").decode())
    imu = read_calibration(z.read(f"{DAY}/calib_imu_to_velo.txt").decode())
    camera_from_imu = (
        rigid(cam["R_rect_00"], np.zeros(3)) @ rigid(velo["R"], velo["T"]) @ rigid(imu["R"], imu["T"])
    )
    folder = f"{DAY}/{DAY}_drive_{drive}_sync"
    z = RemoteZip(f"{URL}/{DAY}_drive_{drive}/{DAY}_drive_{drive}_sync.zip")
    frames = range(first, last + 1)
    for camera in ("0", "1"):
        (out / f"image_{camera}").mkdir(parents=True, exist_ok=True)
        images = z.read_all([f"{folder}/image_0{camera}/data/{frame:010d}.png" for frame in frames])
        for i, data in enumerate(images):
            (out / f"image_{camera}" / f"{i:06d}.png").write_bytes(data)
    stamps = z.read(f"{folder}/image_00/timestamps.txt").decode().split("\n")[first : last + 1]
    texts = z.read_all([f"{folder}/oxts/data/{frame:010d}.txt" for frame in frames])
    readings = [np.array(t.split(), dtype=float) for t in texts]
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
