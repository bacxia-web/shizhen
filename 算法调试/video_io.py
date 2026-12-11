"""Fast local video decoding, rotation handling, and JPEG output via PyAV + ffprobe."""

from __future__ import annotations

import json
import subprocess
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import av
import numpy as np
from av.codec.hwaccel import HWAccel, hwdevices_available


@dataclass(frozen=True)
class VideoMeta:
    path: Path
    duration_us: int
    frame_us: int
    fps: float
    width: int  # display width after rotation
    height: int  # display height after rotation
    rotation: int  # clockwise degrees: 0, 90, 180, 270
    file_size: int
    mtime_ns: int

    @property
    def end_us(self) -> int:
        return max(0, self.duration_us - min(self.duration_us, self.frame_us))


def _detect_rotation_clockwise(path: Path) -> int:
    """Returns clockwise display rotation (0, 90, 180, 270) via ffprobe."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream_tags=rotate:stream_side_data=rotation",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0
        payload = json.loads(proc.stdout)
        streams = payload.get("streams") or []
        if not streams:
            return 0
        st = streams[0]
        tags = st.get("tags") or {}
        if "rotate" in tags:
            return int(round(float(tags["rotate"]))) % 360
        for sd in st.get("side_data_list") or []:
            if "rotation" in sd:
                # DisplayMatrix rotation is counter-clockwise in ffprobe (-90 => 90 CW).
                return (-int(round(float(sd["rotation"])))) % 360
    except Exception:
        return 0
    return 0


def probe_video(path: Path) -> VideoMeta:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    stat = path.stat()
    rotation = _detect_rotation_clockwise(path)

    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"No video stream in {path}")
        stream = container.streams.video[0]
        raw_w, raw_h = int(stream.width), int(stream.height)
        if rotation in (90, 270):
            disp_w, disp_h = raw_h, raw_w
        else:
            disp_w, disp_h = raw_w, raw_h

        fps = 30.0
        if stream.average_rate and float(stream.average_rate) > 0:
            fps = float(stream.average_rate)
        elif stream.guessed_rate and float(stream.guessed_rate) > 0:
            fps = float(stream.guessed_rate)

        duration_us = 0
        if stream.duration and stream.time_base:
            duration_us = int(round(float(stream.duration * stream.time_base) * 1_000_000))
        elif container.duration and container.duration > 0:
            duration_us = int(round(container.duration * 1_000_000 / av.time_base))

        frame_us = max(1, int(round(1_000_000.0 / max(1.0, fps))))
        if duration_us <= 0 and stream.frames > 0:
            duration_us = stream.frames * frame_us

    if duration_us <= 0:
        raise ValueError(f"Could not determine duration for {path}")

    return VideoMeta(
        path=path,
        duration_us=duration_us,
        frame_us=frame_us,
        fps=fps,
        width=disp_w,
        height=disp_h,
        rotation=rotation,
        file_size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def _frame_to_rgb(frame: av.VideoFrame, rotation: int, max_edge: Optional[int]) -> np.ndarray:
    """Converts a PyAV frame to display-oriented RGB uint8, scaled to max_edge."""
    raw_w, raw_h = frame.width, frame.height
    if max_edge is not None and max(raw_w, raw_h) > max_edge:
        scale = float(max_edge) / float(max(raw_w, raw_h))
        tw = max(2, int(round(raw_w * scale)))
        th = max(2, int(round(raw_h * scale)))
        rgb = frame.reformat(width=tw, height=th, format="rgb24", interpolation="BILINEAR").to_ndarray(
            format="rgb24"
        )
    else:
        rgb = frame.to_ndarray(format="rgb24")

    if rotation == 90:
        rgb = np.ascontiguousarray(np.rot90(rgb, k=-1))
    elif rotation == 180:
        rgb = np.ascontiguousarray(np.rot90(rgb, k=2))
    elif rotation == 270:
        rgb = np.ascontiguousarray(np.rot90(rgb, k=1))
    return rgb


def decode_ranges(
    meta: VideoMeta,
    ranges: List[Tuple[int, int]],
    wanted_fn: Callable[[int], bool],
    sink_fn: Callable[[int, np.ndarray], None],
    max_edge: int = 512,
) -> int:
    """Decodes frames within sorted (start_us, end_us) ranges, invoking sink only when wanted_fn(pts_us)."""
    if not ranges:
        return 0
    decoded_count = 0
    with av.open(str(meta.path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base)

        for start_us, end_us in ranges:
            if start_us > 0:
                seek_target = max(0, int(round((start_us - 200_000) / 1_000_000.0 * av.time_base)))
                try:
                    container.seek(seek_target, backward=True, any_frame=False)
                except av.error.FFmpegError:
                    container.seek(0, backward=True)
            else:
                try:
                    container.seek(0, backward=True)
                except av.error.FFmpegError:
                    pass

            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                pts_us = max(0, int(round(frame.pts * tb * 1_000_000.0)))
                if pts_us < start_us - meta.frame_us // 2:
                    continue
                if pts_us > end_us + meta.frame_us // 2:
                    break
                if wanted_fn(pts_us):
                    rgb = _frame_to_rgb(frame, meta.rotation, max_edge=max_edge)
                    sink_fn(pts_us, rgb)
                    decoded_count += 1
    return decoded_count


@contextmanager
def _video_reader(meta: VideoMeta):
    options = {}
    if max(meta.width, meta.height) >= 1280 and 'videotoolbox' in hwdevices_available():
        options['hwaccel'] = HWAccel('videotoolbox', allow_software_fallback=True)
    try:
        container = av.open(str(meta.path), **options)
    except av.error.FFmpegError:
        container = av.open(str(meta.path))
    with container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO" if max(meta.width, meta.height) >= 1280 else "SLICE"
        stream.codec_context.thread_count = 4
        yield container, stream


def read_neighbor(meta: VideoMeta, t_us: int, step: int, max_edge: Optional[int] = 1280):
    """Snap to the nearest display PTS, then move at most one presented frame."""
    if step not in (-1, 0, 1):
        raise ValueError("逐帧方向必须为 -1、0 或 1。")
    target = max(0, min(int(t_us), meta.duration_us))
    with _video_reader(meta) as (container, stream):
        tb_us = float(stream.time_base) * 1_000_000
        start_pts = stream.start_time or 0
        lookback = max(100_000, 3 * meta.frame_us)
        while True:
            seek_us = max(0, target - lookback)
            try:
                container.seek(start_pts + int(seek_us / tb_us), stream=stream, backward=True)
            except av.error.FFmpegError:
                seek_us = 0
                container.seek(start_pts, stream=stream, backward=True)
            # Two on each side cover the predecessor and successor of either
            # nearest-frame choice, even across a long VFR display interval.
            window = deque(maxlen=4)
            after = 0
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                pts = round((frame.pts - start_pts) * tb_us)
                if pts < 0 or (window and pts <= window[-1][0]):
                    continue
                window.append((pts, frame))
                after += int(pts > target)
                if after == 2:
                    break
            if window:
                nearest = min(range(len(window)), key=lambda i: abs(window[i][0] - target))
                desired = nearest + step
                missing_left = window[0][0] > target or desired < 0
                if not missing_left or seek_us == 0:
                    actual, chosen = window[max(0, min(len(window) - 1, desired))]
                    return actual, _frame_to_rgb(chosen, meta.rotation, max_edge)
            if seek_us == 0:
                raise ValueError("未能读取原片中的可显示帧。")
            # A seek may land exactly on a keyframe or inside a multi-second
            # VFR gap. Widen only until the needed predecessor is available.
            lookback *= 2


def iter_frames_at(
    meta: VideoMeta, timestamps_us: Iterable[int], max_edge: Optional[int] = 1280,
) -> Iterator[Tuple[int, int, np.ndarray]]:
    """Yield requested time, actual presentation time, and display-oriented pixels.

    The timeline is relative to the video stream start. Nearest-frame selection
    works with variable frame rates and holds at most two decoded frames here.
    """
    targets = sorted(set(int(t) for t in timestamps_us))
    if not targets:
        return
    with _video_reader(meta) as (container, stream):
        tb = float(stream.time_base)
        start_pts = stream.start_time or 0
        start = 0
        while start < len(targets):
            stop = start + 1
            while stop < len(targets) and targets[stop] - targets[stop - 1] <= 2_000_000:
                stop += 1
            target_pts = start_pts + int(targets[start] / (tb * 1_000_000))
            try:
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)
            except av.error.FFmpegError:
                container.seek(start_pts, stream=stream, backward=True)
            previous = None
            previous_us = 0
            idx = start
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                pts_us = int(round((frame.pts - start_pts) * tb * 1_000_000))
                if pts_us < 0:
                    continue
                while idx < stop and targets[idx] <= pts_us:
                    t = targets[idx]
                    use_previous = previous is not None and t - previous_us <= pts_us - t
                    chosen, actual = (previous, previous_us) if use_previous else (frame, pts_us)
                    yield t, actual, _frame_to_rgb(chosen, meta.rotation, max_edge)
                    idx += 1
                previous, previous_us = frame, pts_us
                if idx == stop:
                    break
            while idx < stop and previous is not None:
                yield targets[idx], previous_us, _frame_to_rgb(previous, meta.rotation, max_edge)
                idx += 1
            start = stop


def extract_frames_at(
    meta: VideoMeta, timestamps_us: Iterable[int], max_edge: Optional[int] = 1280,
) -> Dict[int, np.ndarray]:
    """Return nearest frames keyed by requested time (the original public API)."""
    return {req: rgb for req, _, rgb in iter_frames_at(meta, timestamps_us, max_edge)}


def save_jpeg(rgb: np.ndarray, out_path: Path, qscale: int = 3) -> None:
    """Saves an RGB uint8 numpy array as a JPEG using PyAV mjpeg encoder."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(jpeg_bytes(rgb, qscale))


def jpeg_bytes(rgb: np.ndarray, qscale: int = 4) -> bytes:
    """Encode one display-oriented RGB frame, preserving odd dimensions."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    encoded = BytesIO()
    with av.open(encoded, mode="w", format="mjpeg") as out:
        st = out.add_stream("mjpeg", rate=1)
        st.width = w
        st.height = h
        st.pix_fmt = "yuvj444p"
        st.codec_context.qmin = st.codec_context.qmax = max(2, min(31, qscale))
        vf = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in st.encode(vf):
            out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)
    return encoded.getvalue()
