"""Incremental episode storage and offline validation. No ROS or camera imports."""

import json
import re
import subprocess
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import h5py
import numpy as np

SAMPLE = np.dtype(
    [
        ("time_ns", "<i8"),
        ("sequence", "<i8"),
        ("master_ros_ns", "<i8"),
        ("puppet_ros_ns", "<i8"),
        ("master_time_ns", "<i8"),
        ("puppet_time_ns", "<i8"),
        ("action_raw", "<f4", 7),
        ("master_qpos", "<f8", 7),
        ("qpos", "<f8", 7),
        ("qvel", "<f8", 7),
        ("effort", "<f8", 7),
    ]
)


FRAME = np.dtype([("time_ns", "<i8"), ("number", "<i8"), ("device_ms", "<f8")])
OBSERVATIONS = ("master_qpos", "qpos", "qvel", "effort")


@contextmanager
def encoder(path, config):
    # A fragment per second leaves earlier fragments readable after an interruption.
    fps = str(config["fps"])
    command = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "{width}x{height}".format(**config),
        "-framerate",
        fps,
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-tune",
        "zerolatency",
        "-crf",
        "18",
        "-g",
        fps,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+frag_keyframe+empty_moov+default_base_moof",
        str(path),
    ]
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=errors, start_new_session=True
        ) as process,
    ):
        try:
            yield process.stdin
        finally:
            try:
                process.stdin.close()
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("Encoder timed out for " + str(path))
            if process.returncode:
                errors.seek(0)
                raise RuntimeError(
                    "Encoder failed for {}: {}".format(path, errors.read().decode(errors="replace"))
                )


def check_video(path, config, count):
    field = "nb_read_packets"
    # A repeated terminal Ctrl+C can otherwise kill ffprobe during finalization.
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=width,height," + field,
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
        start_new_session=True,
    )
    if result.returncode or result.stderr:
        raise RuntimeError(
            f"Video check failed for {path} (ffprobe exit {result.returncode}): {result.stderr.strip()}"
        )
    streams = json.loads(result.stdout)["streams"]
    if not streams or (streams[0]["width"], streams[0]["height"], streams[0].get(field)) != (
        config["width"],
        config["height"],
        str(count),
    ):
        raise RuntimeError(
            "Expected {} frames at {}x{} in {}".format(count, config["width"], config["height"], path)
        )


def preflight_storage(root, config):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        path = Path(directory)
        with h5py.File(path / "test.hdf5", "x") as data:
            data.create_dataset("sample", (1,), dtype=SAMPLE)
        with encoder(path / "test.mp4", config) as video:
            video.write(bytes(config["width"] * config["height"] * 3))
        check_video(path / "test.mp4", config, 1)


def allocate(root):
    indices = [int(m[1]) for p in root.iterdir() if (m := re.fullmatch(r"episode_(\d+)", p.name))]
    index = max(indices, default=-1) + 1
    while True:
        path = root / f"episode_{index:06d}"
        try:
            path.mkdir()
            return path
        except FileExistsError:
            index += 1


def metadata(path, info):
    temp = path / "metadata.json.tmp"
    temp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    temp.replace(path / "metadata.json")


def nearest(times, targets):
    """Closest actual sample, preferring the earlier one for a tie."""
    if not len(times):
        raise ValueError("Cannot align an empty stream")
    right = np.minimum(np.searchsorted(times, targets), len(times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(np.abs(targets - times[left]) <= np.abs(times[right] - targets), left, right)


def normalize(raw, info):
    action = raw.astype(np.float64)
    for i, side in enumerate(info["sides"]):
        cfg = info["calibration"][side]
        closed = cfg["PUPPET_GRIPPER_JOINT_CLOSE"]
        opened = cfg["PUPPET_GRIPPER_JOINT_OPEN"]
        col = 7 * i + 6
        action[:, col] = (action[:, col] - closed) / (opened - closed)
    return action


def align(data, info):
    # Keep every independent command in native/. Produce a convenient combined
    # view on the first selected worker's actual tick times, with source indices.
    sides = info["sides"]
    times = data["native/" + sides[0]]["time_ns"]
    data["timestamps_ns"] = times
    indices = np.column_stack([nearest(data["native/" + side]["time_ns"], times) for side in sides])
    data["sample_indices"] = indices
    shape = (len(times), 7 * len(sides))
    data.create_dataset("action_raw", shape, dtype="f4")
    data.create_dataset("action", shape, dtype="f8")
    for key in OBSERVATIONS:
        data.create_dataset("observations/" + key, shape, dtype="f8")
    for start in range(0, len(times), 2048):
        batch = slice(start, start + 2048)
        rows = []
        for i, side in enumerate(sides):
            idx = indices[batch, i]
            # Slice first. h5py fancy indexing does not support repeated indices.
            samples = data["native/" + side][idx[0] : idx[-1] + 1]
            rows.append(samples[idx - idx[0]])
        raw = np.hstack([row["action_raw"] for row in rows])
        data["action_raw"][batch] = raw
        data["action"][batch] = normalize(raw, info)
        for key in OBSERVATIONS:
            data["observations/" + key][batch] = np.hstack([row[key] for row in rows])
    for name in info["config"]["cameras"]:
        cam = data["cameras/" + name]
        cam["frame_index"] = nearest(cam["frames"]["time_ns"], times)
    info["actions"] = len(times)
    info["action_hz"] = rate(times)


def rate(times):
    return (len(times) - 1) * 1e9 / (times[-1] - times[0]) if len(times) > 1 else 0.0


def summary(info):
    cameras = ", ".join(
        "{} {} frames ({:.1f} FPS, {} dropped)".format(
            name, stats["frames"], stats["fps"], stats["dropped"]
        )
        for name, stats in info["videos"].items()
    )
    return "{:.2f}s, {} actions ({:.1f} Hz), {}".format(
        info["duration_s"], info["actions"], info["action_hz"], cameras
    )


def check_times(times, name, info):
    if not len(times):
        raise ValueError("No samples for " + name)
    if times[0] < 0 or times[-1] > round(info["duration_s"] * 1e9) or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid timestamps for " + name)


def write_episode(root, info, events):
    """Consume bounded, ordered events from the session's writer thread."""
    path = allocate(root)
    info["status"] = "recording"
    metadata(path, info)
    print(f"Recording {path}. Press Enter to save and pause recording.", flush=True)
    try:
        _write_streams(path, info, events)
        if info.get("error"):
            raise RuntimeError(info["error"])
        info["status"] = "complete"
        metadata(path, info)
        print(f"Saved {path}: {summary(info)}", flush=True)
    except Exception as exc:
        info.update(status="incomplete", error=str(exc))
        metadata(path, info)
        raise RuntimeError(f"Incomplete episode at {path}: {exc}") from exc
    return path


def _write_streams(path, info, events):
    config = info["config"]
    (path / "videos").mkdir()
    paths = {name: path / "videos" / (name + ".mp4") for name in config["cameras"]}
    with h5py.File(path / "data.hdf5", "x") as data, ExitStack() as stack:
        videos = {name: stack.enter_context(encoder(p, config)) for name, p in paths.items()}
        data.attrs["monotonic_start_ns"] = info["monotonic_start_ns"]
        data.attrs["sim"] = info["simulated"]
        streams = {"native/" + s: SAMPLE for s in info["sides"]}
        streams.update({"cameras/" + name + "/frames": FRAME for name in videos})
        buffers = {key: [] for key in streams}
        for key, dtype in streams.items():
            data.create_dataset(key, (0,), maxshape=(None,), chunks=(128,), dtype=dtype)

        def flush():
            for key, items in buffers.items():
                if items:
                    ds = data[key]
                    size = len(ds)
                    ds.resize(size + len(items), axis=0)
                    ds[size:] = np.asarray(items, dtype=streams[key])
                    items.clear()
            data.flush()

        try:
            for kind, name, item in events:
                if kind == "stop":
                    info["duration_s"] = (name - info["monotonic_start_ns"]) / 1e9
                    info["error"] = item
                    break
                if kind == "sample":
                    buf = buffers["native/" + name]
                    buf.append(item)
                else:
                    videos[name].write(item.rgb)
                    buf = buffers["cameras/" + name + "/frames"]
                    buf.append((item.time_ns - info["monotonic_start_ns"], item.number, item.device_ms))
                if len(buf) >= 32:
                    flush()
        finally:
            flush()
        stack.close()
        if "duration_s" not in info:
            raise RuntimeError("Recording ended without a stop marker")
        for key in streams:
            check_times(data[key]["time_ns"], key, info)
        info["commands"] = {side: len(data["native/" + side]) for side in info["sides"]}
        info["videos"] = {}
        for name, video in paths.items():
            frames = data["cameras/" + name + "/frames"][:]
            check_video(video, config, len(frames))
            dropped = int(np.maximum(0, np.diff(frames["number"]) - 1).sum())
            info["videos"][name] = {
                "frames": len(frames),
                "fps": rate(frames["time_ns"]),
                "dropped": dropped,
            }
        align(data, info)
