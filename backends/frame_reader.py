"""Read consecutive frames without seeking for videos verified by the frame allowlist."""

import hashlib, time
from pathlib import Path


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install(validated_videos):
    import cv2
    from evidence.frame_cache import ClipFrameCache

    original = ClipFrameCache.build.__func__
    verified = {}
    stats = dict(builds=0, seeks=0, sequential_reads=0, unvalidated_fallbacks=0)

    def build(cls, video_path, meta, fids, *, max_fid_backtrack=64):
        path = str(Path(video_path).resolve())
        proof = validated_videos.get(path)
        if not proof or not proof.get("all_frames_bitwise_equal"):
            stats["unvalidated_fallbacks"] += 1
            return original(cls, video_path, meta, fids, max_fid_backtrack=max_fid_backtrack)
        stat = Path(path).stat()
        signature = (stat.st_size, stat.st_mtime_ns)
        if verified.get(path) != signature:
            assert file_sha(path) == proof["video_sha256"], (
                "Input video changed since CPU equivalence validation"
            )
            verified[path] = signature
        unique = sorted({max(0, min(meta.total_frames - 1, int(fid))) for fid in fids})
        by_request = {}
        stats["builds"] += 1
        if not unique:
            return cls(video_path, meta, by_request)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError("Cannot open video: " + video_path)
        back = max(0, int(max_fid_backtrack))
        expected_next = None
        try:
            for requested in unique:
                frame = None
                used = requested
                last_tried = requested
                if (
                    expected_next == requested
                    and abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - requested) < 1e-6
                ):
                    ok, value = cap.read()
                    if ok and value is not None:
                        frame = value.copy()
                        stats["sequential_reads"] += 1
                if frame is None:
                    for current in range(requested, max(0, requested - back) - 1, -1):
                        last_tried = current
                        cap.set(cv2.CAP_PROP_POS_FRAMES, current)
                        stats["seeks"] += 1
                        ok, value = cap.read()
                        if ok and value is not None:
                            frame = value.copy()
                            used = current
                            break
                if frame is None:
                    raise RuntimeError(
                        f"Cannot read frame fid={requested} from {video_path} (tried fids {requested} down to {last_tried})"
                    )
                by_request[requested] = (frame, used)
                expected_next = used + 1
        finally:
            cap.release()
        return cls(video_path, meta, by_request)

    ClipFrameCache.build = classmethod(build)
    return dict(stats=stats, original_build=original)
