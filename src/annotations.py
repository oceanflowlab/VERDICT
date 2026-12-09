"""Read benchmark annotations from a user-supplied local dataset directory."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def _read(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing annotation file: {path}. See Data Preparation in README.md.")
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def _by_video(path):
    result = {}
    for filename, row in _read(path).items():
        video = Path(filename).stem
        if video in result:
            raise ValueError(f"Duplicate video {video} in {path}")
        result[video] = row
    return result


def query_digest(query):
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def reference_digest(span, boxes, seconds=None):
    # The same coordinates may be encoded as integers or floats by different exporters.
    data = [span, [None if b is None else list(map(float, b)) for b in boxes], seconds]
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class Annotations:
    def __init__(self, directory, dataset):
        if directory is None:
            raise ValueError("Supply the local benchmark annotation directory with --annotations (see README.md).")
        self.dataset = dataset
        self.supplement = {}
        self.vidor = None
        if dataset == "hc-v1":
            self.records = _by_video(directory / "hc-stvg/annos/test.json")
        elif dataset == "hc-v2":
            self.records = _by_video(directory / "hc-stvg2/annos/test.json")
            self.supplement = _by_video(directory / "hc-stvg2/annos/full.json")
        elif dataset in ("vid-decl", "vid"):
            self.qtype = "inter" if dataset == "vid" else "declar"
            prepared = directory / "vidstg/annos/test.json"
            self.records = _read(prepared) if prepared.is_file() else {}
            if not any(row["qtype"] == self.qtype for row in self.records.values()):
                # The upstream annotation IDs count captions and questions together.
                self.records = {}
                index = 0
                for video in _read(directory / "vidstg/test_annotations.json"):
                    for field, qtype in (("captions", "declar"), ("questions", "inter")):
                        for sentence in video[field]:
                            if qtype == self.qtype:
                                self.records[str(index)] = dict(qtype=qtype, sentence=sentence, video=video)
                            index += 1
                self.vidor = directory / "vidstg/validation-annotation.zip"
                self.video_paths = {}
                self.last_video = None
        else:
            raise ValueError(f"Unsupported annotation split: {dataset}")

    def lookup(self, key):
        if key in self.records:
            return self.records[key]
        if key in self.supplement:
            return self.supplement[key]
        raise ValueError(f"Missing {self.dataset} annotation {key}")

    def query(self, row):
        annotation = self.lookup(row["annotation_id"])
        if self.dataset in ("vid-decl", "vid"):
            if annotation["qtype"] != self.qtype:
                raise ValueError(f"Unexpected query type for {row['sample_id']}")
            text = annotation["sentence"]["description"]
        else:
            text = annotation.get("caption") or annotation["English"]
        # Some upstream releases retain a trailing space.
        for candidate in (text, text.strip()):
            if "rewrite_parts" in row:
                if query_digest(candidate) != row["source_query_digest"]:
                    continue
                candidate = "".join(
                    part if isinstance(part, str) else candidate[part[0]:part[1]]
                    for part in row["rewrite_parts"]
                )
            if query_digest(candidate) == row["query_digest"]:
                return candidate
        raise ValueError(f"Query edition differs for {row['sample_id']}. See README.md.")

    def vidor_boxes(self, video, target_id, start, end):
        vid = video["vid"]
        if vid != self.last_video:
            with ZipFile(self.vidor) as archive:
                if not self.video_paths:
                    self.video_paths = {Path(n).stem: n for n in archive.namelist() if n.endswith(".json")}
                with archive.open(self.video_paths[vid]) as stream:
                    trajectories = json.load(stream)["trajectories"]
            self.tracks = {}
            for frame, objects in enumerate(trajectories):
                for obj in objects:
                    self.tracks.setdefault(obj["tid"], {})[frame] = obj["bbox"]
            self.last_video = vid
        track = self.tracks[target_id]
        previous = track.get(start)
        if previous is None:
            previous = track[min(track, key=lambda frame: abs(frame - start))]
        boxes = []
        for frame in range(start, end + 1):
            previous = track.get(frame, previous)
            boxes.append([previous[k] for k in ("xmin", "ymin", "xmax", "ymax")])
        return boxes

    def ground_truth(self, ref):
        key = ref["annotation_id"]
        annotation = self.lookup(key)
        seconds = None
        if self.dataset in ("vid-decl", "vid"):
            if annotation["qtype"] != self.qtype:
                raise ValueError(f"Unexpected query type for {key}")
            if self.vidor is not None:
                video = annotation["video"]
                gt, used = video["temporal_gt"], video["used_segment"]
                span = [max(gt["begin_fid"], used["begin_fid"]), min(gt["end_fid"], used["end_fid"])]
                boxes = self.vidor_boxes(video, annotation["sentence"]["target_id"], *span)
            else:
                offset = int(annotation["used_segment"]["begin_fid"])
                span = [offset + int(annotation["temp_gt"][k]) for k in ("begin_fid", "end_fid")]
                boxes = [[b[k] for k in ("xmin", "ymin", "xmax", "ymax")] for b in annotation["target_bboxs"]]
        else:
            start = int(annotation["st_frame"]) - 1
            boxes = [[x, y, x + width, y + height] for x, y, width, height in annotation["bbox"]]
            span = [start, start + len(boxes) - 1]
            if self.dataset == "hc-v1":
                seconds = [annotation["st_time"], annotation["ed_time"]]
            else:
                h, w = annotation["img_size"][:2]
                w, h = annotation.get("width", w), annotation.get("height", h)
                clip_origin = "tubes" in ref and key not in self.records
                boxes = [[max(0, x) if clip_origin else x, max(0, y) if clip_origin else y,
                          min(w, x2), min(h, y2)] for x, y, x2, y2 in boxes]
        if len(boxes) != span[1] - span[0] + 1 or reference_digest(span, boxes, seconds) != ref["annotation_digest"]:
            raise ValueError(f"Ground-truth edition or frame coordinates differ for {ref['sample_id']}. See README.md.")
        return span, boxes, seconds
