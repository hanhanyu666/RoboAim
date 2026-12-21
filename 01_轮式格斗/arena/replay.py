"""Write match frames to disk as they are produced."""

import gzip
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryFile


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


class ReplayFrames:
    def __enter__(self):
        self.file = TemporaryFile()
        return self

    def __exit__(self, *_):
        self.file.close()

    def append(self, frame):
        data = encode(frame)
        if self.file.tell():
            self.file.write(b",")
        self.file.write(data)

    def clear(self):
        self.file.seek(0)
        self.file.truncate()

    def write(self, destination):
        destination.write(b"[")
        self.file.seek(0)
        copyfileobj(self.file, destination, length=64 * 1024)
        destination.write(b"]")


def write_record(destination, record):
    if not isinstance(record, dict) or not isinstance(record.get("frames"), ReplayFrames):
        destination.write(encode(record))
        return
    destination.write(b"{")
    for index, (key, value) in enumerate(record.items()):
        if index:
            destination.write(b",")
        destination.write(encode(key) + b":")
        if isinstance(value, ReplayFrames):
            value.write(destination)
        else:
            destination.write(encode(value))
    destination.write(b"}")


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as output:
            pending = Path(output.name)
            if path.suffix == ".gz":
                with gzip.GzipFile(filename="", mode="wb", fileobj=output, compresslevel=4, mtime=0) as compressed:
                    write_record(compressed, record)
            else:
                write_record(output, record)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
