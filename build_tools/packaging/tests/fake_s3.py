# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""In-memory S3 and wheel builders shared by the wheel promotion tests."""

import hashlib
import io
import threading
import zipfile
from pathlib import Path

from botocore.exceptions import ClientError


def client_error(code: str, operation: str) -> ClientError:
    status = int(code) if code.isdigit() else 412
    return ClientError(
        {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
        operation,
    )


class FakeBody:
    def __init__(self, data: bytes):
        self._data = data

    def iter_chunks(self, chunk_size):
        for start in range(0, len(self._data), chunk_size):
            yield self._data[start : start + chunk_size]


class FakeS3:
    """Objects keyed by (bucket, key); uploads are applied immediately and recorded in `uploads`."""

    def __init__(self, versioning="Enabled", missing_buckets=()):
        self.objects: dict[tuple[str, str], dict] = {}
        self.versioning = versioning
        self.missing_buckets = set(missing_buckets)
        self.uploads: list[tuple[str, str]] = []
        # Buckets that were listed, in order, so tests can tell what was (not) read.
        self.listed: list[str] = []
        # Called with (bucket, key, data) instead of storing, to simulate a broken upload.
        self.corrupt_upload = None
        # Simulates a copy path that loses the user metadata.
        self.drop_metadata = False
        self._lock = threading.Lock()
        self._versions = 0

    def put(self, bucket: str, key: str, data: bytes, metadata=None) -> str:
        etag = '"' + hashlib.md5(data, usedforsecurity=False).hexdigest() + '"'
        with self._lock:
            self._versions += 1
            self.objects[(bucket, key)] = {
                "data": data,
                "ETag": etag,
                "Metadata": dict(metadata or {}),
                "VersionId": f"v{self._versions}",
            }
        return etag

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        client = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                client.listed.append(Bucket)
                items = [
                    {"Key": k, "Size": len(o["data"]), "ETag": o["ETag"]}
                    for (b, k), o in sorted(client.objects.items())
                    if b == Bucket and k.startswith(Prefix)
                ]
                # Two pages so callers must not stop at the first one.
                yield {"Contents": items[:1]}
                yield {"Contents": items[1:]}
                yield {}

        return Paginator()

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise client_error("404", "HeadObject")
        stored = self.objects[(Bucket, Key)]
        return {
            "ContentLength": len(stored["data"]),
            "ETag": stored["ETag"],
            "Metadata": dict(stored["Metadata"]),
            "VersionId": stored["VersionId"],
        }

    def get_object(self, Bucket, Key, IfMatch=None):
        if (Bucket, Key) not in self.objects:
            raise client_error("NoSuchKey", "GetObject")
        stored = self.objects[(Bucket, Key)]
        if IfMatch is not None and IfMatch != stored["ETag"]:
            raise client_error("PreconditionFailed", "GetObject")
        return {"Body": FakeBody(stored["data"])}

    def upload_file(self, Filename, Bucket, Key, ExtraArgs=None, Config=None):
        data = Path(Filename).read_bytes()
        self.uploads.append((Bucket, Key))
        if self.corrupt_upload is not None:
            data = self.corrupt_upload(Bucket, Key, data)
        metadata = None if self.drop_metadata else (ExtraArgs or {}).get("Metadata")
        self.put(Bucket, Key, data, metadata)

    def head_bucket(self, Bucket):
        if Bucket in self.missing_buckets:
            raise client_error("404", "HeadBucket")

    def get_bucket_versioning(self, Bucket):
        return {"Status": self.versioning} if self.versioning else {}


class FakeSession:
    """Stands in for boto3.Session with one shared fake S3 client."""

    def __init__(self, s3: FakeS3):
        self._s3 = s3

    def client(self, name, config=None):
        if name == "sts":
            return _FakeSts()
        assert name == "s3"
        return self._s3


class _FakeSts:
    def get_caller_identity(self):
        return {
            "Arn": "arn:aws:sts::123456789012:assumed-role/ExampleRole/example-session"
        }


def build_wheel(
    name: str,
    version: str,
    tag: str = "py3-none-linux_x86_64",
    files: dict[str, str] | None = None,
    metadata_extra: str = "",
) -> tuple[str, bytes]:
    """Returns (filename, bytes) of a minimal wheel with the given extra files, e.g. {"pkg/_dist_info.py": "VERSION = ..."}."""
    # Local versions (torch-2.10.0+rocm10.0.0rc4) keep their dist-info directory name as is.
    dist_info = f"{name}-{version}.dist-info"
    contents = {
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
            f"Summary: ROCm {version}\n{metadata_extra}"
        ),
        f"{dist_info}/WHEEL": (
            "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\n"
            f"Tag: {tag}\n"
        ),
        f"{dist_info}/RECORD": "",
        **(files or {}),
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as wheel:
        for path, text in contents.items():
            wheel.writestr(path, text)
    return f"{name}-{version}-{tag}.whl", buffer.getvalue()


def read_wheel_file(data: bytes, suffix: str) -> str:
    """Text of the one file in the wheel whose path ends with suffix."""
    with zipfile.ZipFile(io.BytesIO(data)) as wheel:
        (path,) = [p for p in wheel.namelist() if p.endswith(suffix)]
        return wheel.read(path).decode()
