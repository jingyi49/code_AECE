"""Read AudioMCQ recordings directly from the downloaded source archives."""

from __future__ import annotations

import ctypes
import ctypes.util
from functools import lru_cache
import io
import math
import os
from pathlib import Path
import stat
import tarfile


@lru_cache(maxsize=1)
def _libarchive():
    library = ctypes.util.find_library("archive")
    if not library:
        raise RuntimeError("Reading Clotho's 7z archives requires the system libarchive library")
    archive = ctypes.CDLL(library)
    pointer = ctypes.c_void_p
    signatures = {
        "archive_read_new": (pointer, []),
        "archive_read_support_format_7zip": (ctypes.c_int, [pointer]),
        "archive_read_open_filename": (ctypes.c_int, [pointer, ctypes.c_char_p, ctypes.c_size_t]),
        "archive_read_next_header": (ctypes.c_int, [pointer, ctypes.POINTER(pointer)]),
        "archive_read_data": (ctypes.c_ssize_t, [pointer, pointer, ctypes.c_size_t]),
        "archive_entry_pathname_utf8": (ctypes.c_char_p, [pointer]),
        "archive_entry_filetype": (ctypes.c_int, [pointer]),
        "archive_entry_size": (ctypes.c_int64, [pointer]),
        "archive_error_string": (ctypes.c_char_p, [pointer]),
        "archive_read_free": (ctypes.c_int, [pointer]),
    }
    for name, (result_type, arguments) in signatures.items():
        function = getattr(archive, name)
        function.restype = result_type
        function.argtypes = arguments
    return archive


class SevenZipReader:
    """Read forward in archive order so solid 7z blocks are decoded once."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lib = _libarchive()
        self.handle = None
        self._open()

    def _error(self):
        detail = self.lib.archive_error_string(self.handle)
        return OSError(f"{self.path}: {detail.decode(errors='replace') if detail else 'archive error'}")

    def _open(self):
        self.handle = self.lib.archive_read_new()
        if not self.handle:
            raise MemoryError(f"Cannot allocate archive reader for {self.path}")
        self.position = -1
        self.member = None
        self.filetype = None
        self.size = None
        self.cached_data = None
        if (
            self.lib.archive_read_support_format_7zip(self.handle) != 0
            or self.lib.archive_read_open_filename(self.handle, os.fsencode(self.path), 1 << 20) != 0
        ):
            error = self._error()
            self.close()
            raise error

    def _advance(self):
        entry = ctypes.c_void_p()
        status = self.lib.archive_read_next_header(self.handle, ctypes.byref(entry))
        if status == 1:  # ARCHIVE_EOF
            return False
        if status != 0:
            raise self._error()
        pathname = self.lib.archive_entry_pathname_utf8(entry)
        self.member = pathname.decode("utf-8") if pathname else ""
        self.filetype = self.lib.archive_entry_filetype(entry)
        self.size = self.lib.archive_entry_size(entry)
        self.position += 1
        self.cached_data = None
        return True

    def members(self):
        while self._advance():
            if self.filetype == stat.S_IFREG and self.member and self.size > 0:
                yield self.position, self.member

    def read(self, position: int, member: str):
        if position < 0:
            raise ValueError(f"Invalid archive member position {position}")
        if position < self.position:
            self.close()
            self._open()
        while self.position < position:
            if not self._advance():
                raise KeyError(f"{self.path} has no member {position} ({member})")
        if self.member != member or self.filetype != stat.S_IFREG:
            raise ValueError(f"Archive member at {position} differs from the manifest: {self.member!r}")
        if self.cached_data is None:
            buffer = ctypes.create_string_buffer(1 << 20)
            data = io.BytesIO()
            while True:
                size = self.lib.archive_read_data(self.handle, buffer, len(buffer))
                if size == 0:
                    break
                if size < 0:
                    raise self._error()
                data.write(memoryview(buffer).cast("B")[:size])
            if data.tell() != self.size:
                raise OSError(f"Short read from {self.path}:{member}")
            self.cached_data = data.getvalue()
        return self.cached_data

    def close(self):
        if self.handle is not None:
            self.lib.archive_read_free(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class AudioReader:
    """Load the mono waveform referenced by an AudioMCQ manifest row."""

    def __init__(self):
        self.archive = None
        self.parquet = None
        self.parquet_path = None
        self.parquet_group = None
        self.parquet_audio = None
        self.tar = None
        self.tar_path = None
        self.cached_ref = None
        self.cached_audio = None

    def _read(self, ref):
        path = Path(ref["path"])
        if ref["kind"] == "7z":
            if self.archive is None or self.archive.path != path:
                if self.archive is not None:
                    self.archive.close()
                self.archive = SevenZipReader(path)
            return self.archive.read(ref["position"], ref["member"])
        if ref["kind"] == "parquet":
            import pyarrow.parquet as pq

            if self.parquet_path != path:
                self.parquet = pq.ParquetFile(path)
                self.parquet_path = path
                self.parquet_group = None
            if self.parquet_group != ref["row_group"]:
                self.parquet_audio = None
                self.parquet_audio = self.parquet.read_row_group(
                    ref["row_group"], columns=["audio.bytes"]
                ).column("audio")
                self.parquet_group = ref["row_group"]
            data = self.parquet_audio[ref["row"]]["bytes"].as_py()
            if not data:
                raise OSError(f"No embedded audio for {path} {ref['row_group']}:{ref['row']}")
            return data
        if ref["kind"] == "file":
            return path.read_bytes()
        if ref["kind"] == "tar":
            if self.tar_path != path:
                if self.tar is not None:
                    self.tar.close()
                self.tar = tarfile.open(path, "r:")
                self.tar_path = path
            with self.tar.extractfile(ref["member"]) as audio:
                return audio.read()
        raise ValueError(f"Unknown audio reference kind: {ref['kind']!r}")

    def load(self, row, target_sr=16000):
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly

        ref = row.get("audio_ref", row)
        if (ref, target_sr) != self.cached_ref:
            waveform, sample_rate = sf.read(io.BytesIO(self._read(ref)), dtype="float32", always_2d=True)
            waveform = waveform.mean(axis=1)
            if target_sr and sample_rate != target_sr:
                factor = math.gcd(sample_rate, target_sr)
                waveform = resample_poly(waveform, target_sr // factor, sample_rate // factor)
                sample_rate = target_sr
            if not len(waveform) or not np.isfinite(waveform).all():
                raise ValueError(f"Empty or nonfinite waveform at {ref}")
            self.cached_ref = (ref, target_sr)
            self.cached_audio = (waveform.astype(np.float32, copy=False), sample_rate)
        return self.cached_audio

    def close(self):
        if self.archive is not None:
            self.archive.close()
            self.archive = None
        self.parquet = self.parquet_path = self.parquet_group = self.parquet_audio = None
        if self.tar is not None:
            self.tar.close()
            self.tar = self.tar_path = None
        self.cached_ref = self.cached_audio = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
