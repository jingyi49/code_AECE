"""Lossless AF3 SQLite payload codecs with legacy torch.save support."""

import io
from functools import lru_cache
import struct

import torch


TENSOR_MAGIC = b"AF3FP16\x01"
SAMPLE_MAGIC = b"AF3SAMP\x01"
TENSOR_HEADER = struct.Struct("<8sII")
SAMPLE_HEADER = struct.Struct("<8sI")


@lru_cache(maxsize=1)
def compression_module():
    try:
        import zstandard
    except ModuleNotFoundError as error:
        raise RuntimeError("Compressed AF3 features require the Python zstandard package") from error
    return zstandard


def pack_dense(value):
    with io.BytesIO() as stream:
        torch.save(value, stream)
        return stream.getvalue()


def unpack_dense(blob):
    return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)


def pack_tensor(tensor):
    if tensor.dtype != torch.float16 or tensor.ndim != 2 or tensor.numel() == 0:
        raise ValueError("Expected a nonempty 2D float16 AF3 feature tensor")
    zstd = compression_module()
    # Group the two byte positions before compression without converting any
    # floating-point values. This preserves signed zeros and NaN bit patterns.
    byte_pairs = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().reshape(-1, 2)
    planes = byte_pairs.T.copy(order="C")
    frame = zstd.ZstdCompressor(level=1).compress(planes)
    return TENSOR_HEADER.pack(TENSOR_MAGIC, *tensor.shape) + frame


def unpack_tensor(blob):
    if not blob.startswith(TENSOR_MAGIC):
        return unpack_dense(blob)
    if len(blob) <= TENSOR_HEADER.size:
        raise ValueError("Truncated AF3 tensor payload")
    _, rows, width = TENSOR_HEADER.unpack_from(blob)
    zstd = compression_module()
    frame = memoryview(blob)[TENSOR_HEADER.size:]
    size = 2 * rows * width
    if not size or zstd.frame_content_size(frame) != size:
        raise ValueError("Compressed AF3 tensor length does not match its shape")
    data = zstd.ZstdDecompressor().decompress(frame, allow_extra_data=False)
    planes = torch.frombuffer(bytearray(data), dtype=torch.uint8).numpy().reshape(2, -1)
    byte_pairs = planes.T.copy(order="C")
    return torch.from_numpy(byte_pairs).view(torch.float16).reshape(rows, width)


def pack_sample(sample, *, compress=False):
    if not compress:
        return pack_dense(sample)
    metadata = pack_dense({key: value for key, value in sample.items() if key != "prompt_h"})
    # Keep the compressed bytes outside the torch.save pickle to preserve the
    # size reduction and allow statistics scans to skip prompt decompression.
    return SAMPLE_HEADER.pack(SAMPLE_MAGIC, len(metadata)) + metadata + pack_tensor(sample["prompt_h"])


def unpack_sample(blob, *, include_prompt=True):
    if not blob.startswith(SAMPLE_MAGIC):
        sample = unpack_dense(blob)
        if not include_prompt:
            sample.pop("prompt_h", None)
        return sample
    if len(blob) <= SAMPLE_HEADER.size:
        raise ValueError("Truncated AF3 sample payload")
    _, metadata_len = SAMPLE_HEADER.unpack_from(blob)
    prompt_offset = SAMPLE_HEADER.size + metadata_len
    if not metadata_len or prompt_offset >= len(blob):
        raise ValueError("Invalid AF3 sample metadata length")
    sample = unpack_dense(memoryview(blob)[SAMPLE_HEADER.size:prompt_offset])
    if include_prompt:
        sample["prompt_h"] = unpack_tensor(blob[prompt_offset:])
    return sample
