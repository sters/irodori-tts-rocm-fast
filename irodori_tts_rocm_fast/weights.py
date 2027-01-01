"""Loads safetensors files fast."""

import json
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

# Bytes that a thread reads and uploads at a time.
PART = 16 << 20


def header_of(path):
    """What a safetensors file says of its tensors, and where their bytes begin."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(size)), 8 + size


def load(path, device, dtype=None):
    """The tensors of a safetensors file on the device, floats as dtype.

    Several threads read and upload them, each through one small buffer of its own: safetensors' own
    memory map is read a page at a time, and new memory for every tensor takes as long as reading it.
    """
    header, begin = header_of(path)
    tensors, parts = {}, []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        stored = DTYPES[info["dtype"]]
        tensors[name] = torch.empty(info["shape"], dtype=(stored.is_floating_point and dtype) or stored, device=device)
        start, end = info["data_offsets"]
        for at in range(start, end, PART):
            parts.append((name, stored, (at - start) // stored.itemsize, begin + at, min(PART, end - at)))

    own = threading.local()

    def copy(part):
        name, stored, first, offset, length = part
        if not hasattr(own, "buffer"):
            own.buffer = torch.empty(PART, dtype=torch.uint8, pin_memory=torch.device(device).type == "cuda")
        left = memoryview(own.buffer.numpy())[:length]
        with open(path, "rb", buffering=0) as f:
            f.seek(offset)
            while left:
                n = f.readinto(left)
                if not n:
                    raise EOFError(f"{path} ends inside {name}")
                left = left[n:]
        values = own.buffer[:length].view(stored)
        tensors[name].view(-1)[first : first + len(values)].copy_(values)

    with ThreadPoolExecutor(8) as threads:
        list(threads.map(copy, parts))
    return tensors
