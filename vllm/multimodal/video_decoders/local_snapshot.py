import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from mmap import ACCESS_READ, mmap
from typing import BinaryIO


@dataclass
class LocalVideoSnapshot:
    source: BinaryIO
    stack: ExitStack
    limit: int
    encoded: bytes | memoryview = field(init=False)

    def stock_bytes(self) -> bytes:
        self.source.seek(0)
        size = os.fstat(self.source.fileno()).st_size
        if size > self.limit:
            raise ValueError("Video exceeds capture byte limit")
        data = self.source.read(size)
        if len(data) != size or self.source.read(1):
            raise OSError("Video changed while reading")
        self.encoded = data
        return data

    def capture(self, module, check_caps: Callable):
        pinned = module.capture(self.source.fileno(), self.limit, check_caps)
        descriptor = pinned.open()
        self.stack.callback(os.close, descriptor)
        fields = pinned.metadata_for(descriptor)
        self.encoded = memoryview(mmap(descriptor, 0, access=ACCESS_READ))
        return f"/proc/self/fd/{descriptor}", fields
