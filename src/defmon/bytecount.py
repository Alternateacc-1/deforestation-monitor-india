"""Count the bytes GDAL downloads over HTTP, from its debug log (one "VSICURL: Downloading a-b" line per range).

counter = bytecount.start()
with rasterio.Env(CPL_DEBUG=True):
    ...  # reads
print(counter.bytes, counter.requests)
"""

import logging
import re


class ByteCounter(logging.Handler):
    def __init__(self):
        super().__init__()
        self.bytes = 0
        self.requests = 0

    def emit(self, record):
        for a, b in re.findall(r"VSICURL: Downloading (\d+)-(\d+)", record.getMessage()):
            self.bytes += int(b) - int(a) + 1
            self.requests += 1


def start() -> ByteCounter:
    """Attach a counter to rasterio's logger (rasterio passes GDAL debug lines to Python logging)."""
    counter = ByteCounter()
    log = logging.getLogger("rasterio")
    log.setLevel(logging.DEBUG)
    log.addHandler(counter)
    return counter
