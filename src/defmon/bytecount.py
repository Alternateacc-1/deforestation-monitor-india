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


# download limits of the yearly run, in MB (1 MB = 1e6 bytes)
CAP_MB = 1300  # largest composite estimate allowed per AOI and season
STOP_FACTOR, STOP_SLACK_MB = 1.25, 20  # stop once the download passes 125% of the estimate + 20 MB


def over_limit(counted_bytes: int, expected_mb: float) -> bool:
    """True when the bytes downloaded so far pass 125% of the estimate for the same assets + 20 MB.

    The 20 MB slack is for header re-reads, so the small 1-2 MB scl step cannot stop falsely.
    """
    return counted_bytes / 1e6 > STOP_FACTOR * expected_mb + STOP_SLACK_MB
