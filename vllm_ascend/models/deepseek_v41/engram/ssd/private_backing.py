# SPDX-License-Identifier: Apache-2.0
"""Anonymous Linux backing for a single Engram SSD participant."""

import os


class PrivateBacking:
    """A memfd avoids the container /dev/shm mount limit for large caches."""

    name = None

    def __init__(self, size: int):
        self.size = size
        self.fd = os.memfd_create("engram-ssd", flags=os.MFD_CLOEXEC)
        try:
            # Reserve before CANN registration or MAP_POPULATE touches these pages.
            os.posix_fallocate(self.fd, 0, size)
        except BaseException:
            self.close()
            raise

    def unlink(self) -> None:
        """There is no published name to unlink."""

    def close(self) -> None:
        if self.fd >= 0:
            fd, self.fd = self.fd, -1
            os.close(fd)
