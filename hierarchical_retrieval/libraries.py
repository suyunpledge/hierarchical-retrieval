"""Map logical memory library names to independent stores under the host's data root."""

import re
from pathlib import Path


def library_root(storage_root, library=None):
    root = Path(storage_root).expanduser().resolve()
    if library is None or library == "default":
        return root
    if not isinstance(library, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", library):
        raise ValueError(
            "Library names must be 1–64 lowercase ASCII letters, digits, underscores or hyphens."
        )
    # The prefix also avoids reserved device names on Windows.
    return root / "libraries" / ("lib-" + library)
