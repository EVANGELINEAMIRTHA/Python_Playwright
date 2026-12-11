import os
import tempfile
from pathlib import Path
from uuid import uuid4


def write_versioned(
    path: Path, data: bytes, *, replace: bool, history_directory: str
) -> None:
    fd, name = tempfile.mkstemp(prefix=".version-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        if replace:
            history = path.parent / history_directory
            history.mkdir(exist_ok=True)
            os.link(path, history / f"{path.stem}_{uuid4().hex}{path.suffix}")
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
