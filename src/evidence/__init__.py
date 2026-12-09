"""Evidence parsing, media preparation, and temporal scoring."""

import os
from pathlib import Path


def get_debate_tmpdir():
    path = Path(os.environ["DEBATE_TMPDIR"]).resolve(strict=True)
    if not path.is_dir():
        raise NotADirectoryError(path)
    return str(path)
