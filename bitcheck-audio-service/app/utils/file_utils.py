import hashlib
import uuid
from pathlib import Path


def sanitize_filename(filename: str) -> str:
    """Return the base name only, stripping any path components."""
    base = Path(filename).name
    if not base or base in (".", ".."):
        return "unnamed"
    return base


def generate_safe_stem() -> str:
    """Generate a UUID4-based filename stem."""
    return uuid.uuid4().hex


def compute_sha256(filepath: Path) -> str:
    """Compute the SHA256 hex digest of a file."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


def get_extension(filename: str) -> str:
    """Return lowercased extension with dot, e.g. '.mp3'."""
    return Path(filename).suffix.lower()
