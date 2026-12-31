"""File error reporting and atomic replacement shared by image and cache I/O."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile
import zlib


@contextmanager
def file_errors(path):
    from nibabel.spatialimages import HeaderDataError
    from nibabel.wrapstruct import WrapStructError
    from nibabel.filebasedimages import ImageFileError

    errors = (
        HeaderDataError,
        WrapStructError,
        ImageFileError,
        EOFError,
        zlib.error,
        KeyError,
        BadZipFile,
        ValueError,
    )
    try:
        from isal.igzip_lib import IsalError
    except ModuleNotFoundError:
        pass
    else:
        errors += (IsalError,)
    try:
        yield
    except errors as exc:
        raise ValueError(f"{path}: {exc}") from exc


@contextmanager
def atomic_write(path):
    path = Path(path)
    with file_errors(path):
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                yield stream
                stream.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
