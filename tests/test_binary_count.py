"""The triangle count of a binary STL header is untrusted input.

``np.fromfile`` reserves room for the count it is given before it reads a
byte, so a header that claims more triangles than the file holds must not
decide how much memory is requested. The hostile files below are 84 bytes
long and claim ten million triangles, which is 477 MB of records.
"""

import contextlib
import io
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import threading
import tracemalloc
from collections.abc import Callable
from typing import IO, Any

import pytest
from stl.stl import COUNT_SIZE, HEADER_SIZE, BaseStl

from stl import Mode, mesh

TESTS_PATH: pathlib.Path = pathlib.Path(__file__).parent
ROOT_PATH: pathlib.Path = TESTS_PATH.parent
RECORD_SIZE: int = mesh.Mesh.dtype.itemsize
DATA_OFFSET: int = HEADER_SIZE + COUNT_SIZE
#: Ten million triangles are 477 MB of records.
HOSTILE_COUNT: int = 10_000_000
#: A load of an 84 byte file has no reason to come anywhere near this.
ALLOCATION_LIMIT: int = 50 * 2**20


def _binary_stl(count: int, records: int = 0, tail: bytes = b'') -> bytes:
    """Build a binary STL whose header claims ``count`` triangles."""
    header: bytes = b'numpy-stl count test'.ljust(HEADER_SIZE, b'\x00')
    record: bytes = bytes(range(RECORD_SIZE))
    return header + struct.pack('<I', count) + record * records + tail


def _peak_allocation(function: Callable[[], object]) -> int:
    """Run ``function`` and return the peak of traced allocations in bytes.

    A hostile file is allowed to fail with the errors the loaders raise
    for short input. What it may not do is reserve memory by its header.
    """
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        with contextlib.suppress(OSError, ValueError):
            function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def _pipe(data: bytes, buffering: int) -> IO[bytes]:
    """Return the read end of a pipe that delivers ``data``."""
    read_fd, write_fd = os.pipe()

    def feed() -> None:
        with os.fdopen(write_fd, 'wb') as fh:
            fh.write(data)

    threading.Thread(target=feed, daemon=True).start()
    return os.fdopen(read_fd, 'rb', buffering=buffering)


class _NoSeekFile(io.FileIO):
    """A real file whose handle refuses to seek."""

    def seek(self, *args: Any) -> int:
        raise io.UnsupportedOperation('seek')


class _NoTellFile(io.FileIO):
    """A real file whose handle refuses to report its position."""

    def tell(self) -> int:
        raise io.UnsupportedOperation('tell')


@pytest.fixture
def hostile_file(tmp_path: pathlib.Path) -> str:
    path: pathlib.Path = tmp_path / 'hostile.stl'
    path.write_bytes(_binary_stl(HOSTILE_COUNT))
    return str(path)


def _load_path(path: str) -> object:
    return mesh.Mesh.from_file(path)


def _load_path_binary(path: str) -> object:
    return mesh.Mesh.from_file(path, mode=Mode.BINARY)


def _load_handle(path: str) -> object:
    with open(path, 'rb') as fh:
        return mesh.Mesh.from_file(path, fh=fh)


def _load_unbuffered_handle(path: str) -> object:
    with open(path, 'rb', buffering=0) as fh:
        return mesh.Mesh.from_file(path, fh=fh)


def _load_text_handle(path: str) -> object:
    with open(path, 'r+', encoding='latin-1') as fh:
        return mesh.Mesh.from_file(path, fh=fh)


def _load_spooled(path: str) -> object:
    with tempfile.SpooledTemporaryFile() as fh:
        fh.write(pathlib.Path(path).read_bytes())
        fh.seek(0)
        return mesh.Mesh.from_file(path, fh=fh)


def _load_classmethod(path: str) -> object:
    with open(path, 'rb') as fh:
        return BaseStl.load(fh)


def _load_multi_file(path: str) -> object:
    return list(mesh.Mesh.from_multi_file(path))


def _load_files(path: str) -> object:
    return mesh.Mesh.from_files([path])


def _load_no_seek(path: str) -> object:
    with _NoSeekFile(path, 'rb') as fh:
        return BaseStl.load(fh)


def _load_no_tell(path: str) -> object:
    with _NoTellFile(path, 'rb') as fh:
        return BaseStl.load(fh)


@pytest.mark.parametrize(
    'load',
    [
        _load_path,
        _load_path_binary,
        _load_handle,
        _load_unbuffered_handle,
        _load_text_handle,
        _load_spooled,
        _load_classmethod,
        _load_multi_file,
        _load_files,
        _load_no_seek,
        _load_no_tell,
    ],
)
def test_header_count_does_not_size_the_allocation_for_a_file(
    hostile_file: str, load: Callable[[str], object]
) -> None:
    peak: int = _peak_allocation(lambda: load(hostile_file))
    assert peak < ALLOCATION_LIMIT


def test_hostile_file_loads_the_triangles_that_are_there(
    hostile_file: str,
) -> None:
    # A file that is shorter than its header says has always loaded the
    # records it does hold. That stays.
    loaded: mesh.Mesh = mesh.Mesh.from_file(hostile_file)
    assert len(loaded.data) == 0


@pytest.mark.parametrize('buffering', [-1, 0])
def test_header_count_does_not_size_the_allocation_for_a_pipe(
    buffering: int,
) -> None:
    raw: bytes = _binary_stl(HOSTILE_COUNT)

    # from_file() buffers a stream that cannot seek and reads it from
    # memory, where the count is checked against the bytes that arrived.
    with _pipe(raw, buffering) as fh:
        peak: int = _peak_allocation(
            lambda: mesh.Mesh.from_file('pipe.stl', fh=fh)
        )
    assert peak < ALLOCATION_LIMIT

    # load() hands the pipe to numpy, which refuses it before it
    # allocates.
    with _pipe(raw, buffering) as fh:
        peak = _peak_allocation(lambda: BaseStl.load(fh))
    assert peak < ALLOCATION_LIMIT


def test_header_count_beyond_the_buffer_still_raises_for_bytes_io() -> None:
    raw: bytes = _binary_stl(HOSTILE_COUNT, records=2)

    def load() -> None:
        with pytest.raises(ValueError, match='buffer is smaller'):
            mesh.Mesh.from_file('memory.stl', fh=io.BytesIO(raw))

    assert _peak_allocation(load) < ALLOCATION_LIMIT


_OPTIMISED_SCRIPT: str = """
import sys
import tracemalloc

import stl.stl
from stl import mesh

# Put the count above the documented maximum. That check is an assert,
# so it is gone in this interpreter.
stl.stl.MAX_COUNT = 1000
assert not __debug__
tracemalloc.start()
loaded = mesh.Mesh.from_file(sys.argv[1])
print(len(loaded.data), tracemalloc.get_traced_memory()[1])
"""


def test_header_count_does_not_size_the_allocation_without_asserts(
    hostile_file: str,
) -> None:
    result: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, '-O', '-c', _OPTIMISED_SCRIPT, hostile_file],
        capture_output=True,
        text=True,
        cwd=ROOT_PATH,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    records, peak = (int(value) for value in result.stdout.split())
    assert records == 0
    assert peak < ALLOCATION_LIMIT


def _is_binary_stl(raw: bytes) -> bool:
    """Tell whether the header count accounts for the size of the file."""
    if len(raw) < DATA_OFFSET:
        return False
    (count,) = struct.unpack_from('<I', raw, HEADER_SIZE)
    return len(raw) == DATA_OFFSET + count * RECORD_SIZE


def _binary_fixtures() -> list[pathlib.Path]:
    return sorted(
        path
        for path in TESTS_PATH.glob('stl_*/*.stl')
        if _is_binary_stl(path.read_bytes())
    )


@pytest.mark.parametrize('path', _binary_fixtures(), ids=lambda p: p.name)
def test_valid_binary_file_loads_the_bytes_of_the_file(
    path: pathlib.Path,
) -> None:
    raw: bytes = path.read_bytes()
    (count,) = struct.unpack_from('<I', raw, HEADER_SIZE)
    assert count > 0

    with open(path, 'rb') as fh:
        name, data = BaseStl.load(fh, mode=Mode.BINARY)
        position: int = fh.tell()

    assert name == raw[:HEADER_SIZE].strip()
    assert data.dtype == mesh.Mesh.dtype
    assert data.shape == (count,)
    assert data.flags.owndata
    assert data.flags.writeable
    end: int = DATA_OFFSET + count * RECORD_SIZE
    assert data.tobytes() == raw[DATA_OFFSET:end]
    assert position == end


def test_header_count_below_the_records_present(
    tmp_path: pathlib.Path,
) -> None:
    raw: bytes = _binary_stl(2, records=5)
    path: pathlib.Path = tmp_path / 'long.stl'
    path.write_bytes(raw)

    with open(path, 'rb') as fh:
        _, data = BaseStl.load(fh, mode=Mode.BINARY)
        position: int = fh.tell()

    # The header decides where the triangles end, never where they
    # could have ended.
    assert data.tobytes() == raw[DATA_OFFSET : DATA_OFFSET + 2 * RECORD_SIZE]
    assert position == DATA_OFFSET + 2 * RECORD_SIZE


@pytest.mark.parametrize('tail', [b'', b'\x01' * 20])
def test_truncated_binary_file_loads_the_whole_records(
    tmp_path: pathlib.Path, tail: bytes
) -> None:
    raw: bytes = _binary_stl(5, records=2, tail=tail)
    path: pathlib.Path = tmp_path / 'truncated.stl'
    path.write_bytes(raw)

    with open(path, 'rb') as fh:
        _, data = BaseStl.load(fh, mode=Mode.BINARY)
        position: int = fh.tell()

    assert data.shape == (2,)
    assert data.tobytes() == raw[DATA_OFFSET : DATA_OFFSET + 2 * RECORD_SIZE]
    # The read runs into the end of the file, half a record included,
    # so from_multi_file() finds nothing left to parse.
    assert position == len(raw)
    assert len(list(mesh.Mesh.from_multi_file(str(path)))) == 1

    # In memory the same file is refused, as it was before.
    with pytest.raises(ValueError, match='buffer is smaller'):
        mesh.Mesh.from_file('truncated.stl', fh=io.BytesIO(raw))
