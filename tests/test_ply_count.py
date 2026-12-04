"""The element counts and list lengths of a PLY file are untrusted input.

A header of a few lines can claim any number of vertices, and a face can
claim any number of indices. Neither may decide how much memory the reader
asks for before the data has arrived. The hostile files below are under
250 bytes and claim 458 MB.
"""

import contextlib
import io
import pathlib
import struct
import tracemalloc
from collections.abc import Callable

import numpy as np
import pytest

from stl import mesh, ply

TESTS_PATH: pathlib.Path = pathlib.Path(__file__).parent
#: A load of a file of 250 bytes has no reason to come anywhere near this.
ALLOCATION_LIMIT: int = 50 * 2**20
VERTEX_PROPERTIES: bytes = (
    b'property float x\nproperty float y\nproperty float z\n'
)
FACE_PROPERTIES: bytes = b'property list uchar int vertex_indices\n'


def _ply(
    file_format: bytes,
    vertices: int,
    faces: int,
    body: bytes = b'',
    extra_element: bytes = b'',
    face_properties: bytes = FACE_PROPERTIES,
) -> bytes:
    return (
        b'ply\nformat '
        + file_format
        + b' 1.0\n'
        + extra_element
        + b'element vertex %d\n' % vertices
        + VERTEX_PROPERTIES
        + b'element face %d\n' % faces
        + face_properties
        + b'end_header\n'
        + body
    )


#: 40,000,000 vertices of 12 bytes are 458 MB.
HOSTILE: dict[str, tuple[bytes, str]] = {
    'ascii vertex count': (
        _ply(b'ascii', 40_000_000, 0),
        'Unexpected EOF reading vertex row 0',
    ),
    'binary vertex count': (
        _ply(b'binary_little_endian', 40_000_000, 0),
        'Unexpected EOF reading vertex data',
    ),
    'binary skipped element count': (
        _ply(
            b'binary_little_endian',
            0,
            0,
            extra_element=b'element junk 60000000\nproperty double d\n',
        ),
        "Unexpected EOF skipping element 'junk'",
    ),
    'binary face list length': (
        _ply(
            b'binary_little_endian',
            0,
            1,
            body=struct.pack('<I', 120_000_000),
            face_properties=b'property list uint int vertex_indices\n',
        ),
        'Unexpected EOF reading face indices',
    ),
}


def _peak_allocation(function: Callable[[], object]) -> int:
    """Run ``function`` and return the peak of traced allocations in bytes."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        with contextlib.suppress(ValueError):
            function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('case', sorted(HOSTILE))
@pytest.mark.parametrize('source', ['file', 'memory'])
def test_header_does_not_size_the_allocation(
    tmp_path: pathlib.Path, case: str, source: str
) -> None:
    raw, message = HOSTILE[case]
    assert len(raw) < 250
    path: pathlib.Path = tmp_path / 'hostile.ply'
    path.write_bytes(raw)

    def load() -> None:
        with pytest.raises(ValueError, match=message):
            if source == 'file':
                mesh.Mesh.from_ply_file(str(path))
            else:
                mesh.Mesh.from_ply_file('memory.ply', fh=io.BytesIO(raw))

    assert _peak_allocation(load) < ALLOCATION_LIMIT


@pytest.mark.parametrize(
    'path',
    sorted(TESTS_PATH.glob('ply_*/*.ply')),
    ids=lambda path: f'{path.parent.name}/{path.name}',
)
def test_small_steps_read_the_same_mesh(
    path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected: mesh.Mesh = mesh.Mesh.from_ply_file(str(path))
    assert len(expected.data) > 0

    # With steps this small every fixture has to grow its vertex array
    # and read its blocks in several pieces.
    monkeypatch.setattr(ply, '_VERTEX_STEP', 3)
    monkeypatch.setattr(ply, '_READ_STEP', 5)
    stepped: mesh.Mesh = mesh.Mesh.from_ply_file(str(path))

    assert stepped.data.tobytes() == expected.data.tobytes()
    assert stepped.name == expected.name


def test_binary_vertex_block_larger_than_one_read_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vertices: np.ndarray = np.arange(30, dtype='<f4').reshape(10, 3)
    raw: bytes = _ply(
        b'binary_little_endian',
        10,
        1,
        body=vertices.tobytes() + struct.pack('<Biii', 3, 7, 8, 9),
    )
    monkeypatch.setattr(ply, '_READ_STEP', 7)

    loaded: mesh.Mesh = mesh.Mesh.from_ply_file('x.ply', fh=io.BytesIO(raw))

    np.testing.assert_array_equal(loaded.vectors[0], vertices[7:10])

    # One byte short of the vertex block, at the end of the last step.
    cut: bytes = raw[: raw.index(b'end_header\n') + 11 + 10 * 12 - 1]
    with pytest.raises(ValueError, match='Unexpected EOF reading vertex'):
        mesh.Mesh.from_ply_file('x.ply', fh=io.BytesIO(cut))


def test_ascii_vertex_rows_beyond_one_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows: bytes = b''.join(
        b'%d %d %d\n' % (i, i + 1, i + 2) for i in range(10)
    )
    raw: bytes = _ply(b'ascii', 10, 1, body=rows + b'3 7 8 9\n')
    monkeypatch.setattr(ply, '_VERTEX_STEP', 4)

    loaded: mesh.Mesh = mesh.Mesh.from_ply_file('x.ply', fh=io.BytesIO(raw))

    np.testing.assert_array_equal(
        loaded.vectors[0],
        np.array([[7, 8, 9], [8, 9, 10], [9, 10, 11]], dtype=np.float32),
    )

    # The last vertex row is missing: nine rows for a count of ten.
    cut: bytes = _ply(b'ascii', 10, 0, body=rows[: rows.rindex(b'9 10 11')])
    with pytest.raises(
        ValueError, match='Unexpected EOF reading vertex row 9'
    ):
        mesh.Mesh.from_ply_file('x.ply', fh=io.BytesIO(cut))


@pytest.mark.parametrize('file_format', [b'ascii', b'binary_little_endian'])
def test_count_beyond_any_file_is_an_unexpected_end(
    file_format: bytes,
) -> None:
    # 4.1.4 failed on the size itself here, with "array is too big" for
    # ASCII and OverflowError for binary.
    raw: bytes = _ply(file_format, 10**18, 0)

    with pytest.raises(ValueError, match='Unexpected EOF reading vertex'):
        mesh.Mesh.from_ply_file('x.ply', fh=io.BytesIO(raw))


@pytest.mark.parametrize('file_format', [b'ascii', b'binary_little_endian'])
def test_negative_vertex_count_fails_as_before(file_format: bytes) -> None:
    raw: bytes = _ply(file_format, -5, 0)

    with pytest.raises(ValueError):  # noqa: PT011
        mesh.Mesh.from_ply_file('x.ply', fh=io.BytesIO(raw))


@pytest.mark.parametrize(
    'count',
    [struct.pack('<f', 3.0), struct.pack('<f', 1e9), struct.pack('<f', -1.0)],
)
def test_float_list_count_is_a_type_error_whatever_its_value(
    tmp_path: pathlib.Path, count: bytes
) -> None:
    # A list count has to be an integer type. 4.1.4 raised TypeError
    # when it passed the float on to read(), and a large value must not
    # turn that into a search for the end of the file.
    raw: bytes = _ply(
        b'binary_little_endian',
        0,
        1,
        body=count + struct.pack('<iii', 0, 1, 2),
        face_properties=b'property list float int vertex_indices\n',
    )
    path: pathlib.Path = tmp_path / 'float.ply'
    path.write_bytes(raw)

    with pytest.raises(TypeError):
        mesh.Mesh.from_ply_file(str(path))
    with pytest.raises(TypeError):
        mesh.Mesh.from_ply_file('memory.ply', fh=io.BytesIO(raw))
