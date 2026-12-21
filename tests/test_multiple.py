import zipfile

import pytest

from stl import mesh

_STL_FILE = b"""
solid test.stl
facet normal -0.014565 0.073223 -0.002897
  outer loop
    vertex 0.399344 0.461940 1.044090
    vertex 0.500000 0.500000 1.500000
    vertex 0.576120 0.500000 1.117320
  endloop
endfacet
endsolid test.stl
"""


def test_single_stl(tmpdir, speedups):
    tmp_file = tmpdir / 'tmp.stl'
    with tmp_file.open('wb+') as fh:
        fh.write(_STL_FILE)
        fh.seek(0)
        for m in mesh.Mesh.from_multi_file(
            str(tmp_file), fh=fh, speedups=speedups
        ):
            pass


def test_multiple_stl(tmpdir, speedups):
    tmp_file = tmpdir / 'tmp.stl'
    with tmp_file.open('wb+') as fh:
        for _ in range(10):
            fh.write(_STL_FILE)
        fh.seek(0)
        i = 0
        for i, m in enumerate(
            mesh.Mesh.from_multi_file(str(tmp_file), fh=fh, speedups=speedups)
        ):
            assert m.name == b'test.stl'

        assert i == 9


def test_single_stl_file(tmpdir, speedups):
    tmp_file = tmpdir / 'tmp.stl'
    with tmp_file.open('wb+') as fh:
        fh.write(_STL_FILE)
        fh.seek(0)
        for m in mesh.Mesh.from_multi_file(str(tmp_file), speedups=speedups):
            pass


def test_multiple_stl_file(tmpdir, speedups):
    tmp_file = tmpdir / 'tmp.stl'
    with tmp_file.open('wb+') as fh:
        for _ in range(10):
            fh.write(_STL_FILE)

        fh.seek(0)
        i = -1
        for i, m in enumerate(
            mesh.Mesh.from_multi_file(str(tmp_file), speedups=speedups)
        ):
            assert m.name == b'test.stl'

        assert i == 9


def test_multiple_stl_blank_line_between_solids(tmpdir, speedups):
    # A blank line between two solids must still yield both of them.
    tmp_file = tmpdir / 'tmp.stl'
    with tmp_file.open('wb+') as fh:
        fh.write(_STL_FILE + b'\n' + _STL_FILE)
        fh.seek(0)
        meshes = list(
            mesh.Mesh.from_multi_file(str(tmp_file), fh=fh, speedups=speedups)
        )

    assert len(meshes) == 2
    assert all(len(m.data) == 1 for m in meshes)


def test_multiple_stl_empty_file(tmpdir, speedups):
    # An empty file holds no solids.
    tmp_file = tmpdir / 'empty.stl'
    tmp_file.write_binary(b'')

    assert (
        list(mesh.Mesh.from_multi_file(str(tmp_file), speedups=speedups)) == []
    )


def test_multiple_stl_files(tmpdir, speedups):
    tmp_file = tmpdir / 'tmp.stl'
    with tmp_file.open('wb+') as fh:
        fh.write(_STL_FILE)
        fh.seek(0)

        filenames = [str(tmp_file)] * 10

        m = mesh.Mesh.from_files(filenames, speedups=speedups)
        assert m.data.size == 10


@pytest.mark.parametrize('trailing', [b'\n', b'   \n', b'\r\n'])
def test_multiple_stl_trailing_whitespace(tmpdir, speedups, trailing):
    # Blank lines after the last endsolid are not another solid; reading
    # them used to raise RuntimeError instead of ending the iteration.
    tmp_file = tmpdir / 'tmp.stl'
    with tmp_file.open('wb+') as fh:
        fh.write(_STL_FILE + trailing)
        fh.seek(0)
        meshes = list(
            mesh.Mesh.from_multi_file(str(tmp_file), fh=fh, speedups=speedups)
        )

    assert len(meshes) == 1
    assert len(meshes[0].data) == 1


def test_3mf_file(three_mf_path):
    for m in mesh.Mesh.from_3mf_file(three_mf_path / 'Moon.3mf'):
        print(m)


def test_3mf_missing_file(three_mf_path):
    with pytest.raises(FileNotFoundError):
        for m in mesh.Mesh.from_3mf_file(three_mf_path / 'some_file.3mf'):
            print(m)


def test_3mf_wrong_file(ascii_file):
    with pytest.raises(zipfile.BadZipfile):
        for m in mesh.Mesh.from_3mf_file(ascii_file):
            print(m)
