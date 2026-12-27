"""The checkpoint zip: unpacking, the wrapping directory, and refusing a zip that escapes its target."""
import tempfile
import zipfile
from pathlib import Path

from cs2 import checkpoint as ck


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)


def test_unpack_flattens_one_wrapping_directory():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {"checkpoint_step400/config.json": "{}",
                           "checkpoint_step400/model.safetensors": "weights"})
        out = d / "out"
        out.mkdir()
        ck._unpack(d / "a.zip", out, log=lambda *a: None)
        assert (out / "config.json").read_text() == "{}"
        assert (out / "model.safetensors").read_text() == "weights"
        assert not (out / "checkpoint_step400").exists()


def test_unpack_keeps_a_flat_zip_flat():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {"config.json": "{}", "model.safetensors": "weights"})
        out = d / "out"
        out.mkdir()
        ck._unpack(d / "a.zip", out, log=lambda *a: None)
        assert (out / "config.json").read_text() == "{}"


def test_unpack_keeps_real_subdirectories():
    # only a single common top level is stripped; a zip with two top levels is written as it is
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {"config.json": "{}", "extra/notes.txt": "hi"})
        out = d / "out"
        out.mkdir()
        ck._unpack(d / "a.zip", out, log=lambda *a: None)
        assert (out / "extra" / "notes.txt").read_text() == "hi"


def test_unpack_refuses_a_path_that_escapes_the_target():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {"../escaped.txt": "no"})
        out = d / "out"
        out.mkdir()
        try:
            ck._unpack(d / "a.zip", out, log=lambda *a: None)
        except RuntimeError as e:
            assert "unsafe path" in str(e)
        else:
            raise AssertionError("an escaping member was extracted")
        assert not (d / "escaped.txt").exists()


def test_unpack_refuses_an_empty_zip():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _zip(d / "a.zip", {})
        try:
            ck._unpack(d / "a.zip", Path(d), log=lambda *a: None)
        except RuntimeError as e:
            assert "empty" in str(e)
        else:
            raise AssertionError("an empty zip was accepted")


def test_a_checkpoint_directory_is_recognised_by_its_contents():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        assert not ck.looks_like_checkpoint(d)
        (d / "config.json").write_text("{}")
        (d / "tokenizer_config.json").write_text("{}")
        assert not ck.looks_like_checkpoint(d)
        assert "weights" in ck._what_is_missing(d)
        (d / "model-00001-of-00002.safetensors").write_text("w")
        assert ck.looks_like_checkpoint(d)
        assert ck._what_is_missing(d) == "nothing"


def test_fetch_without_a_url_says_what_to_do():
    # CHECKPOINT_URL is patched, not just passed as "": fetch falls back to the module constant, so a bare
    # url="" would start a real 6 GB download. No test in this suite may touch the network.
    was = ck.CHECKPOINT_URL
    ck.CHECKPOINT_URL = ""
    try:
        with tempfile.TemporaryDirectory() as d:
            try:
                ck.fetch(Path(d) / "nope", log=lambda *a: None)
            except RuntimeError as e:
                assert "CS2_CHECKPOINT" in str(e)
            else:
                raise AssertionError("fetch with no URL should refuse")
    finally:
        ck.CHECKPOINT_URL = was


def test_the_checkpoint_is_pinned():
    # the host may serve anything; the hash is what makes the download trustworthy. Checked offline.
    assert ck.CHECKPOINT_URL.startswith("https://")
    assert len(ck.CHECKPOINT_MD5) == 32 and int(ck.CHECKPOINT_MD5, 16) >= 0
    assert ck.CHECKPOINT_BYTES > 1_000_000_000


def test_a_checkpoint_already_unpacked_is_not_downloaded_again():
    # the guard that makes `cs2 predict` cheap on the second run: a complete directory short-circuits
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for f in ("config.json", "tokenizer_config.json", "model.safetensors"):
            (d / f).write_text("{}")
        said = []
        got = ck.fetch(d, url="https://example.invalid/never-contacted", log=said.append)
        assert got == d
        assert any("already" in m for m in said)
