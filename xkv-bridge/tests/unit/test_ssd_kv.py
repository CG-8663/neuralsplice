import os

import numpy as np
import pytest

from xkv import rope, ssd_kv, wire
from xkv.tensor import BF16, F8E4M3, F16, F32, Q8_0, encode, q8_0_to_mlx_affine


@pytest.fixture
def store(tmp_path):
    s = ssd_kv.BlockStore(str(tmp_path), 4 * ssd_kv.ALIGN)
    yield s
    s.close()


def test_the_file_has_no_name_and_holds_bytes_exactly(tmp_path, store):
    assert os.listdir(tmp_path) == []
    rng = np.random.default_rng(0)
    for n in (0, 1, 4095, 4096, 4 * 4096, 4 * 4096 + 1, 3 * 4 * 4096 + 17):
        blob = rng.integers(0, 256, n, dtype=np.uint8)
        rec = store.write([blob[: n // 3], blob[n // 3 :]])
        assert rec.nbytes == n and len(rec.pages) == -(-n // store.page)
        assert store.read(rec).tobytes() == blob.tobytes()


def test_freed_pages_are_reused_lowest_first(store):
    a = store.write([bytes(3 * store.page)])
    b = store.write([bytes(store.page)])
    store.free(a)
    c = store.write([b"x" * (2 * store.page)])
    assert c.pages == a.pages[:2] and store.file_pages == 4 and store.used_pages == 3
    assert store.read(b).tobytes() == bytes(store.page)


def test_a_changed_page_fails_its_crc(store):
    rec = store.write([b"kv" * 3000])
    bad = ssd_kv.aligned(store.page)
    bad[:] = 7
    os.pwrite(store.fd, bad, rec.pages[0] * store.page)  # aligned, so it also passes O_DIRECT
    with pytest.raises(ssd_kv.KVReadError, match="CRC-32"):
        store.read(rec)


def test_short_transfers_continue_and_a_stalled_one_raises(store):
    buf = ssd_kv.aligned(10)
    got = []

    def one_byte(_fd, mv, off):
        mv[0] = off
        got.append(off)
        return 1

    store._io(one_byte, buf, 100)
    assert got == list(range(100, 110)) and buf.tolist() == got
    with pytest.raises(OSError, match="stopped at byte 7"):
        store._io(lambda *_: 0, buf, 7)


def test_page_size_must_be_aligned(tmp_path):
    for bad in (0, 1000, 4096 + 512):
        with pytest.raises(ValueError):
            ssd_kv.BlockStore(str(tmp_path), bad)


def _tensors():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3, 37, 64)).astype(np.float32)
    q8 = encode(x, Q8_0)
    return [
        encode(x, F32),
        encode(x, F16, hadamard=64),
        encode(x, BF16, dim_order=rope.GGML_LLAMA_PERMUTED),
        encode(x, F8E4M3, scale=np.array([0.5, 1.0, 2.0], np.float32)),
        q8,
        q8_0_to_mlx_affine(q8),
    ]


def _same(a, b) -> bool:
    return (wire.format_of(a) == wire.format_of(b) and a.shape == b.shape and sorted(a.data) == sorted(b.data)
            and all(a.data[k].dtype == b.data[k].dtype and a.data[k].tobytes() == b.data[k].tobytes()
                    for k in a.data)
            and a.params.keys() == b.params.keys())


def test_every_encoding_comes_back_byte_for_byte(store):
    ts = _tensors()
    layers = [(ts[i], ts[-1 - i]) for i in range(len(ts))]
    spill = ssd_kv.PrefixSpill(store)
    on_disk = spill.spill(wire._Prefix(("layout",), b"ids", layers))
    assert on_disk.layout == ("layout",) and on_disk.tokens == b"ids" and len(on_disk.layers) == len(layers)
    for got, want in zip(on_disk.layers, layers, strict=True):
        assert _same(got[0], want[0]) and _same(got[1], want[1])
        np.testing.assert_array_equal(got[0].decode(), want[0].decode())
    assert _same(on_disk.layers[-1][1], layers[-1][1])


def test_read_ahead_stays_within_depth_and_release_frees_every_page(store):
    x = encode(np.arange(2 * 16 * 8, dtype=np.float32).reshape(2, 16, 8), F32)
    layers = [(x, x)] * 5
    spill = ssd_kv.PrefixSpill(store, depth=2)
    on_disk = spill.spill(wire._Prefix((), b"", layers)).layers
    assert isinstance(on_disk, ssd_kv.SpilledLayers)
    before = store.bytes_read
    on_disk.prefetch()
    assert sorted(on_disk._ahead) == [0, 1]
    for i in range(5):
        assert _same(on_disk[i][0], x)
        assert len(on_disk._ahead) <= 2 and all(j > i for j in on_disk._ahead)
    assert store.bytes_read - before == 5 * store.page  # one read per layer, none repeated
    on_disk.prefetch()
    on_disk.release()
    assert store.used_pages == 0 and on_disk._ahead == {}
    spill.close()


def test_without_read_ahead_nothing_is_read_until_asked(store):
    x = encode(np.ones((1, 4, 4), np.float32), F32)
    on_disk = ssd_kv.PrefixSpill(store, depth=0).spill(wire._Prefix((), b"", [(x, x)] * 3)).layers
    assert isinstance(on_disk, ssd_kv.SpilledLayers)
    on_disk.prefetch()
    assert store.bytes_read == 0 and _same(on_disk[2][1], x) and store.bytes_read == store.page


def test_a_failed_spill_frees_what_it_wrote(store, monkeypatch):
    x = encode(np.ones((1, 4, 4), np.float32), F32)
    write = store.write
    calls = []

    def fail_third(parts):
        calls.append(1)
        if len(calls) == 3:
            raise OSError(28, "No space left on device")
        return write(parts)

    monkeypatch.setattr(store, "write", fail_third)
    with pytest.raises(OSError):
        ssd_kv.PrefixSpill(store).spill(wire._Prefix((), b"", [(x, x)] * 4))
    assert store.used_pages == 0
