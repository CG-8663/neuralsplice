"""Where layersplice looks for native/, splm/ and tier2-ane/.

A copied install (`pip install ./layer-splice`) puts only the package in
site-packages; the binaries the user just built stay in the checkout. pip
records that checkout in the distribution's direct_url.json (PEP 610).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from layersplice import checkout

LAYER_SPLICE = Path(__file__).resolve().parents[2]


def _site(tmp_path, monkeypatch, direct_url):
    """A site dir holding a copied layersplice and the metadata pip writes for it."""
    site = tmp_path / "site"
    (site / "layersplice").mkdir(parents=True)
    info = site / "layersplice-9.9.9.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: layersplice\nVersion: 9.9.9\n")
    if direct_url is not None:
        (info / "direct_url.json").write_text(direct_url)
    monkeypatch.syspath_prepend(str(site))
    return site / "layersplice"


def _source(tmp_path, *, built=True):
    source = tmp_path / "src with space" / "layer-splice"
    (source / "native" if built else source).mkdir(parents=True)
    return source


def test_checkout_tree_is_found_beside_the_package():
    assert checkout.LS_ROOT == LAYER_SPLICE
    assert checkout.ls_root(LAYER_SPLICE / "layersplice") == LAYER_SPLICE


def test_copied_install_finds_the_checkout_it_was_built_from(tmp_path, monkeypatch):
    source = _source(tmp_path)
    pkg = _site(tmp_path, monkeypatch, json.dumps({"url": source.as_uri(), "dir_info": {}}))
    assert checkout.ls_root(pkg) == source


def test_native_beside_the_package_wins_over_the_recorded_source(tmp_path, monkeypatch):
    source = _source(tmp_path)
    pkg = _site(tmp_path, monkeypatch, json.dumps({"url": source.as_uri(), "dir_info": {}}))
    (pkg.parent / "native").mkdir()
    assert checkout.ls_root(pkg) == pkg.parent


@pytest.mark.parametrize("direct_url", [
    None,                                                     # index install: pip writes no direct_url.json
    "not json",
    "[]",
    json.dumps({"url": "https://example.invalid/layersplice-0.1.0.tar.gz"}),
    json.dumps({"url": "file:///nonexistent/layer-splice"}),  # checkout deleted after the install
])
def test_without_a_usable_recorded_source_the_package_parent_stands(tmp_path, monkeypatch, direct_url):
    pkg = _site(tmp_path, monkeypatch, direct_url)
    assert checkout.ls_root(pkg) == pkg.parent


def test_recorded_source_without_a_native_dir_is_not_used(tmp_path, monkeypatch):
    source = _source(tmp_path, built=False)
    pkg = _site(tmp_path, monkeypatch, json.dumps({"url": source.as_uri()}))
    assert checkout.ls_root(pkg) == pkg.parent


def test_every_checkout_relative_path_goes_through_ls_root(tmp_path):
    """adapters, splice_cli, auto_router, lsp1py and verify_cli must all follow
    the recorded checkout: import a copied package and read their paths."""
    source = _source(tmp_path)
    site = tmp_path / "site"
    site.mkdir()
    subprocess.run(["cp", "-r", str(LAYER_SPLICE / "layersplice"), str(site)], check=True)
    info = site / "layersplice-9.9.9.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: layersplice\nVersion: 9.9.9\n")
    (info / "direct_url.json").write_text(json.dumps({"url": source.as_uri(), "dir_info": {}}))
    code = (
        "import json\n"
        "from layersplice import adapters, auto_router, lsp1py, splice_cli, verify_cli\n"
        "print(json.dumps([adapters.NATIVE, str(splice_cli.REPO_SPLICE_CORE), str(splice_cli.XKV),\n"
        "    str(splice_cli.TIER2), str(splice_cli.SPLM_DIR), auto_router.LS_ROOT, auto_router.REPO_ROOT,\n"
        "    lsp1py._DEFAULT_LIB, str(verify_cli.TOOLS)]))\n"
    )
    # Strip repo/PYTHONPATH leakage, but keep the vars the interpreter itself
    # needs to start: toolcache Pythons resolve libpython via LD_LIBRARY_PATH.
    env = {"PYTHONPATH": str(site)}
    for var in ("PATH", "LD_LIBRARY_PATH", "HOME", "TMPDIR", "LANG", "LC_ALL"):
        if var in os.environ:
            env[var] = os.environ[var]
    out = subprocess.run([sys.executable, "-S", "-c", code], cwd=tmp_path, env=env,
                         check=True, capture_output=True, text=True).stdout
    repo = source.parent
    assert json.loads(out) == [
        str(source / "native"),
        str(source / "native/splice-core/zig-out/bin/splice-core"),
        str(repo / "xkv-bridge"),
        str(source / "tier2-ane"),
        str(source / "splm"),
        str(source),
        str(repo),
        str(source / "native/liblsp1.so"),
        str(repo / "tools"),
    ]
