"""Where the layer-splice checkout is.

The native build outputs (native/), the bundled SPLM weights (splm/) and the
Neural Conductor worker (tier2-ane/) live beside the package, not in it.
"""

import json
from importlib import metadata
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

PKG = Path(__file__).resolve().parent


def ls_root(pkg: Path = PKG) -> Path:
    """The directory that holds native/.

    That is the package's parent in a checkout and in an editable install. A
    copied install (`pip install ./layer-splice`) leaves only the package in
    site-packages; pip records the directory it was built from in the
    distribution's direct_url.json (PEP 610), and the binaries are still there.
    """
    beside = pkg.parent
    if (beside / "native").is_dir():
        return beside
    try:
        url = json.loads(metadata.distribution("layersplice").read_text("direct_url.json") or "{}")["url"]
    except (metadata.PackageNotFoundError, ValueError, KeyError, TypeError):
        return beside
    parsed = urlparse(url)
    source = Path(url2pathname(parsed.path))
    if parsed.scheme == "file" and (source / "native").is_dir():
        return source
    return beside


LS_ROOT = ls_root()
