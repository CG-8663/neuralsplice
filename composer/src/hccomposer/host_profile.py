"""The per-machine signals the Neural Conductor's routing and offload decisions read.

`hardware.probe_host` names the silicon; this module measures what that silicon can
serve. The conductor's KV placement decides when a cache tier spills to the next one
(`vram_all` -> `vram_ram` -> `vram_ram_ssd`), and that decision used the same demand
threshold on every host. A spill is only worth starting early when the storage tier
can serve it without stalling compute, and it costs energy a battery would rather
keep, so the spill threshold follows this profile.

Three rules hold throughout:

- Measured or unmeasured, never estimated. A probe that cannot run reports zero and
  names the fact in `notes`; no number is inferred from the chip name.
- Probing is bounded. Each measurement has its own small budget and a first boot is
  never blocked on a slow device.
- Probing is off the controller's step path. The conductor is handed the finished
  profile as plain values (see `metacontroller.HostProfile`).
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import platform
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

from hccomposer.hardware import Accelerator, HostInventory, probe_host
from hccomposer.system import CommandRunner, run_command

VERSION = 1
Tier = Literal["base", "pro", "max", "ultra"]

# How long each bandwidth probe may spend taking samples, and the smallest buffer
# that streams from RAM rather than from cache on any current desktop chip.
RAM_SAMPLE_S = 0.6
RAM_BUFFER_BYTES = 256 * 2**20
# Cold-storage reads: dropped from the page cache before every pass so the device,
# not memory, is what gets timed. The scratch file is written once and unlinked on exit.
SSD_SAMPLE_S = 1.2
# Larger than the page cache of a typical laptop, so a scattered read cannot be
# served from memory; small enough to fit beside a model on a nearly full disk.
SSD_FILE_BYTES = 512 * 2**20
SSD_BLOCK_BYTES = 4 * 2**20
SSD_RANDOM_BYTES = 64 * 1024
# A warm read must beat the cold one by at least this much before the cold number
# is believed to have come from the device. Memory serves a file several times
# faster than any storage; a fast NVMe is still well under half of RAM.
CACHE_HONESTY_FACTOR = 2.0

Bandwidth = Callable[[], float]


class UnsupportedProfile(Exception):
    """A profile file written by a newer or otherwise unreadable version."""


class CacheNotDefeated(OSError):
    """The storage probe could not get past the cache, so it has no honest number."""


class PowerMode(StrEnum):
    """Live power state from the OS's own answer, never inferred from the chip.

    The three states `metacontroller.PowerMode` distinguishes: the two that change an
    I/O decision, and the one that changes none. The value is the name both sides use.
    """

    unknown = "unknown"
    performance = "performance"
    low_power = "low_power"


@dataclass(frozen=True)
class HostProfile:
    chip_family: str | None
    chip_tier: Tier | None
    power: PowerMode
    power_source: str = "none"
    ram_read_Bps: float = 0
    ssd_seq_read_Bps: float = 0
    ssd_random_read_Bps: float = 0
    inventory: HostInventory | None = None
    notes: tuple[str, ...] = ()
    # NAX (the M6 neural accelerator) is named in the launch requirement, but
    # nothing in this repo has ever detected, probed or routed to one. "present"
    # from a name match with nothing behind it would be a fabricated capability,
    # so the field says what is true of this build.
    nax: Literal["undetectable"] = "undetectable"

    @property
    def accelerator_kinds(self) -> frozenset[str]:
        return frozenset(a.kind for a in self.inventory.accelerators) if self.inventory else frozenset()

    @property
    def has_ane(self) -> bool:
        return (
            any(a.kind == "npu" and a.vendor == "apple" for a in self.inventory.accelerators)
            if self.inventory
            else False
        )


_CHIP = re.compile(r"\bApple\s+(M[1-6])(?:\s+(Ultra|Max|Pro|base))?\b", re.IGNORECASE)


def chip_tier(label: str | None) -> tuple[str | None, Tier | None]:
    """Family and tier of an Apple Silicon label, or (None, None) for anything else.

    Accepts every form the three probes print: macOS's brand string ("Apple M3 Max"),
    system_profiler's GPU line ("Apple M3 Max GPU (30-core)") and Linux's devicetree
    model. An M number this code does not know is not a tier; it is unknown.
    """
    match = _CHIP.search(label or "")
    if not match:
        return None, None
    family, tier = match[1], (match[2].lower() if match[2] else "base")
    return family, tier  # type: ignore[return-value]


def _power_files(root: Path) -> list[Path]:
    supply = root / "sys/class/power_supply"
    try:
        return sorted(supply.glob("*/uevent"))
    except OSError:
        return []


def _on_battery(root: Path) -> bool:
    for uevent in _power_files(root):
        try:
            text = uevent.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        status = re.search(r"^POWER_SUPPLY_STATUS=(.*)$", text, re.MULTILINE)
        if status and status[1].strip().lower() == "discharging":
            return True
    return False


def power_mode(system: str | None = None, *, run: CommandRunner = run_command, root: Path = Path("/")) -> PowerMode:
    """The live power mode, by the OS's own answer.

    macOS: `pmset -g` reports Low Power Mode. Linux: `powerprofilesctl get` names the
    profile, and a discharging battery is power-limited whatever the profile claims.
    Any failure is `unknown`, which changes no decision.
    """
    system = system or platform.system().lower()
    try:
        if system == "darwin":
            text = run(("pmset", "-g"))
            low = re.search(r"^\s*lowpowermode\s+(\d)", text, re.MULTILINE | re.IGNORECASE)
            if low:
                return PowerMode.low_power if low[1] == "1" else PowerMode.performance
        elif system == "linux":
            on_battery = _on_battery(root)
            profile = run(("powerprofilesctl", "get")).strip()
            # "balanced" is the everyday profile on a laptop that is plugged in;
            # it limits nothing, so it is full performance unless on battery.
            if profile in ("power-saver", "balanced", "performance", "low-power"):
                return (
                    PowerMode.low_power
                    if (on_battery or profile in ("power-saver", "low-power"))
                    else PowerMode.performance
                )
            if on_battery:
                return PowerMode.low_power
    except (OSError, subprocess.SubprocessError):
        pass
    return PowerMode.unknown


def _measure(sample: Callable[[], int], budget_s: float, clock: Callable[[], float] = time.monotonic) -> float:
    """Bytes per second over repeated `sample()` calls until the budget is spent."""
    total, start = 0, clock()
    first = sample()
    while clock() - start < budget_s:
        total += sample()
    elapsed = clock() - start
    return (total + first) / elapsed if elapsed > 0 else 0


def ram_read_bandwidth(*, budget_s: float = RAM_SAMPLE_S, buffer_bytes: int = RAM_BUFFER_BYTES) -> float:
    """Sustained read bandwidth from RAM, by copying a buffer too large to cache.

    Uses `memcpy` from the C library through `ctypes`: a copy of 256 MiB is bound by
    memory alone. Nothing else in the standard library is. Every candidate was
    measured before this one was chosen, and each measured something other than RAM:
    a pure-Python sum is bound by the interpreter (0.6 GB/s), the `hashlib` digests
    by their own arithmetic (0.5 to 1.4 GB/s), `bytearray(src)` by its per-byte
    zeroing, and `bytes(src)` moves nothing at all (it returned 821,476 GB/s, since
    `bytes` of an immutable `bytes` is the same object).

    Unavailable without a C library; the caller reports that as unmeasured.
    """
    try:
        libc = ctypes.CDLL(None)
        memcpy = libc.memcpy
    except (OSError, AttributeError):
        raise OSError("no C library to copy through") from None
    memcpy.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
    memcpy.restype = ctypes.c_void_p
    src, dst = bytearray(buffer_bytes), bytearray(buffer_bytes)
    source = (ctypes.c_char * buffer_bytes).from_buffer(src)
    target = (ctypes.c_char * buffer_bytes).from_buffer(dst)
    return _measure(lambda: 2 * buffer_bytes if memcpy(target, source, buffer_bytes) else 0, budget_s)


def _drop_cache(fd: int, length: int) -> None:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, length, os.POSIX_FADV_DONTNEED)


def storage_read_bandwidth(
    path: Path,
    *,
    budget_s: float = SSD_SAMPLE_S,
    block_bytes: int = SSD_BLOCK_BYTES,
    random_bytes: int = SSD_RANDOM_BYTES,
) -> tuple[float, float]:
    """(sequential, random) cold read bandwidth of the device holding `path`.

    A scratch file is written beside `path`, read with its pages dropped from the
    page cache first, and removed on exit. It holds real bytes, not a hole: a
    sparse file's zero pages can be synthesised by the kernel without reading the
    device, which would report memory speed as disk speed. Random reads scatter
    64 KiB blocks over the whole file and drop the cache again before every batch.
    """
    scratch = path / f".host-profile-probe-{os.getpid()}"
    length = SSD_FILE_BYTES
    chunk = bytes(block_bytes)
    try:
        with scratch.open("wb") as out:
            for _ in range(length // block_bytes):
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        fd = os.open(scratch, os.O_RDONLY)
        try:

            def sequential() -> int:
                _drop_cache(fd, length)
                os.lseek(fd, 0, os.SEEK_SET)
                return len(os.read(fd, length))

            seq = _measure(sequential, budget_s)

            # Honesty check, measured on every run rather than assumed: a read
            # straight after the cold one is served from whatever cache holds the
            # file. If it is not meaningfully faster, the drop above did nothing
            # (ZFS keeps file data in its own ARC, outside the page cache, where
            # posix_fadvise has no reach) and the "cold" number is really memory.
            warm = _measure(lambda: (os.lseek(fd, 0, os.SEEK_SET), len(os.read(fd, length)))[1], budget_s * 0.4)
            if warm < seq * CACHE_HONESTY_FACTOR:
                raise CacheNotDefeated(f"cold read {seq / 1e6:.0f} MB/s vs warm {warm / 1e6:.0f} MB/s")

            state = int.from_bytes(os.urandom(4), "little")
            offsets_count = length // random_bytes

            def random_read() -> int:
                nonlocal state
                # A few MB per batch; the cache is dropped before each one so a
                # second pass never re-reads what the first one cached.
                _drop_cache(fd, length)
                total = 0
                for _ in range(32):
                    state = (1103515245 * state + 12345) & 0xFFFFFFFF
                    os.lseek(fd, (state % offsets_count) * random_bytes, os.SEEK_SET)
                    total += len(os.read(fd, random_bytes))
                return total

            rnd = _measure(random_read, budget_s)
            if rnd > seq:
                # Random small reads cannot beat a streaming read of one device; if
                # they do, they were served from a cache the drop did not clear.
                raise CacheNotDefeated(f"random {rnd / 1e6:.0f} MB/s exceeded sequential {seq / 1e6:.0f} MB/s")
            return seq, rnd
        finally:
            os.close(fd)
    finally:
        try:
            scratch.unlink()
        except OSError as error:
            if error.errno != errno.ENOENT:
                raise


def profile_host(
    *,
    system: str | None = None,
    root: Path = Path("/"),
    run: CommandRunner = run_command,
    inventory: HostInventory | None = None,
    ram_read_Bps: Bandwidth | None = None,
    ssd_read_Bps: Bandwidth | None = None,
    ssd_random_read_Bps: Bandwidth | None = None,
) -> HostProfile:
    """Measure this machine. Every probe is injectable, so a profile can be taken
    with no hardware; one that cannot be measured is reported, not estimated."""
    system = system or platform.system().lower()
    notes: list[str] = []
    inv = inventory or probe_host(system=system, root=root, run=run)

    labels = [inv.cpu_model or ""] + [a.name for a in inv.accelerators]
    family = tier = None
    for label in labels:
        family, tier = chip_tier(label)
        if family:
            break

    ram = 0.0
    if ram_read_Bps:
        try:
            ram = float(ram_read_Bps())
        except (OSError, MemoryError, subprocess.SubprocessError, TimeoutError):
            notes.append("ram bandwidth: unmeasured")

    seq = rnd = 0.0
    for name, probe in (("ssd sequential read", ssd_read_Bps), ("ssd random read", ssd_random_read_Bps)):
        if not probe:
            continue
        try:
            value = float(probe())
        except CacheNotDefeated as error:
            # The reason is the useful part: it names a cache the probe cannot get past.
            notes.append(f"{name}: unmeasured ({error})")
            continue
        except (OSError, subprocess.SubprocessError, TimeoutError):
            notes.append(f"{name}: unmeasured")
            continue
        if name.startswith("ssd sequential"):
            seq = value
        else:
            rnd = value

    return HostProfile(
        chip_family=family,
        chip_tier=tier,
        power=power_mode(system=system, run=run, root=root),
        ram_read_Bps=ram,
        ssd_seq_read_Bps=seq,
        ssd_random_read_Bps=rnd,
        inventory=inv,
        notes=(*notes, "nax: undetectable in this build; no probe or consumer for it exists"),
    )


def measure_host(*, scratch_dir: Path | None = None, **kwargs: object) -> HostProfile:
    """`profile_host` with the real measurements, for an operator's first boot."""
    directory = scratch_dir or Path.home()
    # One scratch file serves both numbers: `storage_read_bandwidth` measures
    # sequential and random read in a single pass over it.
    measured: dict[str, tuple[float, float]] = {}

    def take(index: int) -> float:
        if "value" not in measured:
            measured["value"] = storage_read_bandwidth(directory)
        return measured["value"][index]

    return profile_host(
        ram_read_Bps=ram_read_bandwidth,
        ssd_read_Bps=lambda: take(0),
        ssd_random_read_Bps=lambda: take(1),
        **kwargs,  # type: ignore[arg-type]
    )


def to_json(profile: HostProfile) -> dict:
    """The on-disk form. Accelerators are summarised to their kind and vendor: the
    conductor routes between classes, and a name is not a capability."""
    return {
        "version": VERSION,
        "chip": {"family": profile.chip_family, "tier": profile.chip_tier},
        "power": profile.power.value,
        "power_source": profile.power_source,
        "ram_read_Bps": profile.ram_read_Bps,
        "ssd_seq_read_Bps": profile.ssd_seq_read_Bps,
        "ssd_random_read_Bps": profile.ssd_random_read_Bps,
        "nax": profile.nax,
        "accelerators": sorted({f"{a.kind}:{a.vendor}" for a in profile.inventory.accelerators})
        if profile.inventory
        else [],
        "notes": list(profile.notes),
    }


def save(profile: HostProfile, path: Path) -> None:
    """Atomic: a reader never sees a half-written profile."""
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(to_json(profile), indent=1) + "\n")
    os.replace(tmp, path)


def load(path: Path) -> HostProfile:
    data = json.loads(path.read_text())
    if data.get("version") != VERSION:
        raise UnsupportedProfile(f"host profile version {data.get('version')!r} is not {VERSION}")
    power = PowerMode(data["power"])
    accelerators = [
        Accelerator(kind=kind, vendor=vendor, name="", driver="")
        for entry in data.get("accelerators", [])
        for kind, vendor in (entry.split(":", 1),)
    ]
    inventory = HostInventory(
        hostname="",
        os="",
        os_release="",
        machine="",
        cpu_model=None,
        cpu_count=0,
        ram_bytes=None,
        accelerators=tuple(accelerators),
        notes=(),
        probed_at="",
    )
    return HostProfile(
        chip_family=data["chip"]["family"],
        chip_tier=data["chip"]["tier"],
        power=power,
        power_source=data.get("power_source", "file"),
        nax=data.get("nax", "undetectable"),
        ram_read_Bps=data["ram_read_Bps"],
        ssd_seq_read_Bps=data["ssd_seq_read_Bps"],
        ssd_random_read_Bps=data["ssd_random_read_Bps"],
        inventory=inventory,
        notes=tuple(data.get("notes", [])),
    )
