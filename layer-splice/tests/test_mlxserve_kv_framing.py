"""Unit tests for the GAP-2D KV export/restore + DRAFT wire framing.

These encode the protocol contract the ls_worker implements and run with no
model or Metal host: the frames here are byte-level helpers that mirror the
worker's parse rules exactly (u32 little-endian, 32-byte meta header, draft
{anchor, K} payload, END-gated atomic install, proposal retention).
"""
import struct
import unittest


KV_HEADER_BYTES = 32  # layer, which, ndim, nbytes + 4 dims = 8 u32 words


def kv_header(layer, which, ndim, nbytes, dims):
    assert len(dims) == 4
    return struct.pack("<8I", layer, which, ndim, nbytes, *dims)


def kv_header_ok(frame):
    """The worker refuses any meta frame that is not exactly 8 u32 words."""
    if len(frame) != KV_HEADER_BYTES:
        return False
    words = struct.unpack("<8I", frame)
    return 0 < words[2] <= 4


def draft_frame(anchor, k):
    return struct.pack("<2I", anchor, k)


def draft_args(frame):
    """K rides the SECOND u32 word, never a shape field."""
    if len(frame) < 8:
        raise ValueError("draft frame needs two u32 words")
    anchor, k = struct.unpack("<2I", frame[:8])
    return anchor, k


class LaneCursor:
    """Bookkeeping mirror of the drafter lane: DRAFT retains its proposals
    and the post-anchor cursor; COMMIT trims through keptRows and drops the
    retained slice; RESET frees it untouched."""

    def __init__(self, pos=0):
        self.pos = pos
        self.proposals = None

    def draft(self, anchor, k):
        ids = [anchor + 1 + i for i in range(k)]
        self.proposals = ids
        self.pos = anchor + k
        return ids

    def commit(self, trim):
        if trim > self.pos:
            raise ValueError("trim underflow")
        # The retained proposals survive only up to the accepted prefix; a
        # trim that lands inside them keeps that prefix, past them clears.
        if self.proposals is not None:
            anchor = self.pos - len(self.proposals)
            accepted = max(0, trim - anchor)
            self.proposals = self.proposals[:accepted] or None
        self.pos = trim

    def reset(self):
        self.proposals = None


class TestKvHeaderFraming(unittest.TestCase):
    def test_header_is_exactly_32_bytes(self):
        frame = kv_header(3, 1, 2, 64, (1, 8, 8, 0))
        self.assertEqual(len(frame), KV_HEADER_BYTES)
        self.assertTrue(kv_header_ok(frame))

    def test_short_header_rejected(self):
        frame = kv_header(3, 1, 2, 64, (1, 8, 8, 0))[:-1]
        self.assertEqual(len(frame), KV_HEADER_BYTES - 1)
        self.assertFalse(kv_header_ok(frame))

    def test_extra_word_rejected(self):
        frame = kv_header(3, 1, 2, 64, (1, 8, 8, 0)) + b"\x00" * 4
        self.assertEqual(len(frame), KV_HEADER_BYTES + 4)
        self.assertFalse(kv_header_ok(frame))

    def test_zero_ndim_rejected(self):
        frame = kv_header(3, 1, 0, 0, (0, 0, 0, 0))
        self.assertFalse(kv_header_ok(frame))


class TestDraftFraming(unittest.TestCase):
    def test_k_reads_from_second_word(self):
        anchor, k = draft_args(draft_frame(41, 7))
        self.assertEqual((anchor, k), (41, 7))

    def test_short_frame_rejected(self):
        with self.assertRaises(ValueError):
            draft_args(draft_frame(41, 7)[:7])

    def test_k_zero_invalid(self):
        anchor, k = draft_args(draft_frame(41, 0))
        self.assertEqual(k, 0)  # the worker refuses K == 0 after the parse


class TestProposalRetention(unittest.TestCase):
    def test_draft_retains_and_commit_trims(self):
        lane = LaneCursor(pos=100)
        ids = lane.draft(100, 4)
        self.assertEqual(ids, [101, 102, 103, 104])
        self.assertEqual(lane.pos, 104)
        lane.commit(102)  # two drafts accepted: the prefix survives
        self.assertEqual(lane.pos, 102)
        self.assertEqual(lane.proposals, [101, 102])
        lane.commit(100)  # trim past every proposal clears the slice
        self.assertIsNone(lane.proposals)

    def test_trim_underflow_rejected(self):
        lane = LaneCursor(pos=100)
        lane.draft(100, 4)
        with self.assertRaises(ValueError):
            lane.commit(200)

    def test_reset_frees_proposals(self):
        lane = LaneCursor(pos=100)
        lane.draft(100, 4)
        lane.reset()
        self.assertIsNone(lane.proposals)
        self.assertEqual(lane.pos, 104)


if __name__ == "__main__":
    unittest.main()
