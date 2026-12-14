"""SF1 wire-protocol tests: codec roundtrip, invariants, refusals."""

import struct
import unittest

from specfabric.protocol import (
    HEADER,
    MAX_STEP_BYTES,
    VERSION,
    DraftStep,
    ProtocolError,
    VerifyVerdict,
    VocabFingerprint,
    decode_draft_step,
    decode_verify_verdict,
    encode_draft_step,
    encode_verify_verdict,
    fingerprint_vocab,
)

VOCAB = VocabFingerprint(vocab_size=64, fingerprint=0xDEADBEEF12345678)


def _sampled_step(step_id: int = 1, depth: int = 3) -> DraftStep:
    topk = (
        ((5, -0.1), (9, -2.3), (11, -4.0)),
        ((7, -0.05), (2, -3.0)),
        ((1, -0.2), (11, -1.9), (30, -2.2)),
    )
    selected = (topk[0][0][1], topk[1][0][1], topk[2][0][1])
    return DraftStep(
        step_id=step_id,
        vocab=VOCAB,
        tokens=(5, 7, 1),
        selected_logprobs=selected,
        topk=topk,
        engine="unit-draft",
    )


class TestRoundtrip(unittest.TestCase):
    def test_draft_step_bit_exact(self) -> None:
        step = _sampled_step()
        decoded = decode_draft_step(encode_draft_step(step))
        self.assertEqual(decoded.step_id, step.step_id)
        self.assertEqual(decoded.vocab, step.vocab)
        self.assertEqual(decoded.tokens, step.tokens)
        self.assertEqual(decoded.engine, step.engine)
        for a, b in zip(decoded.selected_logprobs, step.selected_logprobs):
            self.assertEqual(a, b)  # f64 wire: bit-exact
        for ta, tb in zip(decoded.topk, step.topk):
            for (ta_tok, ta_lp), (tb_tok, tb_lp) in zip(ta, tb):
                self.assertEqual(ta_tok, tb_tok)
                self.assertEqual(struct.pack("<f", ta_lp), struct.pack("<f", tb_lp))

    def test_verdict_roundtrip(self) -> None:
        verdict = VerifyVerdict(
            step_id=9,
            vocab=VOCAB,
            n_accept=2,
            bonus_token=17,
            resample_token=11,
            resample_logprob=-3.75,
            engine="unit-verify",
        )
        decoded = decode_verify_verdict(encode_verify_verdict(verdict))
        self.assertEqual(decoded.step_id, 9)
        self.assertEqual(decoded.n_accept, 2)
        self.assertEqual(decoded.bonus_token, 17)
        self.assertEqual(decoded.resample_token, 11)
        self.assertEqual(decoded.resample_logprob, -3.75)
        self.assertEqual(decoded.engine, "unit-verify")

    def test_greedy_step_has_no_logprob_blocks(self) -> None:
        step = DraftStep(step_id=2, vocab=VOCAB, tokens=(1, 2, 3))
        raw = encode_draft_step(step)
        decoded = decode_draft_step(raw)
        self.assertFalse(decoded.is_sampled)
        self.assertIsNone(decoded.selected_logprobs)
        self.assertIsNone(decoded.topk)

    def test_f64_selected_survives_exactly(self) -> None:
        # a value with no f32 representation must roundtrip bit-exactly
        lp = -0.00012345678901234567
        step = DraftStep(step_id=3, vocab=VOCAB, tokens=(4,), selected_logprobs=(lp,))
        decoded = decode_draft_step(encode_draft_step(step))
        self.assertEqual(decoded.selected_logprobs[0], lp)


class TestInvariants(unittest.TestCase):
    def test_payload_budget_is_hard(self) -> None:
        step = DraftStep(step_id=1, vocab=VOCAB, tokens=(1,) * 17000)
        with self.assertRaises(ProtocolError):
            encode_draft_step(step)

    def test_integrity_tag_detects_corruption(self) -> None:
        raw = bytearray(encode_draft_step(_sampled_step()))
        raw[-3] ^= 0xFF
        with self.assertRaises(ProtocolError):
            decode_draft_step(bytes(raw))

    def test_bad_magic_refused(self) -> None:
        raw = bytearray(encode_draft_step(_sampled_step()))
        struct.pack_into("<I", raw, 0, 0x12345678)
        with self.assertRaises(ProtocolError):
            decode_draft_step(bytes(raw))

    def test_wrong_version_refused(self) -> None:
        raw = bytearray(encode_draft_step(_sampled_step()))
        struct.pack_into("<H", raw, 4, VERSION + 1)
        with self.assertRaises(ProtocolError):
            decode_draft_step(bytes(raw))

    def test_truncated_payload_refused(self) -> None:
        raw = encode_draft_step(_sampled_step())
        with self.assertRaises(ProtocolError):
            decode_draft_step(raw[:-5])

    def test_unknown_block_refused(self) -> None:
        from specfabric.protocol import _BLOCK_HEAD, encode_frame

        payload = _BLOCK_HEAD.pack(99, 4) + b"\x00\x00\x00\x00"
        with self.assertRaises(ProtocolError):
            decode_draft_step(encode_frame(1, 0, payload))

    def test_duplicate_block_refused(self) -> None:
        from specfabric.protocol import _BLOCK_HEAD, _pack_tokens, encode_frame

        tokens = _pack_tokens((1, 2))
        payload = (
            _BLOCK_HEAD.pack(1, len(tokens)) + tokens + _BLOCK_HEAD.pack(1, len(tokens)) + tokens
        )
        with self.assertRaises(ProtocolError):
            decode_draft_step(encode_frame(1, 0, payload))

    def test_header_is_32_bytes(self) -> None:
        self.assertEqual(HEADER.size, 32)

    def test_selected_must_match_topk(self) -> None:
        step = _sampled_step()
        bad = DraftStep(
            step_id=step.step_id,
            vocab=step.vocab,
            tokens=step.tokens,
            selected_logprobs=(-9.9, -0.05, -0.2),  # first entry not in its table
            topk=step.topk,
        )
        with self.assertRaises(ProtocolError):
            decode_draft_step(encode_draft_step(bad))

    def test_fingerprint_is_stable_and_size_carrying(self) -> None:
        fp = fingerprint_vocab(b"canonical-vocab-bytes")
        self.assertEqual(fp, fingerprint_vocab(b"canonical-vocab-bytes"))
        self.assertNotEqual(fp, fingerprint_vocab(b"other-vocab"))


class TestBudgetAccounting(unittest.TestCase):
    def test_typical_step_is_far_under_64k(self) -> None:
        # depth 8, top-k 64 committed tables: the protocol's stated
        # budget must hold with margin
        tables = tuple(
            tuple((t, -0.1 - t * 0.01) for t in range(64)) for _ in range(8)
        )
        step = DraftStep(
            step_id=1,
            vocab=VOCAB,
            tokens=tuple(range(8)),
            selected_logprobs=tuple(-0.1 for _ in range(8)),
            topk=tables,
        )
        raw = encode_draft_step(step)
        self.assertLess(len(raw), MAX_STEP_BYTES)
        self.assertLess(len(raw), 8192)


if __name__ == "__main__":
    unittest.main()
