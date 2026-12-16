# SPDX-License-Identifier: Apache-2.0
"""Position-sensitive recurrence: a duplicate VERIFY row changes the next ID."""
import numpy as np
import pytest

from layersplice import ls_bench as bench


class PositionModel:
    """CPU oracle for the two channel endpoints used by run_spec_pipeline."""

    def __init__(self, tie_round=None, tie_index=None):
        self.ep = self
        self.history = []
        self.round = 0
        self.tie_round = tie_round
        self.tie_index = tie_index
        self.trims = []

    def produce(self, arr, flags=0, end=False):
        if flags & bench.mb.FLAG_COMMIT:
            trim = int(arr.item())
            self.trims.append(trim)
            assert trim <= len(self.history)
            del self.history[len(self.history) - trim:]
            return
        ids = []
        for token in arr.flat:
            self.history.append(int(token))
            ids.append(100 + len(self.history))
        if flags & bench.VERIFY:
            self.round += 1
            self.gaps = np.ones(len(ids), dtype=np.float16)
            if self.tie_index is not None and self.round == self.tie_round:
                self.gaps[self.tie_index] = 0
                ids[self.tie_index] += 1000  # scalar replay must replace this winner
        else:
            ids = ids[-1:]
        self.reply = np.array(ids, dtype=np.uint32)

    def consume(self, timeout):
        return self.reply, 0

    def recv_frame(self, timeout):
        return self.gaps.tobytes(), self.gaps.shape, 0, False


@pytest.mark.parametrize('tie_round', [1, 2])
@pytest.mark.parametrize('index', [0, 1, 2, 3, None])
def test_tie_replays_each_input_once(tie_round, index):
    target = PositionModel(tie_round, index)
    draft = PositionModel()
    prompt = [5, 9]
    # End after another full round so the next anchor exercises the restored state.
    count = 1 + 4 * tie_round + (4 if index is None else index + 1)
    ids, _, _, _, stats = bench.run_spec_pipeline(
        target, target, [prompt], prompt, count, n_draft=3,
        drafter=bench.ModelDrafter(draft, draft), want_gaps=True)
    assert ids == list(range(102, 102 + count))
    assert target.history == prompt + ids[:-1]
    assert target.trims[tie_round - 1] == (0 if index is None else 4 - index)
    assert stats['tie_guarded'] == int(index is not None)
