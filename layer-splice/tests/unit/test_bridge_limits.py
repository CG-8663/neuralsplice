import pytest
from layersplice import ls_bridge as bridge


def test_frame_header_must_fit_channel_before_payload_read():
    for length, ndim in ((17, 1), (4, 4)):
        with pytest.raises(ValueError):
            bridge.frame_header(bridge._HDR.pack(length, 0, ndim, 1, 0, 0), 16)
