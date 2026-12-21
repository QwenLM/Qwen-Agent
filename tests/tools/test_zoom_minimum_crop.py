import pytest

from qwen_agent.tools.image_zoom_in_qwen3vl import ImageZoomInToolQwen3VL


@pytest.mark.parametrize('bbox, expected', [
    ([60, 60, 68, 68], [48, 48, 80, 80]),
    ([48, 56, 80, 72], [32, 48, 96, 80]),
    ([40, 40, 88, 88], [40, 40, 88, 88]),
])
def test_zoom_accepts_exact_minimum_crop(tmp_path, bbox, expected):
    tool = ImageZoomInToolQwen3VL({'work_dir': str(tmp_path)})
    assert tool.maybe_resize_bbox(*bbox, 128, 128) == expected
