import numpy as np
import pytest
from PIL import Image

from app.preprocess import (
    PreprocessError,
    list_images,
    normalize_preprocess,
    preprocess_image,
    select_images,
)


def _img(path, size=(40, 20), color=(255, 0, 0)):
    Image.new("RGB", size, color).save(path)
    return path


def test_defaults():
    p = normalize_preprocess(None)
    assert p == {
        "resize": "letterbox",
        "color": "rgb",
        "scale": pytest.approx(1 / 255),
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "pad_value": 114,
        "dtype": "float32",
    }


@pytest.mark.parametrize(
    "bad,key",
    [
        ({"resize": "crop"}, "resize"),
        ({"color": "gray"}, "color"),
        ({"scale": 0}, "scale"),
        ({"mean": [1, 2]}, "mean"),
        ({"std": [1, 0, 1]}, "std"),
        ({"pad_value": 300}, "pad_value"),
        ({"dtype": "float16"}, "dtype"),
        ({"bogus": 1}, "bogus"),
    ],
)
def test_bad_preprocess(bad, key):
    with pytest.raises(PreprocessError, match=key):
        normalize_preprocess(bad)


def test_stretch_rgb_bgr(tmp_path):
    f = _img(tmp_path / "a.png")
    a = preprocess_image(f, 16, 16, normalize_preprocess({"resize": "stretch"}))
    assert a.shape == (1, 3, 16, 16) and a.dtype == np.float32
    assert np.allclose(a[0, 0], 1.0) and np.allclose(a[0, 1:], 0.0)
    b = preprocess_image(f, 16, 16, normalize_preprocess({"resize": "stretch", "color": "bgr"}))
    assert np.allclose(b[0, 2], 1.0) and np.allclose(b[0, :2], 0.0)


def test_letterbox_pads_centered(tmp_path):
    f = _img(tmp_path / "a.png", size=(40, 20))  # 2:1 -> 16x16 内容 16x8，上下各 4 行 pad
    a = preprocess_image(f, 16, 16, normalize_preprocess({"pad_value": 114}))
    pad = 114 / 255
    assert np.allclose(a[0, :, :4, :], pad, atol=1e-6)
    assert np.allclose(a[0, :, 12:, :], pad, atol=1e-6)
    assert np.allclose(a[0, 0, 4:12, :], 1.0)


def test_mean_std_scale(tmp_path):
    f = _img(tmp_path / "a.png", color=(255, 255, 255))
    p = normalize_preprocess(
        {"resize": "stretch", "scale": 1.0, "mean": [100, 100, 100], "std": [5, 5, 5]}
    )
    a = preprocess_image(f, 8, 8, p)
    assert np.allclose(a, 31.0)


def test_deterministic_and_non_rgb_modes(tmp_path):
    f = tmp_path / "a.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (30, 50), dtype=np.uint8)).save(f)
    p = normalize_preprocess(None)
    a, b = preprocess_image(f, 24, 24, p), preprocess_image(f, 24, 24, p)
    assert np.array_equal(a, b)  # 灰度图也能处理


def test_list_and_select(tmp_path):
    for i in range(10):
        _img(tmp_path / f"i{i:02d}.png")
    (tmp_path / "note.txt").write_text("x")
    files = list_images(tmp_path)
    assert len(files) == 10 and files == sorted(files)
    s1 = select_images(files, 4, 0)
    assert s1 == select_images(files, 4, 0) and len(s1) == 4
    assert select_images(files, 4, 1) != s1
    assert len(select_images(files, 100, 0)) == 10
