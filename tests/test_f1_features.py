"""Unit tests for F1 ROI features and the E4 baseline reconstruction."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src import common
from scripts.followup import e4_pipeline
from scripts.followup import F1_spatial_classifier as f1


def test_roi_bbox_and_crop():
    mask = np.zeros((20, 20))
    mask[5:8, 6:9] = 1.0
    y0, y1, x0, x1 = f1.roi_bbox(mask, margin=3)
    assert (y0, y1, x0, x1) == (2, 11, 3, 12)
    img = np.arange(400, dtype=float).reshape(20, 20)
    assert np.array_equal(f1.roi_crop(img, mask, margin=3), img[2:11, 3:12])


def test_roi_bbox_clips_to_image():
    mask = np.zeros((16, 16))
    mask[0:2, 0:2] = 1.0
    y0, y1, x0, x1 = f1.roi_bbox(mask, margin=8)
    assert (y0, x0) == (0, 0)
    assert (y1, x1) == (10, 10)


def test_feature_shapes():
    rng = np.random.default_rng(0)
    img = rng.random((128, 128))
    mask = np.zeros((128, 128))
    mask[50:70, 40:65] = 1.0
    assert f1.feat_roi32(img, mask).shape == (32 * 32,)
    tex = f1.feat_texture(img, mask)
    assert tex.shape == (362,)
    assert np.all(np.isfinite(tex))


def test_pixel_shuffle_preserves_crop_histogram():
    rng = np.random.default_rng(1)
    img = rng.random((128, 128))
    mask = np.zeros((128, 128))
    mask[40:70, 30:60] = 1.0
    shuffled = f1.degrade(img, mask, "shuffle", 0, 7)
    y0, y1, x0, x1 = f1.roi_bbox(mask)
    assert np.allclose(np.sort(img[y0:y1, x0:x1].ravel()), np.sort(shuffled[y0:y1, x0:x1].ravel()))
    assert not np.allclose(img[y0:y1, x0:x1], shuffled[y0:y1, x0:x1])
    # Outside the crop nothing changes.
    outside = np.ones_like(img, dtype=bool)
    outside[y0:y1, x0:x1] = False
    assert np.array_equal(img[outside], shuffled[outside])


def test_baseline_path_reproduces_e4():
    """The F1 CV plumbing on E4 features must return the E4 baseline 0.629117."""
    try:
        df, img, pool, y, groups = e4_pipeline.load_pool()
    except (OSError, KeyError) as exc:
        pytest.skip(f"processed dataset not available in this checkout: {exc}")
    folds = e4_pipeline.patient_disjoint_folds()
    X = e4_pipeline.features(img, pool)
    oof, fm = f1.cv_folds(folds, {"original": X}, y, groups, np.array(pool), ["original"], n_jobs=1)
    ba = fm[(fm.condition == "original") & (fm.protocol == "A") & (fm.model == "rbf")].balanced_accuracy.mean()
    assert abs(float(ba) - 0.629117296849971) < 1e-6
