from __future__ import annotations

import gc

import cv2
import pytest


@pytest.fixture(autouse=True)
def _reclaim_cv_buffers():
    cv2.setNumThreads(2)
    yield
    gc.collect()
