import numpy as np
from scripts.c_audit import frame_reasons


def test_reason_priority_and_boundaries():
    pre = np.array([[.5, .7], [.5, .7], [.5, .7], [.1, .7], [.1, 0], [.09, 0]])
    post = np.array([[.5], [.5], [0], [0], [0], [0]])
    out = frame_reasons(pre, np.array([.25, .001]), post, [True] + [False]*5)
    assert list(out) == ['hit', 'matching_competition', 'nms_suppression',
                         'low_score', 'localization', 'no_support']


def test_empty_predictions():
    arr = np.empty((1, 0))
    assert list(frame_reasons(arr, np.array([]), arr, [False])) == ['no_support']
