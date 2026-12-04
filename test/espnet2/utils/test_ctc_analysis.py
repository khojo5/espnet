import numpy as np
import pytest

from espnet2.utils.alignment import Alignment, Interval
from espnet2.utils.ctc_analysis import LayerStats, analyze_utterance, token_spans


def test_token_spans_keep_repeated_phones_as_separate_occurrences():
    path = np.array([0, 1, 1, 0, 1, 2, 2, 0])  # (T,)
    assert token_spans(path, blank_id=0) == [(1, 1, 3), (1, 4, 5), (2, 5, 7)]


def test_peaks_follow_viterbi_occurrences_and_reference_phones():
    # 10 frames over 1 s: frame t covers [t, t + 1) / 10 s, peak at its center.
    path = np.array([0, 1, 1, 0, 0, 1, 0, 2, 0, 0])  # (T,)
    posteriors = np.full((10, 3), 0.1)  # (T, V)
    posteriors[:, 0] = 0.8
    posteriors[2, 1] = posteriors[5, 1] = posteriors[7, 2] = 0.9
    hypothesis = Alignment(
        "u",
        1.0,
        phones=[
            Interval("A", 0.1, 0.3),
            Interval("A", 0.5, 0.6),
            Interval("B", 0.7, 0.8),
        ],
    )
    reference = Alignment(
        "u",
        1.0,
        phones=[
            Interval("sil", 0.0, 0.1),
            Interval("A", 0.1, 0.3),
            Interval("A", 0.3, 0.5),
            Interval("B", 0.5, 0.7),
        ],
    )
    result = analyze_utterance(posteriors, path, 0, reference, hypothesis)

    assert result.peak_frames.tolist() == [2, 5, 7]
    assert [p["occurrence"] for p in result.phones] == [0, 1, 2]
    np.testing.assert_allclose(
        [p["peak_rel_pos"] for p in result.phones], [0.75, 1.25, 1.25]
    )
    assert [p["peak_outside"] for p in result.phones] == [False, True, True]
    assert result.stats["argmax_blank_ratio"] == pytest.approx(0.7)
    assert result.stats["viterbi_blank_ratio"] == pytest.approx(0.6)
    assert result.stats["mean_blank_prob"] == pytest.approx(0.8)

    stats = LayerStats()
    stats.add(result)
    stats.add(result)
    summary = stats.summary()
    assert summary["n_frames"] == 20 and summary["n_peaks"] == 6
    assert summary["peak_outside_ratio"] == pytest.approx(2 / 3)
    assert summary["peak_after_ratio"] == pytest.approx(2 / 3)
