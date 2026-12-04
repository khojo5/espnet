"""Frame-level statistics of CTC posteriors and forced-alignment paths.

Shared by the final and intermediate CTC layers: everything here takes one
layer's posteriors and Viterbi path and is independent of the model.

Frame ``t`` of ``T`` frames covers ``[t, t + 1) / frames_per_sec`` seconds with
``frames_per_sec = T / duration``, the mapping that ``ForcedAligner`` uses for
the predicted boundaries, so peaks, paths and boundaries share one time axis.
"""

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

import numpy as np

from espnet2.utils.alignment import SILENCE_LABELS, Alignment, match_units


def token_spans(path: np.ndarray, blank_id: int) -> list[tuple[int, int, int]]:
    """Merge a frame-level CTC path into (token, start, end) frame spans.

    Consecutive identical non-blank frames form one token occurrence, as in
    ``torchaudio.functional.merge_tokens``; end is exclusive.

    Args:
        path: (T,) token id per frame, blanks included.
    """
    spans = []
    start = 0
    for t in range(1, len(path) + 1):
        if t == len(path) or path[t] != path[start]:
            if path[start] != blank_id:
                spans.append((int(path[start]), start, t))
            start = t
    return spans


def occurrence_per_frame(spans: list[tuple[int, int, int]], n_frames: int):
    """Target occurrence index per frame, -1 for blank frames. Returns (T,)."""
    occurrence = np.full(n_frames, -1, dtype=np.int32)  # (T,)
    for k, (_, start, end) in enumerate(spans):
        occurrence[start:end] = k
    return occurrence


@dataclass
class UtteranceAnalysis:
    """One layer's analysis of one utterance."""

    stats: dict
    phones: list[dict]
    peak_frames: np.ndarray  # (K,) peak frame of each target occurrence
    blank_prob_sum: float
    n_argmax_blank: int
    n_viterbi_blank: int


def analyze_utterance(
    posteriors: np.ndarray,
    path: np.ndarray,
    blank_id: int,
    reference: Alignment,
    hypothesis: Alignment,
    *,
    phone_map: Optional[Mapping[str, str]] = None,
    silence_labels: Iterable[str] = SILENCE_LABELS,
) -> UtteranceAnalysis:
    """Blank statistics and per-phone peak positions of one layer.

    Args:
        posteriors: (T, V) CTC posteriors (softmax, without label priors).
        path: (T,) Viterbi token id per frame, blanks included.
        reference: Reference phones on the utterance time axis.
        hypothesis: Post-processed phones; the k-th phone is the k-th token
            occurrence of `path`.
    """
    n_frames = len(posteriors)
    frames_per_sec = n_frames / hypothesis.duration_s
    spans = token_spans(path, blank_id)
    if len(spans) != len(hypothesis.phones or []):
        raise ValueError(f"{hypothesis.utt_id}: path does not match phones")

    # Peak: the frame of the highest posterior of the token within the frames
    # that the Viterbi path assigns to that occurrence.
    peak_frames = np.array(
        [
            start + int(np.argmax(posteriors[start:end, token]))
            for token, start, end in spans
        ],
        dtype=np.int64,
    )  # (K,)

    _, _, pairs = match_units(
        reference.phones,
        hypothesis.phones,
        phone_map=phone_map,
        silence_labels=silence_labels,
    )
    phones = []
    for i, k in pairs:
        ref, hyp = reference.phones[i], hypothesis.phones[k]
        token, start, end = spans[k]
        peak_time = (peak_frames[k] + 0.5) / frames_per_sec
        relative = (peak_time - ref.start) / (ref.end - ref.start)
        phones.append(
            {
                "utt_id": hypothesis.utt_id,
                "occurrence": k,
                "label": hyp.label,
                "word_index": hyp.word_index,
                "ref_start": ref.start,
                "ref_end": ref.end,
                "hyp_start": hyp.start,
                "hyp_end": hyp.end,
                "path_frames": end - start,
                "peak_time": peak_time,
                "peak_prob": float(posteriors[peak_frames[k], token]),
                "peak_rel_pos": relative,
                "peak_outside": bool(relative < 0 or relative > 1),
            }
        )

    argmax = posteriors.argmax(axis=1)  # (T,)
    blank_prob_sum = float(posteriors[:, blank_id].astype(np.float64).sum())
    n_argmax_blank = int(np.sum(argmax == blank_id))
    n_viterbi_blank = int(np.sum(path == blank_id))
    relatives = [p["peak_rel_pos"] for p in phones]
    stats = {
        "utt_id": hypothesis.utt_id,
        "n_frames": n_frames,
        "frame_shift_ms": 1000 / frames_per_sec,
        "mean_blank_prob": blank_prob_sum / n_frames,
        "argmax_blank_ratio": n_argmax_blank / n_frames,
        "viterbi_blank_ratio": n_viterbi_blank / n_frames,
        "n_peaks": len(phones),
        "peak_rel_pos_mean": float(np.mean(relatives)) if phones else None,
        "peak_outside_ratio": (
            float(np.mean([p["peak_outside"] for p in phones])) if phones else None
        ),
    }
    return UtteranceAnalysis(
        stats, phones, peak_frames, blank_prob_sum, n_argmax_blank, n_viterbi_blank
    )


@dataclass
class LayerStats:
    """Corpus statistics pooled over all frames and all matched phones."""

    n_utts: int = 0
    n_frames: int = 0
    blank_prob_sum: float = 0.0
    n_argmax_blank: int = 0
    n_viterbi_blank: int = 0
    peak_rel_pos: list = field(default_factory=list)

    def add(self, analysis: UtteranceAnalysis) -> None:
        self.n_utts += 1
        self.n_frames += analysis.stats["n_frames"]
        self.blank_prob_sum += analysis.blank_prob_sum
        self.n_argmax_blank += analysis.n_argmax_blank
        self.n_viterbi_blank += analysis.n_viterbi_blank
        self.peak_rel_pos.extend(p["peak_rel_pos"] for p in analysis.phones)

    def summary(self) -> dict:
        relatives = np.asarray(self.peak_rel_pos)  # (N,)
        has_peaks = len(relatives) > 0
        return {
            "n_utts": self.n_utts,
            "n_frames": self.n_frames,
            "mean_blank_prob": self.blank_prob_sum / self.n_frames,
            "argmax_blank_ratio": self.n_argmax_blank / self.n_frames,
            "viterbi_blank_ratio": self.n_viterbi_blank / self.n_frames,
            "n_peaks": len(relatives),
            "peak_rel_pos_mean": float(relatives.mean()) if has_peaks else None,
            "peak_rel_pos_median": float(np.median(relatives)) if has_peaks else None,
            "peak_rel_pos_std": float(relatives.std()) if has_peaks else None,
            "peak_before_ratio": float(np.mean(relatives < 0)) if has_peaks else None,
            "peak_after_ratio": float(np.mean(relatives > 1)) if has_peaks else None,
            "peak_outside_ratio": (
                float(np.mean((relatives < 0) | (relatives > 1))) if has_peaks else None
            ),
        }
