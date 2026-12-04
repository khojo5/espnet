"""Plot CTC posteriors and alignments saved by ctc_alignment_analysis.

For each utterance, one figure stacks on a shared time axis (seconds):

* the reference phones,
* and for each (model, layer): the CTC posterior heatmap with the Viterbi path
  overlaid, the frame-wise argmax labels, the Viterbi path (blanks included,
  before post-processing) with the peak of each phone, and the post-processed
  phone boundaries.

A second figure, ``<utt>_posterior.png``, shows the posterior of the Viterbi
path per frame for each (model, layer), as in Fig. 1 of Huang et al., "Less
peaky and more accurate CTC forced alignment by label priors" (2024): label
frames are orange bars, blanks between phones of the same word are white, and
the other blanks (between words, before/after speech) are light cyan.

Several analysis directories (models) can be compared on the same utterances::

    python -m espnet2.bin.ctc_alignment_plot \\
        --input ctc=exp/ctc_analysis/ctc/test_clean \\
        --input prior=exp/ctc_analysis/prior0.3/test_clean \\
        --utt-ids 1089-134686-0000 --output-dir exp/ctc_analysis/compare
"""

import argparse
import csv
import json
import logging
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from espnet2.utils.alignment import SILENCE_LABELS, Alignment, read_alignments
from espnet2.utils.ctc_analysis import token_spans

BLANK_COLOR = "#d9d9d9"
PHONE_COLORS = ("#9ecae1", "#fdd0a2")


@dataclass
class Panel:
    """One (model, layer) of one utterance."""

    title: str
    posteriors: np.ndarray  # (T, V) without label priors
    path: np.ndarray  # (T,) Viterbi token ids, blanks included
    peak_frames: np.ndarray  # (K,) peak frame per target occurrence
    hypothesis: Alignment
    token_list: list[str]
    blank_id: int


class AnalysisDir:
    """Outputs of ctc_alignment_analysis for one model and one data set."""

    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        self.path = Path(path)
        with (self.path / "meta.json").open(encoding="utf-8") as stream:
            self.meta = json.load(stream)
        self.reference = read_alignments(self.path / "reference.jsonl")
        self._hypotheses: dict[str, dict[str, Alignment]] = {}

    @property
    def layers(self) -> list[str]:
        return self.meta["layers"]

    def frame_ids(self) -> list[str]:
        return [p.stem for p in sorted((self.path / "frames").glob("*.npz"))]

    def hypotheses(self, layer: str) -> dict[str, Alignment]:
        if layer not in self._hypotheses:
            self._hypotheses[layer] = read_alignments(self.path / layer / "hyp.jsonl")
        return self._hypotheses[layer]

    def panels(self, uid: str, layers: Optional[list[str]] = None) -> list[Panel]:
        frames_path = self.path / "frames" / f"{uid}.npz"
        if not frames_path.exists():
            raise FileNotFoundError(
                f"{frames_path}: rerun the analysis with this ID in --plot-utt-ids"
            )
        frames = np.load(frames_path)
        panels = []
        for layer in layers or self.layers:
            if layer not in self.layers:
                logging.warning("%s has no layer %s", self.path, layer)
                continue
            title = f"{self.name}: {layer}" if self.name else layer
            panels.append(
                Panel(
                    title,
                    frames[f"{layer}.posterior"].astype(np.float32),
                    frames[f"{layer}.path"],
                    frames[f"{layer}.peak_frames"],
                    self.hypotheses(layer)[uid],
                    self.meta["token_list"],
                    self.meta["blank_id"],
                )
            )
        return panels


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """(label, start, end) of runs of equal consecutive labels. labels: (T,)"""
    runs, start = [], 0
    for t in range(1, len(labels) + 1):
        if t == len(labels) or labels[t] != labels[start]:
            runs.append((int(labels[start]), start, t))
            start = t
    return runs


def _draw_tier(ax, segments, name: str) -> None:
    """segments: (start_s, end_s, label, kind) with kind blank/silence/phone."""
    phone_index = 0
    for start, end, label, kind in segments:
        if kind == "blank":
            color, hatch, text_color = BLANK_COLOR, None, None
        elif kind == "silence":
            color, hatch, text_color = "white", "//", "gray"
        else:
            color = PHONE_COLORS[phone_index % 2]
            hatch, text_color = None, "black"
            phone_index += 1
        ax.axvspan(
            start, end, color=color, hatch=hatch, ec="gray", lw=0.3, ymin=0, ymax=1
        )
        if text_color is not None:
            ax.text(
                (start + end) / 2,
                0.5,
                label,
                ha="center",
                va="center",
                fontsize=6,
                color=text_color,
                clip_on=True,
            )
    ax.set_yticks([])
    ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=7)


def _frame_segments(labels, frames_per_sec, token_list, blank_id):
    """Tier segments of a frame-level label sequence, blank runs included."""
    return [
        (
            start / frames_per_sec,
            end / frames_per_sec,
            token_list[label],
            "blank" if label == blank_id else "phone",
        )
        for label, start, end in _runs(labels)
    ]


def _reference_segments(reference: Alignment, silence: set[str]):
    return [
        (
            p.start,
            p.end,
            p.label,
            "silence" if p.label.lower() in silence else "phone",
        )
        for p in reference.phones or []
    ]


OUTER_BLANK, INNER_BLANK, LABEL = 0, 1, 2
FRAME_COLORS = {OUTER_BLANK: "#b2ebef", INNER_BLANK: "white", LABEL: "#fc8d59"}


def blank_classes(
    path: np.ndarray, blank_id: int, word_indices: list[Optional[int]]
) -> np.ndarray:
    """Classify each frame as a label, a blank inside a word, or another blank.

    A blank run between two token occurrences of the same word is INNER_BLANK;
    blanks between words or before/after all tokens are OUTER_BLANK. Without a
    word index, a blank run between two tokens counts as inside a word.

    Args:
        path: (T,) Viterbi token id per frame, blanks included.
        word_indices: Word index of each token occurrence of `path`.

    Returns:
        (T,) OUTER_BLANK, INNER_BLANK or LABEL per frame.
    """
    spans = token_spans(path, blank_id)
    if len(spans) != len(word_indices):
        raise ValueError("word_indices must have one entry per token occurrence")
    classes = np.full(len(path), OUTER_BLANK, dtype=np.int64)  # (T,)
    for k, (_, start, end) in enumerate(spans):
        classes[start:end] = LABEL
        if k == 0:
            continue
        prev, cur = word_indices[k - 1], word_indices[k]
        if prev is None or cur is None or prev == cur:
            classes[spans[k - 1][2] : start] = INNER_BLANK
    return classes


def _heatmap_rows(panel: Panel, vocabulary: str) -> list[int]:
    """Blank first, then all tokens or the target phones in order of appearance."""
    blank = panel.blank_id
    if vocabulary == "all":
        return [blank] + [i for i in range(len(panel.token_list)) if i != blank]
    rows = [blank]
    for token, _, _ in token_spans(panel.path, blank):
        if token not in rows:
            rows.append(token)
    return rows


def plot_utterance(
    panels: list[Panel],
    reference: Alignment,
    output: Path,
    *,
    vocabulary: str = "utterance",
    time_range: Optional[tuple[float, float]] = None,
    silence_labels=SILENCE_LABELS,
) -> None:
    """Stack the reference and every panel of one utterance in one PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    silence = {label.lower() for label in silence_labels}
    start_s, end_s = time_range or (0.0, reference.duration_s)
    n_rows = max((len(_heatmap_rows(p, vocabulary)) for p in panels), default=0)
    tier_h, heat_h, title_h = 0.35, max(2.2, 0.1 * n_rows), 0.3
    # Per panel: title spacer, heatmap, argmax, Viterbi and estimated tiers.
    ratios = [tier_h] + [title_h, heat_h, tier_h, tier_h, tier_h] * len(panels)
    width = float(np.clip((end_s - start_s) * 2.5, 10, 60))
    fig, axes = plt.subplots(
        len(ratios),
        1,
        sharex=True,
        figsize=(width, sum(ratios) + 0.5),
        gridspec_kw={"height_ratios": ratios, "hspace": 0.08},
        squeeze=False,
    )
    axes = axes[:, 0]
    _draw_tier(axes[0], _reference_segments(reference, silence), "reference")
    boundaries = sorted(
        {
            t
            for p in reference.phones or []
            if p.label.lower() not in silence
            for t in (p.start, p.end)
        }
    )

    for n, panel in enumerate(panels):
        title_ax, heat, argmax_ax, path_ax, hyp_ax = axes[1 + 5 * n : 6 + 5 * n]
        n_frames = len(panel.posteriors)
        frames_per_sec = n_frames / panel.hypothesis.duration_s
        tokens = panel.token_list
        blank = panel.blank_id

        rows = _heatmap_rows(panel, vocabulary)
        row_of = {token: r for r, token in enumerate(rows)}
        heat.imshow(
            panel.posteriors[:, rows].T,  # (R, T)
            aspect="auto",
            origin="upper",
            interpolation="nearest",
            cmap="viridis",
            vmin=0,
            vmax=1,
            extent=(0, n_frames / frames_per_sec, len(rows) - 0.5, -0.5),
        )
        centers = (np.arange(n_frames) + 0.5) / frames_per_sec  # (T,)
        on_path = np.array([row_of.get(int(t), -1) for t in panel.path])  # (T,)
        is_blank = panel.path == blank
        heat.scatter(centers[is_blank], on_path[is_blank], s=2, c="white", lw=0)
        heat.scatter(centers[~is_blank], on_path[~is_blank], s=3, c="red", lw=0)
        heat.set_yticks(range(len(rows)))
        heat.set_yticklabels([tokens[t] for t in rows], fontsize=5)
        argmax = panel.posteriors.argmax(axis=1)  # (T,)
        title_ax.axis("off")
        title_ax.text(
            0,
            0,
            f"{panel.title}   mean P(blank)={panel.posteriors[:, blank].mean():.3f}"
            f"   argmax blank={np.mean(argmax == blank):.3f}"
            f"   Viterbi blank={np.mean(is_blank):.3f}",
            fontsize=8,
            transform=title_ax.transAxes,
        )

        _draw_tier(
            argmax_ax,
            _frame_segments(argmax, frames_per_sec, tokens, blank),
            "argmax",
        )
        _draw_tier(
            path_ax,
            _frame_segments(panel.path, frames_per_sec, tokens, blank),
            "Viterbi",
        )
        path_ax.plot(
            (panel.peak_frames + 0.5) / frames_per_sec,
            np.full(len(panel.peak_frames), 0.92),
            "v",
            ms=3,
            color="black",
        )
        _draw_tier(
            hyp_ax,
            [(p.start, p.end, p.label, "phone") for p in panel.hypothesis.phones],
            "estimated",
        )

    for ax in axes:
        if not ax.axison:
            continue
        for t in boundaries:
            ax.axvline(t, color="black", lw=0.4, ls="--", alpha=0.5)
    axes[-1].set_xlim(start_s, end_s)
    axes[-1].set_xlabel("time [s]")
    axes[0].set_title(reference.utt_id, fontsize=9, loc="left")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_path_posteriors(
    panels: list[Panel],
    reference: Alignment,
    output: Path,
    *,
    time_range: Optional[tuple[float, float]] = None,
    silence_labels=SILENCE_LABELS,
) -> None:
    """Posterior of the Viterbi path per frame (Huang et al. 2024, Fig. 1).

    Label frames are orange bars; blanks inside a word are white and the other
    blanks are light cyan. The reference transcript of the whole utterance is
    shown on top.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    silence = {label.lower() for label in silence_labels}
    start_s, end_s = time_range or (0.0, reference.duration_s)
    ratios = [0.35] + [1.2] * len(panels)
    width = float(np.clip((end_s - start_s) * 2.5, 10, 60))
    fig, axes = plt.subplots(
        len(ratios),
        1,
        sharex=True,
        figsize=(width, sum(ratios) + 0.8),
        gridspec_kw={"height_ratios": ratios, "hspace": 0.35},
        squeeze=False,
    )
    axes = axes[:, 0]
    _draw_tier(axes[0], _reference_segments(reference, silence), "reference")
    boundaries = sorted(
        {
            t
            for p in reference.phones or []
            if p.label.lower() not in silence
            for t in (p.start, p.end)
        }
    )

    for ax, panel in zip(axes[1:], panels):
        n_frames = len(panel.posteriors)
        frames_per_sec = n_frames / panel.hypothesis.duration_s
        classes = blank_classes(
            panel.path,
            panel.blank_id,
            [p.word_index for p in panel.hypothesis.phones or []],
        )  # (T,)
        for kind, start, end in _runs(classes):
            if kind == LABEL:
                # Above the bar of a label frame stays white
                continue
            ax.axvspan(
                start / frames_per_sec,
                end / frames_per_sec,
                color=FRAME_COLORS[kind],
                lw=0,
            )
        probs = panel.posteriors[np.arange(n_frames), panel.path]  # (T,)
        is_label = classes == LABEL  # (T,)
        ax.bar(
            np.flatnonzero(is_label) / frames_per_sec,
            probs[is_label],
            width=1 / frames_per_sec,
            align="edge",
            color=FRAME_COLORS[LABEL],
            ec="#d95f0e",
            lw=0.3,
        )
        for token, start, end in token_spans(panel.path, panel.blank_id):
            ax.text(
                (start + end) / 2 / frames_per_sec,
                0.03,
                panel.token_list[token],
                ha="center",
                va="bottom",
                fontsize=6,
                clip_on=True,
            )
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(axis="y", labelsize=6)
        ax.grid(axis="y", color="gray", lw=0.4, alpha=0.5)
        ax.set_ylabel("posterior", fontsize=7)
        ax.set_title(
            f"{panel.title}   Viterbi blank={np.mean(~is_label):.3f}",
            fontsize=8,
            loc="left",
        )

    for ax in axes:
        for t in boundaries:
            ax.axvline(t, color="black", lw=0.4, ls="--", alpha=0.5)
    axes[-1].set_xlim(start_s, end_s)
    axes[-1].set_xlabel("time [s]")
    axes[0].set_title(reference.utt_id, fontsize=9, loc="left")
    words = [w.label for w in reference.words or [] if w.label]
    if words:
        transcript = textwrap.fill(
            f'Transcript: "{" ".join(words)}"', width=int(width * 12)
        )
        fig.suptitle(transcript, fontsize=10, y=1.0, va="bottom")
    axes[0].legend(
        handles=[
            Patch(color=FRAME_COLORS[LABEL], label="label"),
            Patch(fc=FRAME_COLORS[INNER_BLANK], ec="gray", label="blank in word"),
            Patch(color=FRAME_COLORS[OUTER_BLANK], label="other blank"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1),
        ncol=3,
        fontsize=7,
        frameon=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_peak_histograms(
    inputs: list[AnalysisDir], layers: Optional[list[str]], output: Path
) -> None:
    """Histogram of the relative peak position of each (model, layer)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = np.linspace(-1, 2, 61)
    fig, ax = plt.subplots(figsize=(8, 4))
    for analysis in inputs:
        values = {}
        with (analysis.path / "stats/per_phone.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                values.setdefault(row["layer"], []).append(float(row["peak_rel_pos"]))
        for layer in layers or analysis.layers:
            if layer not in values:
                continue
            relatives = np.clip(values[layer], bins[0], bins[-1])  # (N,)
            label = f"{analysis.name}: {layer}" if analysis.name else layer
            ax.hist(relatives, bins=bins, density=True, histtype="step", label=label)
    ax.axvspan(0, 1, color="gray", alpha=0.1)
    ax.set_xlabel(
        "peak position relative to the reference phone "
        "(0=start, 1=end; clipped to [-1, 2])"
    )
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="NAME=DIR",
        help="Analysis directory of one model; repeat to compare models",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--utt-ids", nargs="*", help="Default: utterances saved in every input"
    )
    parser.add_argument("--num-utts", type=int, default=3)
    parser.add_argument("--layers", nargs="*", help="Default: all saved layers")
    parser.add_argument(
        "--vocabulary",
        choices=["utterance", "all"],
        default="utterance",
        help="Heatmap rows: blank and the utterance's phones, or all tokens",
    )
    parser.add_argument("--time-range", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument(
        "--peak-hist", action="store_true", help="Also plot peak_rel_pos_hist.png"
    )
    return parser


def main(cmd=None) -> None:
    args = get_parser().parse_args(cmd)
    logging.basicConfig(level=logging.INFO)
    inputs = []
    for value in args.input:
        name, sep, path = value.partition("=")
        if not sep or not name:
            raise ValueError(f"--input must be NAME=DIR: {value}")
        inputs.append(AnalysisDir(name, Path(path)))

    if args.utt_ids:
        utt_ids = args.utt_ids
    else:
        common = set.intersection(*(set(a.frame_ids()) for a in inputs))
        utt_ids = [u for u in inputs[0].meta["plot_utt_ids"] if u in common]
        utt_ids = utt_ids[: args.num_utts]
    for uid in utt_ids:
        panels = [p for a in inputs for p in a.panels(uid, args.layers)]
        output = args.output_dir / f"{uid}.png"
        plot_utterance(
            panels,
            inputs[0].reference[uid],
            output,
            vocabulary=args.vocabulary,
            time_range=args.time_range,
        )
        logging.info("Wrote %s", output)
        output = args.output_dir / f"{uid}_posterior.png"
        plot_path_posteriors(
            panels, inputs[0].reference[uid], output, time_range=args.time_range
        )
        logging.info("Wrote %s", output)
    if args.peak_hist:
        plot_peak_histograms(
            inputs, args.layers, args.output_dir / "peak_rel_pos_hist.png"
        )


if __name__ == "__main__":
    main()
