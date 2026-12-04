"""Analyze the CTC outputs and forced alignments of every CTC layer.

For the final CTC layer and, with self-conditioned / intermediate CTC, every
intermediate CTC layer (taken from the normal conditioned encoder forward),
or, with ``--interctc-layer-idx``, the given encoder layers of a model without
intermediate CTC (the final CTC head applied to them, without retraining),
this aligns the utterances as ``alignment_inference`` does, scores them as
``alignment_scoring`` does, and writes::

    <output-dir>/
        meta.json                  layers, vocabulary and options
        reference.jsonl            the reference of the analyzed utterances
        <layer>/hyp.jsonl          post-processed alignment of the layer
        <layer>/score/             PBE/WBE/PDUR/WDUR (alignment_scoring)
        stats/summary.csv          one row per layer (statistics and scores)
        stats/per_utterance.csv    one row per (layer, utterance)
        stats/per_phone.csv        one row per (layer, matched reference phone)
        frames/<utt>.npz           posteriors and Viterbi paths to plot
        plots/<utt>.png            ctc_alignment_plot figure of all layers
        plots/<utt>_posterior.png  Viterbi path posteriors (label/blank colored)

Posteriors, argmax and peaks use the softmax output without label priors;
the Viterbi path uses the emissions of the existing alignment (with the label
priors of a label-prior CTC model).
"""

import argparse
import csv
import json
import logging
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from espnet2.bin import alignment_scoring
from espnet2.bin.align import ForcedAligner
from espnet2.bin.alignment_inference import align_phones, load_aligner, read_inputs
from espnet2.bin.ctc_alignment_plot import (
    AnalysisDir,
    plot_path_posteriors,
    plot_utterance,
)
from espnet2.utils.alignment import (
    SILENCE_LABELS,
    atomic_output,
    read_alignments,
    write_alignments,
    write_json,
)
from espnet2.utils.ctc_analysis import LayerStats, analyze_utterance

UTTERANCE_FIELDS = [
    "layer",
    "utt_id",
    "n_frames",
    "frame_shift_ms",
    "mean_blank_prob",
    "argmax_blank_ratio",
    "viterbi_blank_ratio",
    "n_peaks",
    "peak_rel_pos_mean",
    "peak_outside_ratio",
]
PHONE_FIELDS = [
    "layer",
    "utt_id",
    "occurrence",
    "label",
    "word_index",
    "ref_start",
    "ref_end",
    "hyp_start",
    "hyp_end",
    "path_frames",
    "peak_time",
    "peak_prob",
    "peak_rel_pos",
    "peak_outside",
]
SCORE_FIELDS = [
    ("phones", "PBE_ms"),
    ("phones", "PDUR_ref_ms"),
    ("phones", "PDUR_hyp_ms"),
    ("phones", "n_matched"),
    ("words", "WBE_ms"),
    ("words", "WDUR_ref_ms"),
    ("words", "WDUR_hyp_ms"),
]


@torch.no_grad()
def ctc_layer_log_posteriors(
    aligner: ForcedAligner, audio: np.ndarray
) -> dict[str, torch.Tensor]:
    """{layer: (T', V) log posteriors without priors} of every CTC layer.

    The intermediate layers come from the same conditioned encoder forward as
    the final one, so self-conditioning is applied as in training.
    """
    enc, intermediates = aligner.encode(audio)
    ctc = aligner.network.ctc
    outputs = {
        f"layer{index}": ctc.log_softmax(h)[0] for index, h in intermediates or []
    }
    outputs["final"] = ctc.log_softmax(enc)[0]
    return outputs


def set_interctc_layers(aligner: ForcedAligner, layer_idx: list[int]) -> None:
    """Read CTC posteriors from intermediate layers without retraining.

    The encoder returns these layer outputs (after ``after_norm`` with
    pre-norm), and the final CTC head is applied to them. Without
    self-conditioning, the final layer output does not change.
    """
    encoder = aligner.network.encoder
    if not hasattr(encoder, "interctc_layer_idx"):
        raise ValueError(
            f"{type(encoder).__name__} does not support --interctc-layer-idx"
        )
    current = list(encoder.interctc_layer_idx)
    if current:
        if sorted(current) != sorted(layer_idx):
            raise ValueError(
                f"the model already has intermediate CTC layers {current}; "
                "--interctc-layer-idx cannot change them"
            )
        return
    num_blocks = len(encoder.encoders)
    if not all(0 < index < num_blocks for index in layer_idx):
        raise ValueError(f"--interctc-layer-idx must be within 1..{num_blocks - 1}")
    encoder.interctc_layer_idx = sorted(set(layer_idx))


class CsvWriter:
    """CSV rows with undefined values written as NA, as in summary.tsv."""

    def __init__(self, stream, fields: list[str]) -> None:
        self.writer = csv.DictWriter(stream, fields, lineterminator="\n")
        self.writer.writeheader()

    def write(self, row: dict) -> None:
        self.writer.writerow({k: "NA" if v is None else v for k, v in row.items()})


def write_csv(path: Path, fields: list[str], rows) -> None:
    with atomic_output(path) as stream:
        writer = CsvWriter(stream, fields)
        for row in rows:
            writer.write(row)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--wav-scp", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--pronunciations", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--segments", type=Path)
    parser.add_argument("--key-file", type=Path, help="Analyze only these IDs")
    parser.add_argument("--audio-type", choices=["sound", "kaldi_ark"], default="sound")
    parser.add_argument("--input-fs", type=int)
    parser.add_argument("--asr-train-config", type=Path)
    parser.add_argument("--asr-model-file", type=Path)
    parser.add_argument("--model-tag")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--layers",
        nargs="*",
        help="CTC layers to analyze, e.g. layer3 final (default: all)",
    )
    parser.add_argument(
        "--interctc-layer-idx",
        type=int,
        nargs="+",
        help="Also analyze these encoder layers with the final CTC head "
        "(for a model without intermediate CTC; no retraining)",
    )
    parser.add_argument(
        "--plot-utt-ids", nargs="*", default=[], help="Utterances to save and plot"
    )
    parser.add_argument(
        "--num-plot-utts",
        type=int,
        default=3,
        help="Without --plot-utt-ids, plot the first N analyzed utterances",
    )
    parser.add_argument(
        "--phone-map", type=Path, help="JSON mapping for both phone label inventories"
    )
    parser.add_argument("--silence-labels", nargs="*", default=sorted(SILENCE_LABELS))
    return parser


def main(cmd=None) -> None:
    args = get_parser().parse_args(cmd)
    logging.basicConfig(level=logging.INFO)
    if args.input_fs is not None and args.input_fs <= 0:
        raise ValueError("--input-fs must be positive")
    if args.num_plot_utts < 0:
        raise ValueError("--num-plot-utts must not be negative")
    phone_map = alignment_scoring.read_phone_map(args.phone_map)
    reference = read_alignments(args.reference)
    aligner = load_aligner(args)
    if args.interctc_layer_idx:
        set_interctc_layers(aligner, args.interctc_layer_idx)
    blank_id = aligner.network.blank_id
    out = args.output_dir

    layers = None
    stats: dict[str, LayerStats] = {}
    hypotheses: dict[str, list] = {}
    references = []
    plot_ids = list(args.plot_utt_ids)
    with ExitStack() as stack:
        utterance_csv = CsvWriter(
            stack.enter_context(atomic_output(out / "stats/per_utterance.csv")),
            UTTERANCE_FIELDS,
        )
        phone_csv = CsvWriter(
            stack.enter_context(atomic_output(out / "stats/per_phone.csv")),
            PHONE_FIELDS,
        )
        for item in read_inputs(args, aligner):
            if item.uid not in reference:
                raise ValueError(f"{item.uid}: no reference")
            references.append(reference[item.uid])
            if not args.plot_utt_ids and len(plot_ids) < args.num_plot_utts:
                plot_ids.append(item.uid)

            outputs = ctc_layer_log_posteriors(aligner, item.audio)
            if layers is None:
                layers = args.layers or list(outputs)
                if set(layers) - outputs.keys():
                    raise ValueError(f"--layers must be within {list(outputs)}")
                stats = {layer: LayerStats() for layer in layers}
                hypotheses = {layer: [] for layer in layers}

            frames = {}
            texts = [" ".join(phones) for phones in item.pronunciations]
            for layer in layers:
                log_posteriors = outputs[layer]  # (T', V)
                # (T', V)
                emissions = aligner.apply_prior(log_posteriors).cpu().numpy()
                hypothesis = align_phones(aligner, *item, emissions=emissions)
                ids, _ = aligner.targets(texts, len(emissions))
                path = aligner.viterbi(emissions, ids)[0].numpy()  # (T',)
                posteriors = log_posteriors.exp().cpu().numpy()  # (T', V)
                analysis = analyze_utterance(
                    posteriors,
                    path,
                    blank_id,
                    reference[item.uid],
                    hypothesis,
                    phone_map=phone_map,
                    silence_labels=args.silence_labels,
                )
                stats[layer].add(analysis)
                hypotheses[layer].append(hypothesis)
                utterance_csv.write({"layer": layer, **analysis.stats})
                for row in analysis.phones:
                    phone_csv.write({"layer": layer, **row})
                if item.uid in plot_ids:
                    frames[f"{layer}.posterior"] = posteriors.astype(np.float16)
                    frames[f"{layer}.path"] = path.astype(np.int32)
                    frames[f"{layer}.peak_frames"] = analysis.peak_frames
            if frames:
                (out / "frames").mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out / "frames" / f"{item.uid}.npz", **frames)

    if missing := set(args.plot_utt_ids) - {r.utt_id for r in references}:
        logging.warning("Plot IDs not analyzed: %s", sorted(missing))
    write_alignments(out / "reference.jsonl", references)

    summary_rows = []
    for layer in layers:
        write_alignments(out / layer / "hyp.jsonl", hypotheses[layer])
        alignment_scoring.main(
            [
                "--reference",
                str(out / "reference.jsonl"),
                "--hypothesis",
                str(out / layer / "hyp.jsonl"),
                "--output-dir",
                str(out / layer / "score"),
                "--silence-labels",
                *args.silence_labels,
                *(["--phone-map", str(args.phone_map)] if args.phone_map else []),
            ]
        )
        with (out / layer / "score/summary.json").open(encoding="utf-8") as stream:
            score = json.load(stream)
        summary_rows.append(
            {
                "layer": layer,
                **stats[layer].summary(),
                **{name: score[tier][name] for tier, name in SCORE_FIELDS},
            }
        )
    write_csv(out / "stats/summary.csv", list(summary_rows[0]), summary_rows)

    configuration = {
        k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
    }
    write_json(
        out / "meta.json",
        {
            "layers": layers,
            "token_list": list(aligner.network.token_list),
            "blank_id": blank_id,
            "label_prior": hasattr(aligner.network.ctc, "apply_prior"),
            "plot_utt_ids": [u for u in plot_ids if (out / f"frames/{u}.npz").exists()],
            "configuration": configuration,
        },
    )

    analysis_dir = AnalysisDir("", out)
    for uid in analysis_dir.meta["plot_utt_ids"]:
        plot_utterance(
            analysis_dir.panels(uid),
            reference[uid],
            out / "plots" / f"{uid}.png",
            silence_labels=args.silence_labels,
        )
        plot_path_posteriors(
            analysis_dir.panels(uid),
            reference[uid],
            out / "plots" / f"{uid}_posterior.png",
            silence_labels=args.silence_labels,
        )
    logging.info("Wrote the analysis of %d utterances to %s", len(references), out)


if __name__ == "__main__":
    main()
