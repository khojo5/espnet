import csv
import json

import numpy as np
import soundfile

from espnet2.utils.alignment import Alignment, Interval, read_alignments


def test_intermediate_layers_of_self_conditioned_ctc_end_to_end(tmp_path):
    import torch

    from espnet2.bin import alignment_inference
    from espnet2.bin import ctc_alignment_analysis as analysis
    from espnet2.bin import ctc_alignment_plot
    from espnet2.tasks.asr import ASRTask

    tokens = tmp_path / "tokens.txt"
    tokens.write_text("<blank>\nAA1\nB\n<unk>\n<sos/eos>\n")
    ASRTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "model"),
            "--token_list",
            str(tokens),
            "--token_type",
            "phn",
            "--encoder",
            "conformer",
            "--encoder_conf",
            "{output_size: 8, attention_heads: 2, linear_units: 8, num_blocks: 3, "
            "interctc_layer_idx: [1, 2], interctc_use_conditioning: true}",
            "--model_conf",
            "{ctc_weight: 1.0, interctc_weight: 0.5}",
        ]
    )
    config = tmp_path / "model/config.yaml"
    model, _ = ASRTask.build_model_from_file(config, None)
    checkpoint = tmp_path / "checkpoint.pth"
    torch.save(model.state_dict(), checkpoint)

    wav = tmp_path / "audio.wav"
    rng = np.random.default_rng(0)
    soundfile.write(wav, rng.normal(scale=0.1, size=16000), 16000)
    (tmp_path / "wav.scp").write_text(f"u {wav}\n")
    (tmp_path / "text").write_text("u A B\n")
    (tmp_path / "pron.jsonl").write_text(
        json.dumps({"utt_id": "u", "words": ["A", "B"], "phones": [["AA1"], ["B"]]})
        + "\n"
    )
    phones = [Interval("sil", 0, 0.2), Interval("AA1", 0.2, 0.5), Interval("B", 0.5, 1)]
    words = [Interval("A", 0.2, 0.5), Interval("B", 0.5, 1)]
    reference = Alignment("u", 1.0, words=words, phones=phones)
    (tmp_path / "ref.jsonl").write_text(
        json.dumps(
            {
                "utt_id": "u",
                "duration_s": 1.0,
                "words": [vars(w) for w in reference.words],
                "phones": [vars(p) for p in reference.phones],
            }
        )
        + "\n"
    )
    data = [
        "--wav-scp",
        str(tmp_path / "wav.scp"),
        "--text",
        str(tmp_path / "text"),
        "--pronunciations",
        str(tmp_path / "pron.jsonl"),
        "--asr-train-config",
        str(config),
        "--asr-model-file",
        str(checkpoint),
    ]
    out = tmp_path / "analysis"
    analysis.main(
        data + ["--reference", str(tmp_path / "ref.jsonl"), "--output-dir", str(out)]
    )
    alignment_inference.main(data + ["--output", str(tmp_path / "hyp.jsonl")])

    layers = ["layer1", "layer2", "final"]
    assert json.loads((out / "meta.json").read_text())["layers"] == layers
    with (out / "stats/summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["layer"] for row in rows] == layers
    assert all(row["n_peaks"] == "2" and row["PBE_ms"] != "NA" for row in rows)
    # The final layer reproduces the existing inference exactly.
    assert read_alignments(out / "final/hyp.jsonl") == read_alignments(
        tmp_path / "hyp.jsonl"
    )
    assert (out / "plots/u.png").stat().st_size > 0

    ctc_alignment_plot.main(
        ["--input", f"a={out}", "--input", f"b={out}", "--layers", "layer1"]
        + ["--output-dir", str(tmp_path / "compare"), "--peak-hist"]
    )
    assert (tmp_path / "compare/u.png").exists()
    assert (tmp_path / "compare/u_posterior.png").stat().st_size > 0
    assert (out / "plots/u_posterior.png").stat().st_size > 0
    assert (tmp_path / "compare/peak_rel_pos_hist.png").exists()


def test_blank_classes_separates_blanks_inside_and_between_words():
    import numpy as np

    from espnet2.bin.ctc_alignment_plot import (
        INNER_BLANK,
        LABEL,
        OUTER_BLANK,
        blank_classes,
    )

    inner, label, outer = INNER_BLANK, LABEL, OUTER_BLANK

    # Tokens: 1 2 (word 0), 2 (word 1, a repeated token after a blank)
    path = np.array([0, 1, 1, 0, 2, 0, 0, 2, 0])  # (T,)
    expected = [outer, label, label, inner, label, outer, outer, label, outer]
    assert blank_classes(path, 0, [0, 0, 1]).tolist() == expected
    # Without word indices, every blank between tokens is inside a word.
    expected[5:7] = [inner, inner]
    assert blank_classes(path, 0, [None] * 3).tolist() == expected


def _plain_ctc_model(tmp_path, encoder_conf):
    import torch

    from espnet2.tasks.asr import ASRTask

    tokens = tmp_path / "tokens.txt"
    tokens.write_text("<blank>\nAA1\nB\n<unk>\n<sos/eos>\n")
    ASRTask.main(
        cmd=[
            "--dry_run",
            "true",
            "--output_dir",
            str(tmp_path / "model"),
            "--token_list",
            str(tokens),
            "--token_type",
            "phn",
            "--encoder",
            "conformer",
            "--encoder_conf",
            "{output_size: 8, attention_heads: 2, linear_units: 8, num_blocks: 3"
            + encoder_conf
            + "}",
            "--model_conf",
            "{ctc_weight: 1.0}",
        ]
    )
    config = tmp_path / "model/config.yaml"
    model, _ = ASRTask.build_model_from_file(config, None)
    checkpoint = tmp_path / "checkpoint.pth"
    torch.save(model.state_dict(), checkpoint)
    return config, checkpoint


def test_interctc_layer_idx_reads_intermediate_layers_without_retraining(tmp_path):
    import pytest
    import torch

    from espnet2.bin import ctc_alignment_analysis as analysis
    from espnet2.bin.align import ForcedAligner

    config, checkpoint = _plain_ctc_model(tmp_path, "")
    aligner = ForcedAligner(
        asr_train_config=str(config), asr_model_file=str(checkpoint), ctc_weight=1.0
    )
    audio = np.random.default_rng(0).normal(scale=0.1, size=16000).astype(np.float32)
    original = analysis.ctc_layer_log_posteriors(aligner, audio)
    assert list(original) == ["final"]

    with pytest.raises(ValueError, match="within"):
        analysis.set_interctc_layers(aligner, [3])
    analysis.set_interctc_layers(aligner, [2, 1])
    outputs = analysis.ctc_layer_log_posteriors(aligner, audio)
    assert list(outputs) == ["layer1", "layer2", "final"]
    torch.testing.assert_close(outputs["final"], original["final"])

    encoder = aligner.network.encoder
    with torch.no_grad():
        speech = torch.tensor(audio)[None]  # (1, S)
        feats, lengths = aligner.network._extract_feats(
            speech, torch.tensor([speech.size(1)])
        )
        feats, _ = aligner.network.normalize(feats, lengths)
        xs, masks = encoder.embed(feats, None)
        xs, masks = encoder.encoders[0](xs, masks)
        h = encoder.after_norm(xs[0])  # (1, T', D)
    torch.testing.assert_close(outputs["layer1"], aligner.network.ctc.log_softmax(h)[0])


def test_interctc_layer_idx_cannot_change_self_conditioned_layers(tmp_path):
    import pytest

    from espnet2.bin import ctc_alignment_analysis as analysis
    from espnet2.bin.align import ForcedAligner

    config, checkpoint = _plain_ctc_model(
        tmp_path, ", interctc_layer_idx: [1], interctc_use_conditioning: true"
    )
    aligner = ForcedAligner(
        asr_train_config=str(config), asr_model_file=str(checkpoint), ctc_weight=1.0
    )
    analysis.set_interctc_layers(aligner, [1])
    with pytest.raises(ValueError, match="cannot change"):
        analysis.set_interctc_layers(aligner, [2])
