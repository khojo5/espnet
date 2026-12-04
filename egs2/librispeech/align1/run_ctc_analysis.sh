#!/usr/bin/env bash
set -euo pipefail

# Analyze the CTC outputs of several models at once, then compare them.
#   Stage 1: espnet2.bin.ctc_alignment_analysis for every model
#   Stage 2: comparison plots (final layer of every model, all layers of each model)
#   Stage 3: one summary table of every (model, layer)
#
# cd egs2/librispeech/align1
# ./run_ctc_analysis.sh --device cuda --num-utts 100 \
#     --plot-utt-ids "1089-134686-0000 1089-134686-0001"
#
# Results: ${output_root}/<set>/summary.csv, ${output_root}/<set>/compare/,
# and ${output_root}/<set>/<model>/ (see README.md).

stage=1
stop_stage=3
test_sets="test_clean"
data_root=../asr1/data
reference_root=data/reference
output_root=exp/ctc_analysis
# Space-separated NAME=ASR_EXP_DIR; each directory needs config.yaml and ${model_file}
models="ctc=../asr1/exp/asr_train_asr_conformer_raw_en_word_sp
prior0.1=../asr1/exp/asr_conformer-ctc_prior0.1
prior0.3=../asr1/exp/asr_conformer-ctc_prior
inter=../asr1/exp/asr_conformer-ctc_inter
sc=../asr1/exp/asr_conformer-ctc_sc"
model_file=valid.cer_ctc.best.pth
# Models (NAMEs) whose intermediate layers are also analyzed; the others are
# analyzed at the final layer only. A model without intermediate CTC gets the
# final CTC head applied to ${interctc_layer_idx} (no retraining); a model with
# intermediate CTC (e.g. SC-CTC) must have been trained with the same layers.
interctc_models="ctc prior0.1 inter sc"
interctc_layer_idx="3 6 9"
num_utts=0         # Analyze the first N utterances of each set (0: all)
plot_utt_ids=      # Utterances to plot (default: the first ${num_plot_utts})
num_plot_utts=3
time_range=        # Time range of the plots in seconds, e.g. "0 3"
device=cuda

. utils/parse_options.sh
if [ "$#" -ne 0 ]; then
    echo "Use named options; see README.md" >&2
    exit 2
fi
if ! [[ ${stage} =~ ^[123]$ && ${stop_stage} =~ ^[123]$ ]] || \
    [ "${stage}" -gt "${stop_stage}" ]; then
    echo "Invalid stage range (1=analysis, 2=plot, 3=summary)" >&2
    exit 2
fi
for model in ${models}; do
    if [[ ${model} != ?*=?* ]]; then
        echo "--models must be space-separated NAME=ASR_EXP_DIR: ${model}" >&2
        exit 2
    fi
done
for name in ${interctc_models}; do
    if [[ " ${models} " != *[[:space:]]"${name}="* ]]; then
        echo "--interctc-models must be NAMEs in --models: ${name}" >&2
        exit 2
    fi
done
. ./path.sh

plot_options=(--num-utts "${num_plot_utts}")
if [ -n "${plot_utt_ids}" ]; then
    # shellcheck disable=SC2206
    plot_options=(--utt-ids ${plot_utt_ids})
fi
if [ -n "${time_range}" ]; then
    # shellcheck disable=SC2206
    plot_options+=(--time-range ${time_range})
fi

for dset in ${test_sets}; do
    set_dir=${output_root}/${dset}

    if [ "${stage}" -le 1 ] && [ "${stop_stage}" -ge 1 ]; then
        key_file=${reference_root}/${dset}.keys
        if [ "${num_utts}" -gt 0 ]; then
            mkdir -p "${set_dir}"
            head -n "${num_utts}" "${key_file}" > "${set_dir}/keys"
            key_file=${set_dir}/keys
        fi
        analysis_plot_options=(--num-plot-utts "${num_plot_utts}")
        if [ -n "${plot_utt_ids}" ]; then
            # shellcheck disable=SC2206
            analysis_plot_options=(--plot-utt-ids ${plot_utt_ids})
        fi
        for model in ${models}; do
            name=${model%%=*}
            exp_dir=${model#*=}
            layer_options=(--layers final)
            if [[ " ${interctc_models} " == *" ${name} "* ]]; then
                # shellcheck disable=SC2206
                layer_options=(--interctc-layer-idx ${interctc_layer_idx})
            fi
            echo "Stage 1: analyzing ${name} (${exp_dir}) on ${dset}"
            mkdir -p "${set_dir}/${name}"
            python -m espnet2.bin.ctc_alignment_analysis \
                --wav-scp "${data_root}/${dset}/wav.scp" \
                --text "${data_root}/${dset}/text" \
                --pronunciations "${reference_root}/${dset}.pronunciations.jsonl" \
                --reference "${reference_root}/${dset}.jsonl" \
                --key-file "${key_file}" \
                --asr-train-config "${exp_dir}/config.yaml" \
                --asr-model-file "${exp_dir}/${model_file}" \
                --device "${device}" \
                --output-dir "${set_dir}/${name}" \
                "${layer_options[@]}" \
                "${analysis_plot_options[@]}" \
                2>&1 | tee "${set_dir}/${name}/analysis.log"
        done
    fi

    if [ "${stage}" -le 2 ] && [ "${stop_stage}" -ge 2 ]; then
        inputs=()
        for model in ${models}; do
            inputs+=(--input "${model%%=*}=${set_dir}/${model%%=*}")
        done
        echo "Stage 2: plotting ${set_dir}/compare/final"
        python -m espnet2.bin.ctc_alignment_plot "${inputs[@]}" \
            --layers final --output-dir "${set_dir}/compare/final" \
            --peak-hist "${plot_options[@]}"
        for model in ${models}; do
            name=${model%%=*}
            n_layers=$(python -c 'import json, sys; print(len(json.load(open(sys.argv[1]))["layers"]))' \
                "${set_dir}/${name}/meta.json")
            if [ "${n_layers}" -gt 1 ]; then
                echo "Stage 2: plotting ${set_dir}/compare/${name}_layers"
                python -m espnet2.bin.ctc_alignment_plot \
                    --input "${name}=${set_dir}/${name}" \
                    --output-dir "${set_dir}/compare/${name}_layers" \
                    --peak-hist "${plot_options[@]}"
            fi
        done
    fi

    if [ "${stage}" -le 3 ] && [ "${stop_stage}" -ge 3 ]; then
        echo "Stage 3: writing ${set_dir}/summary.csv"
        summaries=()
        for model in ${models}; do
            summaries+=("${model%%=*}=${set_dir}/${model%%=*}/stats/summary.csv")
        done
        python - "${set_dir}/summary.csv" "${summaries[@]}" <<'EOF'
import csv
import sys

rows = []
for item in sys.argv[2:]:
    name, path = item.split("=", 1)
    with open(path, encoding="utf-8") as stream:
        rows += [{"model": name, **row} for row in csv.DictReader(stream)]
with open(sys.argv[1], "w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

columns = [
    ("model", "model"),
    ("layer", "layer"),
    ("n_utts", "utts"),
    ("mean_blank_prob", "P(blank)"),
    ("argmax_blank_ratio", "argmax_blank"),
    ("viterbi_blank_ratio", "viterbi_blank"),
    ("peak_rel_pos_mean", "peak_mean"),
    ("peak_outside_ratio", "peak_outside"),
    ("PBE_ms", "PBE_ms"),
    ("PDUR_ref_ms", "PDUR_ref_ms"),
    ("PDUR_hyp_ms", "PDUR_hyp_ms"),
    ("WBE_ms", "WBE_ms"),
]


def cell(value):
    try:
        number = float(value)
    except ValueError:
        return value
    return value if number.is_integer() else f"{number:.3f}"


table = [[title for _, title in columns]]
table += [[cell(row[key]) for key, _ in columns] for row in rows]
widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
for line in table:
    print("  ".join(c.rjust(w) for c, w in zip(line, widths)))
EOF
    fi
done
