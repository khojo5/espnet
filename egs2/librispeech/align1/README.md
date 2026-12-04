# 音素CTCによる強制アライメント

**別途用意した音素CTC ASRモデルのチェックポイント**を使って、独立した推論・評価を行うレシピです。
既存の `asr1` レシピ、データ、モデルは変更しません。
学習、WFST、区間長を拡張する処理のステージは含みません。
`ctc_type: label_prior` で学習したモデルでは、Viterbi探索に学習済みのlabel priorsを適用します。

Stage 0〜2の共通処理は [TEMPLATE/align1](../../TEMPLATE/align1/README.md) の
`align.sh` を共有します。`run.sh` はLibriSpeechの分割名・パスを指定するラッパーです。
ほかのコーパスのレシピは、リポジトリのルートから次のように作成できます。

```bash
bash egs2/TEMPLATE/align1/setup.sh egs2/my_corpus/align1
```

## 評価用の参照アノテーション

既存のLibriSpeech音声と
[ZenodoのLibriSpeech TextGrid](https://zenodo.org/records/2619474) を組み合わせて使います。
これらはMFAで自動生成された参照アノテーションであり、**人手で作成した正解データではありません**。
アーカイブを展開してから、`run.sh` のStage 0で変換してください。

```bash
cd egs2/librispeech/align1
bash run.sh --stage 0 --stop-stage 0 \
    --textgrid-root /path/to/librispeech-align \
    --test-sets "dev_clean dev_other test_clean test_other"
```

`--textgrid-root` には、`test-clean` などのサブディレクトリを含む展開先を指定します。
書き起こしは `--data-root`（デフォルト：`../asr1/data`）から読み、
JSONLとcoverage JSONを `--reference-root`（デフォルト：`data/reference`）に保存します。
推論用の発音JSONL（`<set>.pronunciations.jsonl`）と変換できた発話IDの一覧（`<set>.keys`）も保存します。
Stage 0は指定された参照JSONLを再生成します。モデルや音声の読み込みは不要です。

必要に応じて、既存のレシピ用追加依存パッケージをインストールしてください
（`pip install 'espnet[recipe]'`）。TextGridの変換には `praatio` が必要です。
デフォルトの層（tier）名は `words` と `phones` です。
元の時刻、空ラベル・無音の区間、未知語・未知音素のラベルは保持されます。
不足・余剰のIDは、出力と同じ場所に作成されるcoverage JSONに記録されます。
IDとパスの対応や層名を変更する場合は、
`pyscripts/utils/prepare_alignment_reference.py` を直接実行し、
`--textgrid-scp`、`--word-tier`、`--phone-tier` を指定してください。
受け付けるのは、発話の開始を0秒とする発話相対時刻のTextGridのみです。
録音全体を基準とするアノテーションは、使用前に明示的に変換してください。

## 推論と評価

ステージは **0：参照変換、1：推論、2：評価** です。
デフォルトはStage 1から2なので、通常の推論では参照を再生成しません。
デフォルトの対象は `test_clean` です。複数セットは `--test-sets` で指定してください。

```bash
# 変換済みの参照・発音を使って推論・評価する:
bash run.sh \
    --asr-train-config /path/to/phone_model/config.yaml \
    --asr-model-file /path/to/phone_model/checkpoint.pth

# 参照変換から推論・評価まで実行する:
bash run.sh --stage 0 \
    --textgrid-root /path/to/librispeech-align \
    --asr-train-config /path/to/phone_model/config.yaml \
    --asr-model-file /path/to/phone_model/checkpoint.pth

# モデルやGPUを使わず、保存済みの結果を再評価する:
bash run.sh --stage 2
```

推論の発音には、TextGrid（MFA）の音素ラベルを単語ごとにまとめたものを使います。
参照の時刻は使いませんが、**参照と同じ発音を与えた条件での境界精度**になる点に注意してください。
G2Pで発音を作ると、MFAとの発音の違い（CMUdictの別発音の選択など）による対応付けの失敗が評価に混ざるためです。
TextGridのない発話（test_otherの `8131-117029-0017`）は推論・評価から除外し、coverage JSONに記録します。
TextGridの単語は大文字・小文字を区別せずに照合し、`<unk>` は任意の単語に一致します。
MFAがアポストロフィで分割した単語（例：`QUILTER'S` → `quilter`・`s`）は1単語にまとめます。
音素は空・`sil`・`sp` を除き、`spn` は残します（`../asr1/local/textgrid_to_phoneme.py` と同じ扱い）。

音素ラベルは**チェックポイントの学習時の語彙と一致している必要があります**。
強勢を表す記号・数字は自動では除去しません。
`token_type=phn`、または音素列を `token_type=word` として学習したモデルが対象です。
BPEモデルのチェックポイントは音素モデルとしては使えません。
共通ASRシェルレシピは現時点で `phn` に対応していないため、モデル学習は意図的にこのレシピの対象外としています。

デフォルトはCPU・1ワーカーです。GPUを使う場合は `--device cuda:0` を明示的に指定してください。
`--nj` を増やすとワーカーごとにモデルが読み込まれるため、メモリ使用量に注意してください。
調整はdevセットで行い、test-cleanとtest-otherの結果は分けて報告してください。
使用するチェックポイントの学習・調整に、これらのテストアノテーションを使わないでください。

## 他のデータセットでの利用

`setup.sh` でレシピを作成し、`align.sh` のオプションでデータ・モデルを指定します。
推論だけを行う場合は `espnet2.bin.alignment_inference` を直接実行できます。

```bash
python -m espnet2.bin.alignment_inference \
    --wav-scp data/eval/wav.scp --text data/eval/text \
    --pronunciations pronunciations.jsonl \
    --asr-train-config /path/to/config.yaml \
    --asr-model-file /path/to/checkpoint.pth \
    --output exp/alignment/eval/hyp.jsonl
```

Stage 1は、通常の音声ファイルまたは信頼できるKaldi音声パイプを読み込みます。
波形アーカイブには `--audio-type kaldi_ark` を指定してください。
サンプリング周波数が保存されていないアーカイブでは、`--input-fs` も必要です。
特徴量行列は波形としては受け付けません。
`--segments` を使うと録音から発話区間を切り出します
（`align.sh` ではデータディレクトリに `segments` があれば自動で指定します）。
出力時刻は発話相対時刻になり、実際の切り出し位置もメタデータとして保持されます。
VADによるトリミングや時間伸縮は行いません。
音声はチェックポイントのフロントエンドに設定されたサンプリング周波数へリサンプリングされます。

`--pronunciations` には次の形式のJSONLを指定します（Stage 0が出力するものと同じ形式です）。
一部の発話だけに発音がある場合は、その発話IDの一覧を `--key-file` で指定します。

```json
{"utt_id":"u1","words":["THE","CAT"],"phones":[["DH","AH0"],["K","AE1","T"]]}
```

単語列は、テキストクリーナー適用後の書き起こしの単語列と一致させ、各単語に1つの発音を指定してください。
すべての音素は、モデルの予約トークン以外のトークンである必要があります。
発音の生成に参照アノテーションの時刻は使用しません。

予測と参照アノテーションは、同じJSONL形式を使います。

```json
{"utt_id":"u1","duration_s":1.0,"words":[{"label":"CAT","start":0.1,"end":0.8}],"phones":[{"label":"K","start":0.1,"end":0.2},{"label":"AE1","start":0.3,"end":0.6},{"label":"T","start":0.7,"end":0.8}]}
```

予測された各音素には、所属する単語のインデックスも保存されます。
単語区間の開始・終了は、その単語の最初・最後の音素の境界です。
したがって、単語区間には音素間のCTC blankに対応する空白時間も含まれます。

## 評価指標

[Huangらの論文の3.2節](https://arxiv.org/html/2406.02560v3#S3.SS2) に従い、
PBE（音素境界誤差）・WBE（単語境界誤差）は、対応付けられた各区間について
`(開始時刻の絶対誤差 + 終了時刻の絶対誤差) / 2` を計算します。
まず発話内で平均し、**次に発話ごとの誤差を平均します**。
隣接区間で共有される境界の重複は除去しません。
これは、境界を重複除去してマイクロ平均MAEを求める現在のFA-Benchとは異なります。

PDUR（音素区間長）・WDUR（単語区間長）は、対応付けとは関係なく、
評価対象（下記の除外後）の全区間について全発話をまとめて求める平均区間長です。
予測と参照の値をそれぞれの全区間から別々に出力します。すべての指標の単位はmsです。
区間長は誤差ではないため、小さいほど良いとは限りません。

単語は大文字・小文字を区別せずに対応付けますが、アポストロフィは保持します。
音素は完全一致で対応付けます。
ラベルを変換する場合は、`align.sh` の `--phone-map` でJSON形式の対応表を指定してください。
この対応表は予測・参照の両方の音素層に適用されます。
対応付けには、ラベルのみを使う決定的なSPLETのLevenshteinアライメントを使用し、
時刻が最も近い区間を選ぶ方法は使いません。
空ラベル・長さ0の区間、無音（`sil`、`sp`、`spn`、`<sil>`、`<eps>`）、
`<unk>`・`<unknown>` は評価対象から除外しますが、時間軸上の空白は詰めません。

各サブセットについて、`score/summary.json`、`summary.tsv`、
`per_utterance.jsonl` を出力します。
対応付けできた・できなかった区間数、除外区間、欠落・空の予測、利用できない層を明示します。
定義できない指標は0ではなく `null`・`NA` として出力します。
発音の違いがある場合にPBE/WBEを対応付けできた区間だけで評価する処理は、
論文の対応区間に対する式を拡張したものです。
論文の表の厳密な再現とは主張せず、対応付けできた区間の割合も併せて報告してください。

## CTC出力とアライメントの分析

通常のCTC・Label Prior CTC・SC-CTCの出力特性とアライメント精度を比較するための分析ツールです。
学習・推論・評価のステージとは独立しており、学習済みモデルをそのまま使います（追加学習なし）。
Stage 0で作成した参照（`data/reference/<set>.jsonl`）と発音を使うため、事前にStage 0を実行してください。

### 実行方法

複数モデルの分析・比較図・統計量の一覧は、`run_ctc_analysis.sh` でまとめて実行できます。

```bash
cd egs2/librispeech/align1
. ./path.sh
./run_ctc_analysis.sh --device cuda --num-utts 100 \
    --plot-utt-ids "1089-134686-0000 1089-134686-0001" --time-range "0 3"
```

- Stage 1：`--models`（`名前=ASRのexpディレクトリ` を空白区切りで指定）の各モデルについて、
  以下の `ctc_alignment_analysis` を実行します。
  デフォルトは通常のCTC（`ctc`）、Label Prior CTC（`prior0.3`、`prior0.1`）、SC-CTC（`sc`）で、
  モデルファイルは各ディレクトリの `--model-file`（デフォルト：`valid.cer_ctc.best.pth`）です。
  `--interctc-models`（デフォルト：`"ctc sc"`）で指定したモデルだけ、`--interctc-layer-idx`（デフォルト：`"3 6 9"`）の中間層も分析します。
  それ以外のモデルは最終層（`final`）だけを分析します。
  中間CTCを持たないモデル（通常のCTCなど）では、追加学習はせず、推論時だけ各層の出力（`after_norm` 適用後）に最終層のCTCヘッドを適用します。
  self-conditioning は行わないので、最終層の出力は変わりません。
  中間CTCを持つモデル（SC-CTC）では、学習時と同じ層を指定する必要があります（異なる場合はエラー）。
- Stage 2：`<set>/compare/final/` に全モデルの最終層を、`<set>/compare/<名前>_layers/` に中間CTCを持つモデルの全層を並べた図を出力します。
  ピーク相対位置のヒストグラム（`peak_rel_pos_hist.png`）と、
  ラベル・blankを色分けしたViterbi pathの確率の図（`<utt>_posterior.png`、[出力](#出力)を参照）も出力します。
- Stage 3：全モデル・全層の `stats/summary.csv` に `model` 列を加えて `<set>/summary.csv` にまとめ、主な指標を表で表示します。

結果は `--output-root`（デフォルト：`exp/ctc_analysis`）の下の `<set>/` に保存します。
`--num-utts 0`（デフォルト）で各セットの全発話を分析します。
`--test-sets`、`--stage`・`--stop-stage`（1〜3）、`--num-plot-utts` も指定できます。

各スクリプトを個別に実行する場合は、次のようにします。

```bash
cd egs2/librispeech/align1
. ./path.sh

# 1モデルの全CTC層を分析する（SC-CTCでは layer3, layer6, layer9, final）
python -m espnet2.bin.ctc_alignment_analysis \
    --wav-scp ../asr1/data/test_clean/wav.scp --text ../asr1/data/test_clean/text \
    --pronunciations data/reference/test_clean.pronunciations.jsonl \
    --reference data/reference/test_clean.jsonl \
    --key-file data/reference/test_clean.keys \
    --asr-train-config ../asr1/exp/asr_conformer-ctc_sc/config.yaml \
    --asr-model-file ../asr1/exp/asr_conformer-ctc_sc/valid.cer_ctc.best.pth \
    --device cuda --output-dir exp/ctc_analysis/sc/test_clean \
    --plot-utt-ids 1089-134686-0000 1089-134686-0001

# 複数モデル・複数層を同じ発話で並べて比較する（推論は不要）
python -m espnet2.bin.ctc_alignment_plot \
    --input ctc=exp/ctc_analysis/ctc/test_clean \
    --input prior0.3=exp/ctc_analysis/prior0.3/test_clean \
    --input sc=exp/ctc_analysis/sc/test_clean \
    --layers final --utt-ids 1089-134686-0000 --time-range 0 3 \
    --output-dir exp/ctc_analysis/compare/test_clean --peak-hist
```

主なオプションは次のとおりです。

- `--key-file`：分析する発話IDの一覧です。少数の発話で試す場合は `head -n 10 data/reference/test_clean.keys > keys` などで作成します。
- `--layers`：分析する層です（例：`layer6 final`）。デフォルトは全CTC層で、中間CTCのないモデルでは `final` のみです。
- `--interctc-layer-idx`：中間CTCのないモデルで、指定したエンコーダ層（例：`3 6 9`）にも最終層のCTCヘッドを適用して分析します（`layer3` などとして出力）。
- `--plot-utt-ids`：可視化する発話IDです。指定しない場合は、分析した先頭 `--num-plot-utts` 発話（デフォルト：3）を可視化します。
  フレーム単位の確率は、可視化する発話についてのみ `frames/<utt>.npz` に保存します。
  `ctc_alignment_plot` で比較できるのは、各モデルの分析時に保存した発話だけです。
- `ctc_alignment_plot` の `--vocabulary all`：ヒートマップの行を、発話内の音素ではなく全トークンにします。
  `--time-range`：表示する時間範囲（秒）です。`--peak-hist`：ピーク相対位置のヒストグラムも出力します。
- `--phone-map`、`--silence-labels`：評価（Stage 2）と同じ意味です。

GPUを使う場合は `--device cuda` を指定してください。1プロセスで処理するため、`--nj` には対応していません。

### 出力

`--output-dir` に次のファイルを保存します。

| ファイル | 内容 |
| --- | --- |
| `stats/summary.csv` | 層ごとの統計量とPBE・PDUR・WBE・WDUR |
| `stats/per_utterance.csv` | 層・発話ごとの統計量 |
| `stats/per_phone.csv` | 層・音素ごとのピーク位置（参照音素と対応付けできたもののみ） |
| `<layer>/hyp.jsonl` | 各層のCTC出力による強制アライメント結果（推論と同じ形式） |
| `<layer>/score/` | 各層の評価結果（Stage 2と同じ形式） |
| `reference.jsonl` | 分析した発話の参照（評価に使用） |
| `frames/<utt>.npz`・`plots/<utt>.png`・`plots/<utt>_posterior.png` | 可視化用のフレーム単位データとその図 |

図は、共通の時間軸（秒）上に、上から順に次の内容を示します。
モデル・層ごとに2〜5段目を繰り返します。

1. `reference`：正解音素区間（`sil`・`sp`・`spn` などは灰色の斜線）
2. ヒートマップ：Softmax後のCTC出力確率です。行はblankと、発話内の音素（出現順）です。
   Viterbi pathを、非blankは赤、blankは白の点で重ねて表示します。
3. `argmax`：フレームごとのArgmaxラベルです（blankは灰色）。
4. `Viterbi`：Viterbi探索によるフレームごとのパスです（blankを含む、後処理前）。
   ▼は各音素出現のピーク位置です。
5. `estimated`：後処理後の推定音素区間（`<layer>/hyp.jsonl` と同じもの）

正解音素の境界は、すべての段に破線で重ねて表示します。

`plots/<utt>_posterior.png`（`ctc_alignment_plot` では `<utt>_posterior.png`）は、
Less Peaky論文（Huang et al., 2024）のFig. 1と同じ形式の図です。
横軸は時間（秒）、縦軸はフレームごとのViterbi path上のトークンの確率（Softmax後）で、モデル・層ごとに1段を示します。
ラベル（非blank）のフレームは確率の高さのオレンジの棒で、同じ単語内の音素間のblankは白、
単語間と発話前後のblankは水色で塗り分けます。
最上段は正解音素区間で、正解音素の境界を破線で重ねて表示します。
図の上部には、正解の単語列（`reference.jsonl` の `words`）を `Transcript: "..."` として、`--time-range` によらず発話全体を表示します。

### 処理の流れと既存処理との対応

- 中間層の出力は、通常の推論と同じエンコーダのforward（SC-CTCのconditioningを適用したもの）で得られる、
  `interctc_layer_idx` の各層の出力（`after_norm` 適用後）を、共有のCTCヘッドに通して求めます。
- 強制アライメントは、各層の出力に対して既存の `ForcedAligner`（`torchaudio.functional.forced_align` と `merge_tokens`）と
  `alignment_inference.align_phones` をそのまま適用します。
  最終層の結果は `alignment_inference` の出力と一致します。
- Label Prior CTCのモデルでは、既存の推論と同様に、Viterbi探索にはラベル事前分布を適用したスコアを使います。
  ヒートマップ、平均blank出力確率、Argmax、ピークには、事前分布を適用しないSoftmax出力を使います。
- 評価は `alignment_scoring` をそのまま使うため、PBE・PDURなどの定義と、`sil`・`sp`・`spn`・`<unk>` などの除外条件はStage 2と同じです。

### 時間軸

`T` フレームの出力に対して、既存の推論と同じく `frames_per_sec = T / 発話長` とし、
フレーム `t` が `[t, t+1) / frames_per_sec` 秒を表すものとします。
サブサンプリング（conv2d、約4倍）後のフレーム間隔は約40 msです。
推定境界はこの対応で求めるため、ピーク位置などもフレーム中心 `(t + 0.5) / frames_per_sec` で表し、推定境界と同じ時間軸で正解境界と比較します。
なお、conv2dの受容野の中心はこの対応より約10 ms後ろになります（フレームシフト10 msの入力に対して `4t + 3` フレーム目）。
既存の推論・評価との整合性を優先し、この補正は行いません。

### 指標の定義

フレーム単位の統計量は分析対象の全フレーム、ピークの統計量は対応付けできた全音素について、全発話をまとめて（プールして）求めます。
`per_utterance.csv` には同じ指標を発話ごとに出力します。

| 指標 | 定義 |
| --- | --- |
| `mean_blank_prob` | Softmax後のblank確率の全フレーム平均 |
| `argmax_blank_ratio` | フレームごとのArgmaxがblankであるフレームの割合 |
| `viterbi_blank_ratio` | Viterbi pathでblankに割り当てられたフレームの割合 |
| `peak_rel_pos_mean`・`_median`・`_std` | 正解音素区間に対するピークの相対位置 `(ピーク時刻 − 正解開始) / (正解終了 − 正解開始)` の平均・中央値・標準偏差。0が開始、1が終了 |
| `peak_before_ratio`・`peak_after_ratio` | 相対位置が0未満・1より大きい音素の割合 |
| `peak_outside_ratio` | ピークが正解音素区間外にある（相対位置が0未満または1より大きい）音素の割合 |
| `PBE_ms` など | 各層の強制アライメントを `alignment_scoring` で評価した値（上記「評価指標」を参照） |

ピークは次の手順で求めます。

1. Viterbi pathの連続する同一の非blankフレームを1つの音素出現とします（`merge_tokens` と同じ規則）。
   k番目の出現は、目標音素列のk番目の音素と推定区間に対応します。同じ音素が複数回出現しても区別されます。
2. 各出現について、Viterbi pathでその出現に割り当てられたフレームのうち、その音素の出力確率が最大のフレームをピークとします。
3. 推定音素と正解音素を、PBEと同じラベルによるLevenshtein対応付け（`match_units`）で対応付けます。
   対応付けできた音素だけを集計します。除外ラベル（`sil`・`sp`・`spn` など）は集計しません。
