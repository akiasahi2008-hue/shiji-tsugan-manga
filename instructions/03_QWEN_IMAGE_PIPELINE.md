# Qwen-Image 2.1 漫画コマ生成パイプライン

「顔アップばかりの一人芝居」を避け、**広い情景・群衆・背景のある歴史劇画**を生成するための Qwen-Image 2.1 運用ガイドです。
**顔アップ（face close-up）は 1 巻あたり 2 コマ程度（最大 2 コマ）まで**とし、上半身ポートレートは使わず、引き・全景・全身＋豊かな背景を主体にします。
既存の SDXL（Animagine XL 3.1）パイプラインとその設定（150 トークン予算・`white_point=216, gamma=0.80` 等）は変更せず、Qwen は別系統として併存させます。

---

## 1. モデルと実行環境

| 項目 | 設定 | 備考 |
| --- | --- | --- |
| モデル | `Qwen/Qwen-Image-2.1-Turbo` | bf16。Colab L4 High-RAM（24GB VRAM / 53GB RAM） |
| ステップ数 | **4 steps** | 実測 約 48 秒/コマ。8 steps でも画質差なし・時間だけ増加 |
| オフロード | `enable_sequential_cpu_offload()` | `enable_model_cpu_offload()` は OOM のため sequential offload が必須 |
| VAE | `pipe.vae.enable_tiling()` | 高解像度時のメモリ節約 |
| 解像度 | `pick_qwen_size(rect_w, rect_h)` | 約 110 万画素・16 の倍数・最大 1792 |
| シード | `960000 + page*100 + panel` | 再現性・再生成時の比較用 |
| シート生成 | 896x896 / 24 steps | キャラ識別用バストアップ（白背景） |
| モノクロ後処理 | `apply_manga_monochrome(white_point=170, gamma=0.50)` | Qwen 生画像は暗め（平均輝度 60〜130）のため明るめカーブ。SDXL 既定値は不変 |

### 速度の実測と Turbo 採用の経緯
- base 28 steps: 約 135〜230 秒/コマ（ランタイム状態により変動）。
- base 20 steps: 約 2〜4 分/コマ（後半ランタイムでは 3.8 分/コマまで低下）。
- **Turbo 4 steps: 約 48 秒/コマ**（L4、4 コマ連続で実測）。
- 初期の Turbo 検証で「4 steps と 8 steps が同一ハッシュ・140 秒/コマ」となったのは、**同一ランタイムで base の `pipe` を保持したまま `MODEL_ID` だけ書き換えていた**ため（`pipe` 再利用の分岐に入り Turbo が読み込まれていなかった）。改善スクリプトでは `QWEN_MODEL_ID` を保持し、モデル変更時に確実に再ロードする。
- **画風参照（史記 vol001 パネルを `style_ref` として渡す方式）は不採用**：白背景の 1 人キャラ絵に崩壊（k03）、暗さ改善せず（k05）、不安定なため。画風はプロンプトの `QWEN_STYLE_PANEL` で指示する。

---

## 2. ファイル構成

| パス | 役割 |
| --- | --- |
| `engine/qwen_presets.py` | `QWEN_STYLE_PANEL` / `QWEN_STYLE_SHEET`、`load_identities`、`build_sheet_prompt`、`resolve_sheet_path`（`sheet_qwen.png` 優先）、`build_panel_prompt`（複数参照＋位置指定＋別顔指示）、`pick_qwen_size` |
| `characters/character_identities.json` | キャラごとの識別カード（`name_ja` / `name_en` / `identity_en`: 年齢・顔型・眉・鼻・髭・髪型・冠・衣装） |
| `characters/<id>/sheet_qwen.png` | Qwen 生成のキャラクターシート（全 21 キャラ）。既存の `sheet.png`（Animagine 製）は残す |
| `works/volNN/qwen_prompts.json` | コマごとの自然言語シーン `scene_en`（vol01 は全 56 コマ執筆済み） |
| `colab/generate_panels_qwen.py` | キャラシート（未生成分）＋全コマ生成。Drive 上の `_tmp_qwen_<vol>/panels` と `raw` に出力 |
| `colab/generate_panels_sdxl.ipynb` | 既存 SDXL 用ノートブック（セル 4 を書き換えて Qwen スクリプトを実行可） |

### プロンプト構築の要点（`build_panel_prompt`）
1. `qwen_prompts.json` の `scene_en`（情景・群衆・背景の自然言語記述）を先頭に置く。
2. 参照シート `image=[sheet1, sheet2, ...]` をキャラ ID 順に渡し、本文に
   `Reference image N shows <name_en> (<name_ja>): <identity_en>. Draw <name_en> on the left/center/right, keeping his face and costume from his reference image.` を挿入。
3. 全キャラの識別カード（年齢・顔型・髭・冠など）を列挙し、
   `All named characters must look clearly different ... never reuse the same face.` と背景群衆も別人にする指示を付ける。
4. 末尾に `QWEN_STYLE_PANEL`（1980 年代劇画・白黒インク＋スクリーントーン、文字・吹き出し・枠線なし、1 枚絵）を付ける。

---

## 2.5 構図・顔アップの上限ルール（必須）

- **顔アップは 1 巻あたり 2 コマ程度（最大 2 コマ）**。同じページに 2 枚以上置かない（1 ページ 1 枚まで）。
- **人物の胸像・上半身ポートレート・バストアップは不可**。人物を描くコマも、全身が入る引きの構図＋豊かな背景（建築・群衆・風景・小道具）を主体にする。
- 顔アップは物語上の決定的な表情（叫び・決断・対峙など）に絞り、それ以外の人物コマ・感情コマは超遠景の鳥瞰構図へ置き換える。
- 超遠景の基本テンプレート：`EXTREME WIDE HIGH-ANGLE BIRD'S-EYE VIEW ...` で始め、前景は空の床・地面・建築・風景だけにして人物を近くに置かず、人物は画面高の 1/8 未満の小さな全身姿として中景に配置する（`no close-up, no portrait, no bust, no waist-up view, no upper-body view` を明記）。
- 公開済みの巻でも上限を超えている場合は、超過分を引き構図へ差し替える（例：vol08 は 8 枚 → 2 枚、vol09 は 5 枚 → 2 枚、vol10 は 3 枚 → 2 枚に修正済み）。

---

## 3. Colab での実行手順

1. `generate_panels_sdxl.ipynb` を開き、セル 0（Drive マウント）を実行。
2. 必要ならセル 1 で `pip install -U diffusers`（0.43.0 で動作確認）。
3. セル 4 のコードを `colab/generate_panels_qwen.py` の内容に置き換えて実行（環境変数 `QWEN_VOL` で巻を指定、既定 `vol01`）。
   - 初回はモデルダウンロード＋読み込みに数分かかる。
   - 出力は `史書/_tmp_qwen_<vol>/{raw,panels}/pXX_kYY.png`。既存ファイルはスキップするので、中断・再開しても続きから生成される。
   - シートは `characters/<id>/sheet_qwen.png`（リポジトリ）または `_tmp_qwen_page1_v2/sheets/<id>.png` を自動利用。無いキャラだけ生成する。
4. 生成した `panels` を目視確認（同一顔・位置指定・背景の充実・手や文字の破綻・シート一致）し、必要なら該当コマを削除してシードを変えて再生成。

### 再現性・運用メモ
- 同じシード・同じプロンプト・同じ参照シートなら再現性が高い。異なるランタイムでは倍精度演算の差でわずかに変わる可能性あり。
- `QWEN_PANEL_DIR` を差し替えると、作業ディレクトリのパネルからページプレビューを生成できる。
- 全コマの確認とユーザー承認前に公開（FTP・commit/push）しないこと。

---

## 4. 既知の限界と今後の課題
- Qwen 出力は細密ペン画寄りで、横山光輝風の「太線＋ベタ＋白地」とはまだ差がある。白地比率を上げる画風調整は継続課題。
- 文字・漢字の崩れや指の破綻がまれに起きる。各コマの目視チェックは必須。
- 1 巻 56 コマで約 45 分（48 秒/コマ換算、シート生成・読み込み時間を除く）。
