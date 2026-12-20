# 『資治通鑑』漫画生成システム — AI向け再現・制作指示書

このフォルダー（`instructions/`）は、**Antigravity 以外の AI モデル・開発環境であっても**、『資治通鑑』各巻（または任意の歴史テキスト）から「巻1（`works/vol01`）」と同一の作風・コマ割り・組版・PDF品質で漫画を再現・量産できるようにするための完全仕様書です。

---

## 0. 別AIへ作業を依頼するときのコピペ用プロンプト

```text
このリポジトリの `instructions/00_AI_INSTRUCTIONS.md`、`01_SCRIPT_SCHEMA_AND_LAYOUTS.md`、`02_SDXL_STYLE_AND_COLAB_GUIDE.md`、`03_QWEN_IMAGE_PIPELINE.md` をすべて読み、
`和訳/巻X.txt`（および解説があれば `解説/巻X.html`）を原作として `works/volXX/` に漫画を制作してください。
設計思想・A4規格・逆Z字進行（5〜8コマ/ページ、右→左ページ進行）・横山光輝ふう白黒Gペン劇画スタイル・
時代考証（深衣・高冠・秦甲冑・`era_negative`）および Animagine XL 3.1 + IP-Adapter + Compel（必要に応じ難関コマは `image-generator` ハイブリッド併用）+ `render_manga.py` のパイプラインは既存巻（`works/vol01`〜`works/vol07`）と完全に揃えてください。
Qwen-Image で生成する場合は `instructions/03_QWEN_IMAGE_PIPELINE.md` に従い、**顔アップは 1 巻あたり 2 コマ程度（最大 2 コマ）まで**、上半身ポートレートは不可、引き・全景・全身＋豊かな背景を主体にしてください。
まず `works/volXX/script.json` を作成して `python engine/render_manga.py works/volXX` でネーム確認を行い、
その後 Colab（T4 High-RAM）等で画像を生成・全コマ目視検品（必要に応じピンポイントリテイク）してから最終PDFまで出力してください。
```

---

## 1. システムの設計思想と全体構成

[stockedge/manga-generator](https://github.com/stockedge/manga-generator) の設計思想に基づき、**「絵（画像生成AI）」と「文字（縦書き吹き出し・擬音・コマ枠・組版）」を完全に分離**しています。画像生成AIに日本語文字を描かせず、全セリフ・ナレーション・擬音語をローカルの HTML/CSS + Headless Edge/Chrome で組版することで、文字崩れゼロ・修正容易な商業水準の読みやすさを確保します。

### リポジトリ構成

```text
manga/
├── README.md                                  # リポジトリ全体の概要
├── .gitignore                                 # 一時ファイル・raw画像・バックアップ除外設定
├── instructions/                              # ★ 別AIでも完全再現できる指示書一式
│   ├── 00_AI_INSTRUCTIONS.md                  # 全体ワークフロー＆コピペ用指示書（本書）
│   ├── 01_SCRIPT_SCHEMA_AND_LAYOUTS.md        # script.json スキーマ・7種コマ割り・吹き出し仕様
│   └── 02_SDXL_STYLE_AND_COLAB_GUIDE.md       # SDXL/Animagine/IP-Adapter/Compel設定・ノウハウ集
├── engine/
│   ├── layouts.py                             # A4(1414x2000px) 7種コマ割り・逆Z順検証・SDXL解像度選択
│   ├── style_presets.py                       # モノクロGペン劇画プロンプト構築・白黒トーン後処理
│   └── render_manga.py                        # 縦書き組版・PNG化・R2Lビューア・A4右綴じPDF出力
├── colab/
│   └── generate_panels_sdxl.ipynb             # Google Colab（T4 High-RAM以上）用一括生成ノートブック
└── works/
    ├── vol01/ 〜 vol05/                       # 巻1〜巻5 完成済み（周代ベース style_ref.png）
    └── vol06/ 〜 vol07/                       # 巻6〜巻7 完成済み（秦代時代考証版 style_ref.png・era_negative・ハイブリッド生成導入）
        ├── style_ref.png                      # ★ 画風固定用アンカー画像（上書き禁止）
        ├── script.json                        # 全ページの脚本・セリフ・SDXLタグ・era_negative 定義
        ├── resolved_prompts.json              # render_manga.py が自動出力する展開済みプロンプト一覧
        ├── panels/                            # 完成コマ画像 (p01_k01.png 〜)
        └── output/                            # 完成出力 (page-01..NN.png, page-XX.html, reader.html, print.html, manga.pdf)
```

---

## 2. 再現制作の標準ステップ（5フェーズ）

### Phase 1: 原作読解と脚本設計（`script.json` 作成）
1. 原作の和訳テキスト（例：`和訳/巻2.txt`）と解説HTML（例：`解説/巻2.html`）を読み、章立て・歴史的転換点・名台詞・登場人物を抽出する。
2. ページ数は原作の情報量に応じて柔軟に増減させる（巻1は 9ページ・56コマ）。
3. 各ページは **必ず 5〜8 コマ** とし、`engine/layouts.py` の **7種類の逆Z順テンプレート**（`6_classic`, `6_wide_top`, `6_wide_bottom`, `7_dramatic`, `7_opening`, `5_impact`, `8_dense`）のいずれかを選ぶ。
4. `works/<work_id>/script.json` を作成する。各コマの `sdxl_tags` は必ず `02_SDXL_STYLE_AND_COLAB_GUIDE.md` の記述規約に従うこと。

### Phase 2: 画像なしの「ネーム（組版）検証」
1. 画像を1枚も生成する前に、ローカルで以下を実行する：
   ```powershell
   python engine/render_manga.py works/<work_id>
   ```
2. `works/<work_id>/output/page-*.png` と `reader.html` を確認し、**コマ読み順（右上→左上→右下→左下）・セリフの改行・吹き出しサイズ・コマ枠との余白** を確定させる。
   - 画像が存在しないコマは自動的に「セリフのみ配置された薄いクリーム色のネーム枠」としてレンダリングされる。

### Phase 3: スタイル参照画像の配置と画像生成（ハイブリッド生成 ＋ Colab SDXL）
1. 対象巻の時代に応じた `style_ref.png` を `works/<work_id>/style_ref.png` へ配置する（周代ベースは `works/vol01/style_ref.png`、秦代・深衣・高冠・秦甲冑ベースは `works/vol06/style_ref.png` を継承。生成途中の `panels/` 内コマは直接参照先にしないこと）。
2. 必要に応じ、**冕冠（平天冠 `Mianguan`）を戴く皇帝・王のワイド導入コマ** や **SDXL で崩れやすい特殊アクション・大道具コマ**（例：博浪沙の鉄椎投擲）は、先行して `image-generator` 等でベース画を生成し、対象コマの実寸へフィット＋ `apply_manga_monochrome(black_point=0, white_point=216, gamma=0.80)` でモノクロ同化して `panels/pXX_kYY.png` に保存する（`SKIP_EXISTING = True` により Colab 生成時に自動スキップされる）。
3. Google Colab（**T4 High-RAM** 以上の GPU ランタイム推奨。通常 T4 の 12.67GB RAM では IP-Adapter 併用時にメモリ不足で落ちる場合あり）で `colab/generate_panels_sdxl.ipynb` を開く。
4. 設定セルの `WORK_REL_DIR = 'works/<work_id>'` を指定し、最初は `TARGET_PAGES = [1]`（以降は 3 ページ刻み等）で生成・目視確認しながら進める（`SKIP_EXISTING = True` により途中再開やピンポイント再生成が可能）。
5. 重要設定値（実績確認済み）：
   - モデル：`cagliostrolab/animagine-xl-3.1`（`torch.float16`, `variant` 指定なし, `EulerAncestralDiscreteScheduler`）
   - 推論ステップ / CFG：`NUM_STEPS = 28`, `GUIDANCE_SCALE = 6.5`
   - IP-Adapter：`h94/IP-Adapter` (`sdxl_models/ip-adapter_sdxl.safetensors`) + `style_ref.png`
     - 男性／複数人／一般コマ：`0.45`（時代考証 `style_ref.png` の衣装・画風定着を強める巻6・巻7方式では `0.55`）
     - 女性単体（`1girl`）コマ：`0.15`（`old woman` / `elderly` 指定時は老婦向け顔タグへ自動分岐）
     - 無人風景（`no humans`）コマ：`0.0`
   - 後処理：`style_presets.apply_manga_monochrome(..., black_point=0, white_point=216, gamma=0.80)`

### Phase 4: 全コマ目視検品とピンポイントリテイク
全コマ生成後、必ず画像を直接確認し、以下の失敗パターンがあれば対象コマの `sdxl_tags`・`neg_extra` または `BASE_SEED` を修正し、**該当する `panels/pXX_kYY.png` のみを削除** して対象ページだけ再生成する（どうしても構造が安定しない難関コマは `image-generator` 等＋ `apply_manga_monochrome` による差し替えを行う）：
- **人数ズレ**：`1boy` / `1girl` が2人になる、`3boys` が2人または4人になる
- **擬人化／融合**：`no humans` の動物・物体が人型になる、`2boys, horse` で馬頭人間になる
- **女性の男性化・年齢ズレ**：`1girl` コマで `ip=0.15` や `old woman`/`elderly` 分岐が効いているか確認
- **時代考証ズレ・メタ描画混入**：日本刀・現代服・開いた本・2分割枠（`split panel`）・疑似漢字フキダシが出ていないか確認

### Phase 5: 最終組版・A4右綴じPDF出力・検品
1. ローカルで再実行する：
   ```powershell
   python engine/render_manga.py works/<work_id>
   ```
2. `works/<work_id>/output/page-01.png`〜最終ページと `manga.pdf`（A4縦・`/Direction /R2L`・見開き右表紙設定）を目視検品し、人物の顔の上に吹き出しが被っていないか、セリフの折り返しや枠線に崩れがないかを確認して完了とする。
3. Google Colab を使った場合は「ランタイムを接続解除して削除」し、課金・計算リソースを解放する。

---

## 3. 動作環境要件（ローカル実行時）

- Python 3.10+
- 必要パッケージ（組版側）：`pillow`, `pypdf`, `reportlab`
- ブラウザ：`Microsoft Edge` または `Google Chrome`（`render_manga.py` が `--headless --screenshot` で `1414x2000px` PNG を生成するために使用）
- フォント：Windows 標準の日本語明朝／ゴシック系フォント（`Yu Mincho` / `MS Mincho` / `Meiryo` 等、`render_manga.py` 内の CSS で指定）
