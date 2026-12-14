# 『資治通鑑』漫画化パイプライン（AI × Google Colab SDXL）

[stockedge/manga-generator](https://github.com/stockedge/manga-generator) の **「絵と文字（吹き出し・組版）を分離して制作する」** 設計思想に基づき、『資治通鑑』和訳テキストから **A4判・1ページ5〜8コマ・逆Z字進行・右綴じ（R2L）・横山光輝ふう白黒Gペン劇画調** の漫画を制作するパイプラインです。

> **別AIで同じ漫画（巻2以降など）を再現したい場合**：まず [instructions/00_AI_INSTRUCTIONS.md](instructions/00_AI_INSTRUCTIONS.md) を読ませてください（コピペ用プロンプト・全仕様・SDXLノウハウ一式を格納しています）。

---

## 全体の役割分担

1. **脚本・コマ割り・SDXLタグ生成（AIモデル）**
   - `和訳/巻X.txt`・`解説/巻X.html` を読み込み、ページ構成・逆Z順のコマ割り・縦書きセリフ・登場人物設定・SDXL向け英語タグを `works/<作品ID>/script.json` として生成します。
2. **白黒劇画コマ画像生成（Google Colab SDXL ＋ 難関コマのハイブリッド生成）**
   - `colab/generate_panels_sdxl.ipynb` を Google Colab（**T4 High-RAM** 以上）で実行し、Google Drive 上の `script.json`（時代考証用 `era_negative` / `neg_extra` 含む）と時代準拠の `style_ref.png` を読み込んで各コマを `panels/pXX_kYY.png` として自動生成・白黒トーン補正します。
   - 皇帝の平天冠（`Mianguan`）や特殊アクション等、SDXL 単体で崩れやすい重要コマは別途 `image-generator` 等で生成し、`apply_manga_monochrome()` でモノクロ画質を同化して組み込むハイブリッド運用に対応しています。
3. **縦書き組版・Webリーダー・A4右綴じPDF出力（ローカル Python + Edge/Chrome）**
   - `python engine/render_manga.py works/<作品ID>` を実行し、全コマ画像と縦書き吹き出し・擬音を合成した A4 ページ（`1414×2000px` HTML/PNG）、右→左進行の `reader.html`、印刷用 `print.html`、右綴じ（`/Direction /R2L`）の `manga.pdf` を出力します。

---

## フォルダー構成

```text
manga/
├── README.md                                  # このファイル
├── .gitignore
├── instructions/                              # ★ 他AI向けの完全再現指示書・仕様書
│   ├── 00_AI_INSTRUCTIONS.md                  # 全体ワークフロー＆コピペ用指示書
│   ├── 01_SCRIPT_SCHEMA_AND_LAYOUTS.md        # script.json スキーマ・7種コマ割り・吹き出し規約
│   └── 02_SDXL_STYLE_AND_COLAB_GUIDE.md       # Animagine XL 3.1 + IP-Adapter + Compel 実証ガイド
├── colab/
│   └── generate_panels_sdxl.ipynb             # Google Colab 用 SDXL 自動画像生成ノートブック
├── engine/
│   ├── layouts.py                             # A4 コマ割りテンプレート（5〜8コマ・逆Z順検証）
│   ├── style_presets.py                       # 白黒Gペン劇画プロンプト構築＆モノクロ補正
│   └── render_manga.py                        # 縦書き組版・PNG化・R2Lリーダー・A4 PDF生成
└── works/
    ├── vol01/ 〜 vol05/                       # 巻1〜巻5 完成済み（周代ベース style_ref.png）
    └── vol06/ 〜 vol07/                       # 巻6〜巻7 完成済み（秦代時代考証版 style_ref.png・ハイブリッド生成導入）
        ├── style_ref.png                      # 画風統一用スタイル参照画像
        ├── script.json                        # 各巻の脚本・セリフ・SDXLタグ・era_negative
        ├── resolved_prompts.json              # 展開済みプロンプト一覧
        ├── panels/                            # 完成コマ画像 (p01_k01.png 〜)
        └── output/                            # 完成物 (page-01..NN.png, reader.html, print.html, manga.pdf)
```

---

## クイックスタート

### 1. 巻1完成サンプルを閲覧・再組版する
- Webリーダー：`works/vol01/output/reader.html` をブラウザで開きます（`←` キーまたは左半分クリックで次ページ）。
- A4 PDF：`works/vol01/output/manga.pdf` を開きます。
- 再組版コマンド：
  ```powershell
  python engine/render_manga.py works/vol01
  ```

### 2. 他の巻（巻2以降）を作る
[instructions/00_AI_INSTRUCTIONS.md](instructions/00_AI_INSTRUCTIONS.md) 冒頭のコピペ用プロンプトを使って AI に `works/vol02/script.json` を生成させ、ネーム検証後に `colab/generate_panels_sdxl.ipynb` で画像を生成してください。
