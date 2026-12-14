# `script.json` 完全仕様・A4逆Zコマ割り・縦書き吹き出し規約

このドキュメントでは `engine/layouts.py` と `engine/render_manga.py` が要求する厳密なデータ仕様を定義します。

---

## 1. A4 キャンバス＆ガター規約（`engine/layouts.py`）

- **出力解像度**：`PAGE_W = 1414`, `PAGE_H = 2000`（A4比率 `1 : 1.4142`）
- **版面余白**：`MARGIN_X = 64`, `MARGIN_TOP = 64`, `MARGIN_BOTTOM = 76`
- **実描画領域**：`DRAW_X = 64`, `DRAW_Y = 64`, `DRAW_W = 1286`, `DRAW_H = 1860`
- **ガター（コマ間隔）規約**：`GAP_V = 28`（段間） > `GAP_H = 18`（同段の左右コマ間）
  - 段間を広く、左右コマ間を狭く保つことで、日本漫画の視線誘導（**右上 → 左上 → 右下 → 左下** の逆Z字進行）を視覚的に強制します。

### 登録済み 7 テンプレート（すべて 5〜8 コマ）

`script.json` の各ページ `"layout"` には以下のいずれかを指定します。`panels[0]` が第1コマ（右上）です。

| テンプレート名 | コマ数 | 段構成（上から） | 用途の目安 |
| --- | :---: | --- | --- |
| `"6_wide_top"` | 6 | `1 + 2 + 3` | 上段ぶち抜き大ゴマ（導入・巻頭・壮大な景観） |
| `"6_wide_bottom"` | 6 | `2 + 3 + 1` | 下段ぶち抜き決めゴマ（クライマックス・章末余韻） |
| `"6_classic"` | 6 | `2 + 2 + 2` | 左右幅比が段ごとに交互に入れ替わる標準会話・展開ページ |
| `"7_dramatic"` | 7 | `2 + 3 + 2` | 起伏のある回想・戦場・対話シーン |
| `"7_opening"` | 7 | `1 + 3 + 3` | 冒頭大ゴマ＋テンポよく進む展開 |
| `"5_impact"` | 5 | `1 + 2 + 2` | 見開きや大迫力の対決・決定的場面重視 |
| `"8_dense"` | 8 | `2 + 2 + 2 + 2` | 密度の高い議論・急展開シーン |

- `validate_page_layout()` により、全ページが「5〜8コマ・描画領域内・重複ゼロ・厳密な逆Z順」であることを組版時に検証します。
- 各コマの縦横比から `pick_sdxl_size(pw, ph)` が SDXL 推奨 7 解像度（`1344x768`, `1216x832`, `1152x896`, `1024x1024`, `896x1152`, `832x1216`, `768x1344`）から最適値を自動選択します。

---

## 2. `script.json` スキーマ定義

```json
{
  "work_id": "vol01",
  "title": "資治通鑑 第一巻 周紀一",
  "subtitle": "サブタイトル",
  "author": "司馬光（編）",
  "source_file": "和訳/巻1.txt",
  "era_negative": "(katana, curved sword, samurai armor)1.35, (standing collar, mandarin collar, high neck collar)1.3, (spiked crown, pointed crown, european crown, christian cross)1.35",
  "cast": {
    "char_id": {
      "name": "人物名",
      "role": "役割",
      "appearance_en": "外見の英語記述（sdxl_tags 省略時のフォールバック用）"
    }
  },
  "pages": [
    {
      "page": 1,
      "layout": "6_wide_top",
      "subtitle": "ページ下フッターに出る小見出し",
      "panels": [
        {
          "shot_ja": "構図メモ（日本語）",
          "shot_en": "English camera shot description",
          "scene_ja": "場面説明（ネーム枠表示・ログ用）",
          "prompt_en": "English scene summary",
          "characters": ["char_id"],
          "crop_pos": "center 20%",
          "dialogue": [
            {
              "type": "speech",
              "text": "縦書きセリフ本文",
              "pos": "tr",
              "tail": "bl",
              "max_chars": 9,
              "font_size": 19,
              "dx": 0,
              "dy": 0,
              "angle": 0
            }
          ],
          "sdxl_tags": "1boy, ...（必須推奨：02_SDXL_STYLE_AND_COLAB_GUIDE.md 参照）",
          "neg_extra": "(open book)1.4, (split panel)1.4（任意：個別コマ用の追加ネガティブ）"
        }
      ]
    }
  ]
}
```

### フィールドごとの重要ポイント
- **`crop_pos`**：CSS `object-position` としてコマ枠へ画像を嵌め込む際の基準位置を指定します。
  - 人物の顔が上寄りにある標準コマは **`"center 20%"`** または **`"center 25%"`** 推奨（頭切れ防止）。
  - 風景・引きの構図は **`"center center"`**。
- **`era_negative`**（トップレベル任意）：対象巻の時代にそぐわない要素（例：秦代であれば `katana, samurai armor, mandarin collar, european crown, christian cross` 等）を文字列で指定すると、`style_presets.build_panel_prompt()` が全コマのネガティブプロンプト末尾へ自動連結します。
- **`neg_extra`**（コマ単位任意）：特定コマで発生しやすい誤描画（例：`(open book)1.4, (split panel)1.4` 等）をコマ別に追加抑制します。
- **`dialogue[]` の `"type"` 仕様（5種類）**：
  1. `"speech"`：通常の楕円フキダシ。`"tail"`（`"bl"`, `"br"` 等）でしっぽ向きを指定可能。
  2. `"thought"`：心の声（破線・点線枠の楕円フキダシ）。通常は括弧 `（……）` 付き。
  3. `"shout"`：叫び・強調（SVG ギザギザ爆弾フキダシ。`estimate_balloon_size()` が谷間に文字が掛からないよう広い内側余白 `pad_x=84, pad_y=88` を確保）。
  4. `"narration"`：矩形ナレーション枠（少し透過した白地＋細黒枠・角丸なし）。
  5. `"sfx"`：擬音・描き文字（フキダシ枠なしの白縁取り太字テキスト。`"dx"`, `"dy"`, `"font_size"`, `"angle"` で微調整）。
- **`pos`（コマ内配置アンカー）**：`"tr"`（右上）, `"tl"`（左上）, `"br"`（右下）, `"bl"`（左下）, `"rc"`, `"lc"`, `"tm"`, `"bm"`, `"cc"` 等。
  - 1コマに複数セリフがある場合は、日本漫画の視線順に **第1セリフを `"tr"`、第2セリフを `"tl"` または `"bl"`** に置きます。
- **`max_chars`**：縦書き1列あたりの最大文字数目安（通常 `9`〜`11` 文字）。`render_manga.py` の `split_vertical_columns()` が禁則文字（`。、！？）」』…ー〜・`）を自動処理し、2連続以上の感嘆符・疑問符（`！？`, `!!`）は縦中横（`<span class="tcy">`）で横並びに整形します。

---

## 3. 組版エンジン実行コマンドと出力ファイル

```powershell
# 通常ビルド（panels/ にある画像をそのまま組版）
python engine/render_manga.py works/<work_id>

# 全コマに白黒トーン補正を再適用してから組版する場合
python engine/render_manga.py works/<work_id> --monochrome
```

### 自動生成される出力一覧（`works/<work_id>/output/`）
- `page-01.html` 〜 `page-NN.html`：各ページ組版HTML
- `page-01.png` 〜 `page-NN.png`：Headless Edge/Chrome で出力した厳密 `1414x2000px` PNG
- `reader.html`：右→左進行対応のブラウザ漫画ビューア（`←` キー／画像左半分クリックで次ページ）
- `print.html`：A4印刷用一覧HTML
- `manga.pdf`：A4縦サイズ・`/ViewerPreferences /Direction /R2L`・`TwoPageRight` 設定済みPDF（ページ数・サイズ・R2Lフラグを出力後に自動アサート検証）
- `works/<work_id>/resolved_prompts.json`：全コマの展開済みプロンプト・解像度一覧
