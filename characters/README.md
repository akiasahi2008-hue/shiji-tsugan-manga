# キャラクター一貫性（人物設定画 ＋ キャラクターLoRA）

同じ人物がコマごとに別人の顔・衣装・冠になるのを防ぐための仕組みです。
「時代・役割別の人物設定画で見た目を固定」「主要人物はLoRAで顔と衣装を固定」「複数人コマは登場順・トリガーで制御」の3段構えで運用します。

## 構成

```text
manga/
├── characters/
│   ├── registry.json          # 全人物の台帳（188人・全14巻の登場人物）
│   ├── <char_id>/
│   │   ├── sheet.png          # 共通の人物参照画像（主要114人に生成済み）
│   │   ├── sheet_prompt.txt   # 生成時のプロンプト記録
│   │   ├── lora.safetensors   # キャラクターLoRA（主要4人に学習済み・fp16）
│   │   └── train/             # LoRA学習データ（varNN.png + varNN.txt）
│   └── README.md
├── engine/character_refs.py   # 参照画像選択・トリガー挿入・LoRA有効化ヘルパー
└── colab/
    ├── build_character_sheets.py          # 人物設定画の一括生成（時代別style_ref）
    ├── generate_female_portraits_sdxl_base.py # 呂后・虞美人用（SDXL baseで歴史画寄りに）
    ├── prepare_character_lora_dataset.py  # 学習用バリエーション生成
    ├── train_character_lora.py            # 軽量LoRA学習（UNet LoRA）
    ├── regenerate_all_volumes.py          # 巻1〜14の全コマ再生成
    ├── run_han_batch.py / retake_panels.py # コマ生成・リテイク（参照・LoRA自動適用）
    └── test_character_refs.py             # 参照効果のテスト生成
```

## registry.json の項目

- `era`: `周`（巻1〜5） / `秦`（巻6〜8） / `漢`（巻9〜14） / `宋`（司馬光のみ）
- `trigger`: 固有トリガートークン（例 `zztj_liu_bang`）
- `appearance_en`: 顔・髪型・年齢などの人物固定記述
- `costume_lock_en`: 時代・身分に合わせた固定衣装
  - 周：周代の広袖深衣・周冠、戦国式甲冑
  - 秦：秦代の黒い官袍・秦冠、秦式札甲、戦国秦の衣服
  - 漢：曲裾深衣・交領右衽・進賢冠・通天冠・漢式札甲・匈奴の毛皮帽・南越の衣冠
  - 宋：司馬光のみ宋式儒袍
- `sheet`: `characters/<id>/sheet.png`
- `lora`: `characters/<id>/lora.safetensors`
- `main`: 全14巻の登場コマ数 >= 3（設定画一括生成対象・114人）
- `panel_count`, `source_vols`

## 運用フロー

### 1. 人物設定画を生成する
Colab で `generate_panels_sdxl.ipynb` の Cell 1〜4 を実行後:

```python
exec(open('/content/drive/MyDrive/史書/資治通鑑/manga/colab/build_character_sheets.py', encoding='utf-8').read(), globals())
```

- 既存 `sheet.png` はスキップ。`CHARACTER_SHEET_ONLY_OVERRIDE = [...]` で個別に再生成。
- `era` に応じて `works/vol01/style_ref.png`（周） / `works/vol06/style_ref.png`（秦・漢）を自動選択。
- **呂后・虞美人のみ**は Animagine のアニメ顔バイアスを避けるため、`generate_female_portraits_sdxl_base.py` で SDXL base から歴史画寄りの肖像を生成し、採用画像（`base2_lv_hou_015.png`, `base2_yu_ji_015.png`）を `sheet.png` に配置しています。

### 2. コマ生成時に参照画像を自動適用する
`engine/character_refs.py` が、パネルに登場する人物のうち `sheet.png` がある最初の人物を主役参照として IP-Adapter に渡します。

- 参照あり（LoRAなし）: 単独コマ `0.30` / 複数人コマ `0.24`
- 参照あり（LoRAあり）: 単独コマ `0.18` / 複数人コマ `0.15`（LoRAに人物を任せ、参照は弱め）
- 参照なし: 共通 `style_ref`（0.45）、無人の風景は0
- LoRA適用強度: `DEFAULT_CHAR_LORA_WEIGHT = 0.60`

### 3. キャラクターLoRA（主要人物）
```python
# 学習データ生成
LORA_DATASET_TARGETS_OVERRIDE = ['liu_bang', 'liu_heng', 'xiang_yu', 'han_xin']
exec(open('/content/drive/MyDrive/史書/資治通鑑/manga/colab/prepare_character_lora_dataset.py', encoding='utf-8').read(), globals())

# LoRA学習（L4で約3.5〜4分/人・768px・rank16・180〜220steps）
LORA_TARGETS_OVERRIDE = ['liu_bang', 'liu_heng', 'xiang_yu', 'han_xin']
LORA_STEPS_OVERRIDE = 180
exec(open('/content/drive/MyDrive/史書/資治通鑑/manga/colab/train_character_lora.py', encoding='utf-8').read(), globals())
```

- 保存形式は diffusers 読み込み用キーへ正規化し fp16化（約46MB/人）。`train_character_lora.py` はこの形式で保存します。
- 主要4人（劉邦・文帝・項羽・韓信）に学習済み。他の人物は設定画参照＋固定衣装プロンプトで運用し、必要に応じて追加学習できます。

### 4. 巻1〜14の全コマ再生成
```python
exec(open('/content/drive/MyDrive/史書/資治通鑑/manga/colab/regenerate_all_volumes.py', encoding='utf-8').read(), globals())
```
- 各巻の `style_ref.png` を自動使用し、設定画・LoRAを適用して全881コマを再生成します（20 steps・約2時間40分 on L4）。
- 進捗は `colab/.regen_progress.json` に記録（gitignore）。中断時は再実行で続きから再開します。
- 実行後、`python engine/render_manga.py works/volXX` で各巻のページPNG・HTML・PDF・readerを再出力します。

### 5. 複数人コマの扱い
- `characters` 配列は「画面の主役 → 脇役」の順（参照画像は先頭優先）。
- LoRA付き人物は各トリガーを自動挿入し、複数アダプターを重み付きで有効化（非該当は重み0）。
- 参照画像は1枚のみのため、重要コマは単独カットに分けるのが確実です。
- 左右を分けた完全なリージョナルAttention制御は今後の拡張項目です。

## 注意点
- 設定画参照・LoRAで大きく揺れは減りますが、同一顔・同一衣装を100%保証するものではありません。設定画自体の品質（正面・顔と冠・衣装）が重要です。
- 女性2人（呂后・虞美人）は SDXL base 生成のため、他キャラクターよりやや写実的なタッチです。
- 既存巻1〜14は2026-12-17に新方式で全コマ再生成・再組版済みです。
