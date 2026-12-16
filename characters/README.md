# キャラクター一貫性（人物設定画 ＋ キャラクターLoRA）

同じ人物がコマごとに別人の顔・衣装・冠になるのを防ぐための仕組みです。
「人物設定画で見た目を固定」「主要人物はLoRAで顔と衣装を固定」「複数人コマは登場順・トリガーで制御」の3段構えで運用します。

## 構成

```text
manga/
├── characters/
│   ├── registry.json          # 全人物の台帳（188人・9〜14巻の登場人物を収録）
│   ├── <char_id>/
│   │   ├── sheet.png          # 共通の人物参照画像（IP-Adapter用・主要45人に生成済み）
│   │   ├── sheet_prompt.txt   # 生成時のプロンプト記録
│   │   ├── lora.safetensors   # キャラクターLoRA（主要人物に学習済み）
│   │   └── train/             # LoRA学習データ（varNN.png + varNN.txt）
│   └── README.md              # このファイル
├── engine/character_refs.py   # 参照画像選択・トリガー挿入・LoRA有効化ヘルパー
└── colab/
    ├── build_character_sheets.py        # 人物設定画の一括生成
    ├── prepare_character_lora_dataset.py# 学習用バリエーション生成
    ├── train_character_lora.py          # 軽量LoRA学習（UNet LoRA）
    ├── run_han_batch.py                 # コマ一括生成（参照・LoRA自動適用）
    ├── retake_panels.py                 # ピンポイント再生成（参照・LoRA自動適用）
    └── test_character_refs.py           # 参照効果のテスト生成
```

## registry.json の項目

- `trigger`: 固有トリガートークン（例 `zztj_liu_bang`）
- `appearance_en`: 顔・髪型・年齢などの人物固定記述
- `costume_lock_en`: 時代・身分に合わせた固定衣装（漢代の曲裾深衣・交領右衽・進賢冠・通天冠・漢式札甲・匈奴の毛皮帽など）
- `sheet`: `characters/<id>/sheet.png` への相対パス
- `lora`: `characters/<id>/lora.safetensors` への相対パス
- `main`: 主要人物フラグ（9〜14巻の登場コマ数 >= 3）。設定画の一括生成対象
- `source_vols`: 登場巻

## 運用フロー

### 1. 人物設定画を生成する
Colab で `generate_panels_sdxl.ipynb` の Cell 1〜4 を実行後、`colab/build_character_sheets.py` を実行します。

```python
exec(open('/content/drive/MyDrive/史書/資治通鑑/manga/colab/build_character_sheets.py', encoding='utf-8').read(), globals())
```

- 既存の `sheet.png` はスキップ。`CHARACTER_SHEET_FORCE_OVERRIDE = True` で上書き再生成。
- 個別に作り直す場合: `CHARACTER_SHEET_ONLY_OVERRIDE = ['liu_bang']` を先にセット。
- 生成プロンプトは `appearance_en` + `costume_lock_en`。ヨーロッパ風の冠・頭巾・トーガ等をネガティブで抑制。

### 2. コマ生成時に参照画像を自動適用する
`engine/character_refs.py` が、パネルに登場する人物のうち `sheet.png` がある最初の人物を主役参照として IP-Adapter に渡します。

- 参照あり（LoRAなし）: 単独コマ `0.30` / 複数人コマ `0.24`
- 参照あり（LoRAあり）: 単独コマ `0.18` / 複数人コマ `0.15`（LoRAに人物を任せ、参照は構図を縛らない弱め）
- 参照なし: 従来の共通 `style_ref`（0.45、無人は0）
- 参照画像のスケールを高くしすぎると構図まで参照画像に引っ張られるため、従来の0.55から引き下げています。

### 3. キャラクターLoRA（主要人物）
```python
# 3-1. 学習データ生成（sheet.pngから10ポーズ/表情のバリエーション）
LORA_DATASET_TARGETS_OVERRIDE = ['liu_bang', 'liu_heng', 'xiang_yu', 'han_xin']
exec(open('/content/drive/MyDrive/史書/資治通鑑/manga/colab/prepare_character_lora_dataset.py', encoding='utf-8').read(), globals())

# 3-2. LoRA学習（L4で約4分/人・768px・rank16・180〜220steps）
LORA_TARGETS_OVERRIDE = ['liu_bang', 'liu_heng', 'xiang_yu', 'han_xin']
LORA_STEPS_OVERRIDE = 180
exec(open('/content/drive/MyDrive/史書/資治通鑑/manga/colab/train_character_lora.py', encoding='utf-8').read(), globals())
```

- 生成時は `characters/<id>/lora.safetensors` があれば自動ロードされ、`activate_character_loras()` が `trigger` を `sdxl_tags` の人数タグ直後へ挿入します。
- LoRAの適用強度は `character_refs.DEFAULT_CHAR_LORA_WEIGHT = 0.60`。強すぎると構図・背景まで寄るため、学習データは `train/` にポーズ・背景を増やすと安定します。
- 主要4人（劉邦・文帝・項羽・韓信）には LoRA を学習済み。他の主要人物は設定画参照＋固定衣装プロンプトで運用し、必要に応じて同じ手順で追加できます。

### 4. 複数人コマの扱い
- `script.json` の `characters` 配列は「画面の主役 → 脇役」の順に記述します（参照画像は先頭優先）。
- LoRA付き人物が複数いる場合は、各人物のトリガーが自動でプロンプトへ挿入され、複数アダプターが有効化されます。
- 参照画像は1枚のみ使うため、重要コマは単独カットに分けるか、`characters` の先頭を主役にしてください。
- 地域別制御（左右で別人を固定するリージョナル制御）まで行う場合は、LoRAトリガーを左右のプロンプトに分けたリージョナルAttentionの追加実装が必要です（本構成ではまず設定画＋LoRA＋主役参照で実用上の一貫性を確保）。

### 5. 既存巻への適用
- 既存の巻1〜14は再生成していません。新しい `run_han_batch.py` / `retake_panels.py` / ノートブックは設定画とLoRAを自動適用するので、対象コマを削除して再生成すれば新しい方式でリテイクできます。
- 巻10〜14の主要人物にはすでに `characters/<id>/sheet.png` があります。

## 注意点
- LoRAは顔・衣装の一貫性を大きく改善しますが、100%同一の顔・冠を保証するものではありません。設定画の冠や衣装が崩れているとLoRAもそれを学習するため、`sheet.png` の検品（正面・顔と冠が枠内）が重要です。
- 女性（呂后・虞美人）は `DEFAULT_FEMALE_IP_SCALE` を低めにしています。必要なら設定画を再生成してください。
