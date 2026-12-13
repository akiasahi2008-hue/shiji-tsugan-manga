# SDXL 画風固定・プロンプト設計・Google Colab 運用ガイド

巻1（56コマ）の試行錯誤で確立した、**横山光輝ふう昭和歴史劇画・白黒Gペン画風を破綻なく安定出力するための実証済みレシピと注意点** です。

---

## 1. 実証済みモデル・パイプライン構成（巻1採用設定）

| 項目 | 設定値 | 理由・検証結果 |
| --- | --- | --- |
| **ベースモデル** | `cagliostrolab/animagine-xl-3.1` | 長文・Compel重み付きでもセピア霧化や格子ノイズ破綻を起こさず、1パスで極めて安定した白黒Gペン線画を出力する |
| **variant 指定** | なし（`None`） | `Animagine XL 3.1` リポジトリに `.fp16.safetensors` が存在しないため `variant='fp16'` を渡すとエラーになる |
| **スケジューラ** | `EulerAncestralDiscreteScheduler` | `Animagine XL 3.1` 公式推奨（epsilon予測モデル） |
| **ステップ / CFG** | `NUM_STEPS = 28`, `GUIDANCE_SCALE = 6.5` | 線がシャープで黒潰れ・焼き付きが起きないスイートスポット |
| **長文処理** | `compel` (`ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED`, `requires_pooled=[False, True]`) | CLIP 77トークン上限による後半タグ切り捨てを完全に解消 |
| **スタイル参照** | `h94/IP-Adapter` (`sdxl_models/ip-adapter_sdxl.safetensors`) + `works/<id>/style_ref.png` | 1ページ目〜最終ページまでGペンタッチと白黒階調の統一感を担保 |
| **モノクロ後処理** | `apply_manga_monochrome(black_point=0, white_point=216, gamma=0.80)` | 黒付近（0）を潰さずに背景白地だけを飛ばし、衣服の折り目や暗部ペンタッチの明暗を残す |

---

## 2. `IP-Adapter` スケールの条件分岐ルール（極めて重要）

`style_ref.png` には「髭の男性2人」が描かれているため、シーン種別ごとにスケールを切り替えないと背景に人物影が出たり女性が男性化したりします。

1. **通常コマ・男性・複数人コマ**：`ip_scale = 0.45`
   - `0.75` 以上にすると参照画像の「複数人構図」に引っ張られて `1boy` が2騎になるため `0.45` に抑える。
2. **女性単体コマ（`1girl` のみ、男性タグなし）**：`ip_scale = 0.15`
   - かつ `style_presets.py` 側で `STYLE_COMPEL_FACE_TAGS`（太眉・角ばった顎）とネガティブの `anime girl` を外し、`STYLE_COMPEL_FEMALE_TAGS` ＋ `NEG_EXTRA_FEMALE`（`beard, mustache...`）に切り替える。
3. **無人風景・象徴カット（`no humans`）**：`ip_scale = 0.0`
   - `0.25` でも鎧武者の影が映り込むことがあるため完全に `0.0` にし、`NEG_EXTRA_SCENERY` を併用する。

---

## 3. `sdxl_tags` の書き方規約（必ず守るべき6ルール）

`engine/style_presets.py` の `build_panel_prompt()` は先頭にある人数／無人タグを切り出し、**第1トークン群（Chunk 1）に「人数タグ ＋ モノクロ・劇画タグ」の両方が収まるよう** 並べ替えます。

### ルール①：先頭に人数・無人タグを置く
- 1人男性：`1boy, ...`（`style_presets.py` が自動で `1boy, solo` を付与し `NEG_EXTRA_SOLO` で2人目を抑止）
- 1人女性：`1girl, ...`（背景群衆がある `p07_k04` 等は `1girl, crowd, ...` とし `solo` を抑止）
- 2人組：`2boys, duo, ...`
- 3人組：`3boys, trio, ...`
- 群衆・合戦：`multiple boys, ...`
- 無人風景・象徴物：`no humans, scenery, ...`

### ルール②：モノクロ・漫画タグを後半へ追いやらない（`style_presets.py` で担保済み）
- 長文プロンプトで `monochrome, manga` が 77 トークン以降（第2チャンク）に押し出されると、背景や室内シーン（特に `oil lamp` 等）が薄いセピア色・白飛び霧に崩壊する。必ず `STYLE_COMPEL_PREFIX` として冒頭チャンクに置くこと。

### ルール③：3人・2人の描き分けでは「二重カウント」と「若者年齢指定の暴走」を避ける
- **NG例**：`3boys, trio, exactly three men only, three adult ancient chinese men ...: on the left, (beardless adult man, mature male, 25 years old)1.4; ...`
  - 「3人の古風な武将」＋「(25歳)1.4」が **3 + 1 = 4人** と解釈され、奥に4人目の小柄なキャラが増殖しやすい。また `:` や `;` は不要。
- **OK例**：`3boys, trio, Warring States hanfu robes, inside dark military tent with oil lamp, secret council, left man (beardless young adult strategist, no facial hair)1.25 in dark hooded cloak, center man middle-aged lord with black beard and flat jade crown, right man elderly slim lord with white goatee and tall scholar cap`
  - 人物ごとに `left man ..., center man ..., right man ...` と簡潔なカンマ区切りで記述する。

### ルール④：Compel の重み付け記法は `(phrase)1.25`（コロン禁止）
- Compel ライブラリは AUTOMATIC1111 形式の `(word:1.25)` ではなく **`(word)1.25`** を使う。コロンを入れると期待通りの重み付けにならない。

### ルール⑤：誤解釈されやすい禁止・回避語彙（巻1での実測知見）
| 避けるべき表現 | 起きる誤描画 | 代替表現 |
| --- | --- | --- |
| `winged hat` / `winged official hat` | 頭や肩から本当に鳥の羽が生える | `Song dynasty scholar cap`, `black official cap` |
| `roaring tiger with wings` のみ | 二足歩行の筋肉質な虎人間になる | `quadruped four-legged wild tiger beast with giant spread eagle wings leaping on all fours` ＋ 負プロンプト `humanoid, anthro, furry` |
| `2boys, horse, ...`（騎手なし） | 馬の頭を持った人間（馬頭怪人）に融合する | 人物だけ (`1boy`) に絞るか、騎手と馬を明確に分離して記述する |
| `broken seal and banner` のみ | 兜・鎧で跪く首なし人物に見える | `cracked square carved white jade seal stone lying beside fallen wooden flagpole flat on empty stone floor` ＋ 負プロンプト `helmet, armor, hood, kneeling` |
| `crosshatching`（Pass 1） | 背景や馬体が方眼紙・格子模様に崩壊する | `high contrast ink`, `detailed folds`, `dramatic shading` を使う |
| `traditional media`, `clean white background` | 暗部や室内の絵が薄いセピア紙・白紙になる | 除外し、`STYLE_COMPEL_PREFIX` の `(monochrome)1.25, (manga)1.25, black ink lineart` で締める |

### ルール⑥：Compel + CPUオフロード環境での必須パッチ（`colab/generate_panels_sdxl.ipynb` 実装済み）
- Diffusers で `pipe.enable_model_cpu_offload()` を有効にした状態で重み付き `(word)1.25` を Compel に渡すと、`empty_z` 周りで `CPU tensor vs CUDA tensor` エラーが出る。
- 対策として `compel.conditioning_provider` の各プロバイダ（`embedding_providers` または `text_encoder.providers`）の `_encode_token_ids_to_embeddings` を `.to('cuda')` にラップするパッチを必ず当てる。
- また `pipe.load_ip_adapter()` 併用時に **`pipe.enable_attention_slicing()` は絶対に呼ばないこと**（`IPAdapterAttnProcessor` が上書きされ `AttributeError: 'tuple' object has no attribute 'shape'` でクラッシュする）。VRAM節約には `pipe.vae.enable_slicing()` と `pipe.vae.enable_tiling()` のみを使用する。

---

## 4. Google Colab 実行時の運用コツ

1. **ランタイム選択**：必ず **T4 High-RAM**（システムメモリ 約51GB）または **L4 High-RAM** を選ぶ（通常 T4 の 12.67GB RAM では `image_encoder` 読み込みで OOM になる）。
2. **長時間バッチはページ分割実行が安全**：全50〜60コマを一気に回すより、15〜20コマ単位（例：`TARGET_PAGES = [2, 3, 4]` → `[5, 6, 7]` → `[8, 9]`）で回すと途中確認と失敗時の手戻りが楽になる（`pipe` はメモリに残るため切替ロスはほぼゼロ）。
3. **既存参照画像の保護**：スタイル基準画像 `style_ref.png` は `panels/` の外（`works/<work_id>/style_ref.png`）に独立保存しておき、`panels/` を全削除・全再生成しても失われないようにする。
4. **作業終了時の切断**：全生成後は Colab 画面の「ランタイムを接続解除して削除」を実行し、コンピュートユニットの無駄消費を防ぐ。
