# SDXL 画風固定・時代考証・プロンプト設計・Google Colab 運用ガイド

巻1（56コマ）〜巻7（72コマ）の制作と検証で確立した、**横山光輝ふう昭和歴史劇画・白黒Gペン画風を破綻なく安定出力し、時代考証や難関構図にも対応するための実証済みレシピ** です。

---

## 1. 実証済みモデル・パイプライン構成（巻1採用設定）

| 項目 | 設定値 | 理由・検証結果 |
| --- | --- | --- |
| **ベースモデル** | `cagliostrolab/animagine-xl-3.1` | 長文・Compel重み付きでもセピア霧化や格子ノイズ破綻を起こさず、1パスで極めて安定した白黒Gペン線画を出力する |
| **variant 指定** | なし（`None`） | `Animagine XL 3.1` リポジトリに `.fp16.safetensors` が存在しないため `variant='fp16'` を渡すとエラーになる |
| **スケジューラ** | `EulerAncestralDiscreteScheduler` | `Animagine XL 3.1` 公式推奨（epsilon予測モデル） |
| **ステップ / CFG** | `NUM_STEPS = 28`, `GUIDANCE_SCALE = 6.5` | 線がシャープで黒潰れ・焼き付きが起きないスイートスポット |
| **長文処理** | `compel` (`ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED`, `requires_pooled=[False, True]`, `truncate_long_prompts=False`) | CLIP 77トークン上限をチャンク分割で解消。1プロンプトの上限は **150トークン（75×2チャンク）** に設定（`PROMPT_TOKEN_BUDGET = 150`） |
| **スタイル参照** | `h94/IP-Adapter` (`sdxl_models/ip-adapter_sdxl.safetensors`) + `works/<id>/style_ref.png` | 1ページ目〜最終ページまでGペンタッチと白黒階調の統一感を担保 |
| **モノクロ後処理** | `apply_manga_monochrome(black_point=0, white_point=216, gamma=0.80)` | 黒付近（0）を潰さずに背景白地だけを飛ばし、衣服の折り目や暗部ペンタッチの明暗を残す |

---

## 2. `IP-Adapter` スケールの条件分岐ルール（極めて重要）

`style_ref.png` には「髭の男性2人」が描かれているため、シーン種別ごとにスケールを切り替えないと背景に人物影が出たり女性が男性化したりします。

1. **通常コマ・男性・複数人コマ**：`ip_scale = 0.45` 〜 `0.55`
   - `0.75` 以上にすると参照画像の「複数人構図」に引っ張られて `1boy` が2人になるため `0.45`〜`0.55` に抑える。
   - **時代考証を強めたい巻（巻6・巻7の秦代以降など）** では、時代準拠の `style_ref.png` を用意したうえで **`0.55`** を使うと、秦漢深衣・高冠・札甲の質感とGペンタッチの一貫性が一段と安定する。
2. **女性単体コマ（`1girl` のみ、男性タグなし）**：`ip_scale = 0.15`
   - `style_presets.py` 側で男性向け顔タグ・`anime girl` を外し、`NEG_EXTRA_FEMALE`（`beard, mustache...`）と `NEG_EXTRA_SOLO`（`2girls, 3girls...` 含む）に切り替える。
   - さらに `sdxl_tags` に **`old woman` または `elderly`** が含まれる場合は、自動的に老婦向け顔タグ（`deeply wrinkled aged face, weathered lines, sunken stern eyes, gray white hair`）へ切り替わる。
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

### ルール⑦：150トークン上限の設定（`PROMPT_TOKEN_BUDGET = 150`）
- Animagine XL 3.1 の CLIP テキストエンコーダは `max_position_embeddings = 77`（HF 設定）なので、1回の CLIP 呼び出しは 77 トークン（内容 75）まで。**`tokenizer.model_max_length` や `Compel(model_max_length=150)` を 150 にしても CLIP 側が 77 埋め込みしか持たずエラー／破綻する**。
- 150 トークンまで使う正攻法は **チャンク分割（Compel `truncate_long_prompts=False`）**。75 トークン×2チャンク = 150 トークンが 1 プロンプトの実用上限（Animagine XL 3.x の学習設定は kohya `max_token_length = 225` = 3 チャンク）。
- `engine/style_presets.py` の `build_panel_prompt(script, panel, tokenizers=[pipe.tokenizer, pipe.tokenizer_2], max_tokens=PROMPT_TOKEN_BUDGET)` が、Compel が実際にエンコードする内容トークン数（`count_clip_tokens`）を測り、150 を超える分を自動で切り詰める：
  - **positive**：人数タグ・`STYLE_COMPEL_PREFIX`・顔タグ・`STYLE_COMPEL_SUFFIX_BASE` を残し、情景タグ列（`sdxl_tags` の人数タグ以降）の末尾から落とす。
  - **negative**：圧縮ベースネガ（`STYLE_NEGATIVE_COMPACT`）＋人数系ネガ＋`era_negative`（先頭優先）＋`neg_extra`（吹き出し・テキスト抑止を優先）の順で 150 以内に収める。
- 固定オーバーヘッドは positive 側だけで約 72 トークン（prefix 30・face 25・suffix 14 ほか）。情景タグに使えるのは約 78 トークンなので、脚本側の `sdxl_tags` は情景・動作を先に簡潔に書くこと。
- 既定は 150。225 に変えたい場合は Notebook の `PROMPT_TOKEN_BUDGET_OVERRIDE = 225`（再生成スクリプトは globals の同名変数を読む）を設定する。
- また `pipe.load_ip_adapter()` 併用時に **`pipe.enable_attention_slicing()` は絶対に呼ばないこと**（`IPAdapterAttnProcessor` が上書きされ `AttributeError: 'tuple' object has no attribute 'shape'` でクラッシュする）。VRAM節約には `pipe.vae.enable_slicing()` と `pipe.vae.enable_tiling()` のみを使用する。

---

## 4. 時代考証対応（秦漢衣装・冠・メタ描画抑制）

巻6（秦紀一）・巻7（秦紀二）の制作で追加された、`engine/style_presets.py` および `script.json` の時代考証ルールです。

1. **時代準拠 `style_ref.png` の更新と継承**
   - 巻1〜巻5（戦国・周代）は `works/vol01/style_ref.png` を継承。
   - 巻6（秦紀）以降は、秦漢様式の **深衣**（`overlapping V-neck silk Shenyi robe`・広袖・腰帯）・**高冠**（`tall black lacquer official cap`）・**秦兵札甲**（`Terracotta style square-plated lamellar armor`）を描いた `works/vol06/style_ref.png` を新規作成し、同時代を扱う後続巻（`works/vol07` 等）へそのまま継承する。
2. **`era_negative` による時代不整合の一括排除**
   - `script.json` のトップレベル `"era_negative"` に以下を設定し、日本甲冑・清朝立領・西洋王冠等の混入を防ぐ：
     - 例：`(katana, curved sword, samurai armor)1.35, (standing collar, mandarin collar, high neck collar)1.3, (spiked crown, pointed crown, european crown, western crown, medieval armor, huge pauldrons, shoulder pads, epaulets, cape)1.35, (christian cross, crucifix, cross symbol)1.35, (modern clothes, necktie)1.3`
3. **`neg_extra` ＆ 強化ベースネガティブによるメタ描画抑止**
   - `STYLE_NEGATIVE_BASE` 側で `(speech bubble)1.4, (dialogue box)1.4, (text)1.4, (comic book)1.35, (manga page)1.35, (open book)1.35, (split panel)1.35, (2koma)1.35, (framed portrait)1.3` 等を常時抑止。
   - それでも書物・分割枠・新聞等へ化けやすいコマには、パネル側の `"neg_extra"` で `(open book)1.5, (split panel)1.5` のように追加重み付けを行う。

---

## 5. ハイブリッド画像生成フロー（難関コマへの別画像生成AI併用）

`Animagine XL 3.1 + IP-Adapter` だけでは構造破綻や誤解釈が避けにくい以下2パターンのコマは、**Colab 一括生成の前に** 高精度画像生成ツール（`image-generator` 等）で直接ベース画を作成して組み込みます（`SKIP_EXISTING = True` により Colab 側で自動スキップされ、画風も違和感なく統一できます）。

1. **適用対象となる難関コマ**
   - **冕冠・平天冠（`Mianguan`：前後に玉藻が垂れる平らな天板冠）** を戴く秦王・皇帝が主役となる横長大ゴマ（例：`vol06` 咸陽大朝会 `p10_k01`、`vol07` 荊軻暗殺未遂 `p01_k01`・始皇帝即位 `p04_k01`・項羽の巡幸見物 `p12_k01`）。
   - **特殊な大道具・物理アクション** が必須のコマ（例：`vol07` 博浪沙の百二十斤鉄椎投擲 `p05_k05` — SDXL では鉄椎がダンベルや木板に化けやすいため別生成）。
2. **作成・白黒同化手順（必須）**
   1. コマ枠に近いアスペクト比で「`pure black and white Japanese historical gekiga G-pen lineart matching style_ref.png, zero text/speech bubbles/borders`」を明示して生成する（セリフ・ナレーションが載る上端・右上・左端は余白を広めに取る）。
   2. 出力画像を `PIL`（`ImageOps.fit(..., method=Image.LANCZOS, centering=...)` またはアスペクト比一致トリミング）で **`engine/layouts.py` が定める対象コマの正確な出力ピクセルサイズ**（例：`6_wide_top` 上段は `1286x520`、`6_classic` 5コマ目は `668x584`）へ合わせる。
   3. 未加工画像を `panels/pXX_kYY.raw.png` に保存しつつ、`style_presets.apply_manga_monochrome(out_path, black_point=0, white_point=216, gamma=0.80, keep_raw=False)` を実行して `panels/pXX_kYY.png` を保存し、SDXL 生成コマと紙白・黒インク階調・線を完全に揃える。

---

## 6. Google Colab 実行・リテイク時の運用コツ

1. **ランタイム選択**：必ず **T4 High-RAM**（システムメモリ 約51GB）または **L4 High-RAM** を選ぶ（通常 T4 の 12.67GB RAM では `image_encoder` 読み込みで OOM になる）。
2. **ページ分割バッチ実行**：全60〜70コマを一気に回すより、3ページ単位（例：`TARGET_PAGES = [1, 2, 3]` → `[4, 5, 6]` → `[7, 8, 9]` → `[10, 11, 12]`）で回すと途中検品と手戻りが安全・高速になる（`pipe` はメモリに残るため切替ロスはほぼゼロ）。
3. **ピンポイント・リテイク手順**：全コマ検品で NG が出た場合は、**該当する `panels/pXX_kYY.png` だけを削除** し、`script.json` の該当コマの `sdxl_tags` / `neg_extra` やノートブックの `BASE_SEED`（例：`+2000`）を更新したうえで `TARGET_PAGES = [該当ページ番号]`・`SKIP_EXISTING = True` にして再実行する（正常コマは `[SKIP]` される）。
4. **既存参照画像の保護**：スタイル基準画像 `style_ref.png` は `panels/` の外（`works/<work_id>/style_ref.png`）に独立保存しておき、`panels/` を全削除・全再生成しても失われないようにする。
5. **作業終了時の後処理**：全生成後は Colab 画面の「ランタイムを接続解除して削除」を実行し、`colab/generate_panels_sdxl.ipynb` の設定値（`WORK_REL_DIR = 'works/vol01'`, `TARGET_PAGES = None`, `BASE_SEED = 403001`, `IP_ADAPTER_CHAR_SCALE = 0.45`）とセル出力クリアを戻しておく。
