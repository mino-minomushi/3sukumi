# snake（ヘビ：アオダイショウ）

[@akiweb8528](https://x.com/akiweb8528) 担当のヘビパートです。実寸（全長 1.46 m、鱗 6,816 枚）の手続き造形アオダイショウ（*Elaphe climacophora*）を、[`slug/metadata.json`](../slug/metadata.json) のカメラ・光源・スケールに合わせて収録しています。

2D 動画合成用の透過動画一式（`videos/`）と、`symplect3d` v0.3.0 の同一 3D 空間（相互影・地面影・1 フレーム Beauty ⇔ Clay 切り替え）へそのまま合流できる **連番三角形メッシュ生成ツール＋外部依存ゼロの Rust ローダー** の両方を同梱しています。

![アオダイショウの 9 コマ一覧（透過部分は市松模様）](videos/snake-nobg-preview.png)

## 収録ファイル

| パス | 内容 |
| --- | --- |
| [`videos/snake-nobg-alpha.webm`](videos/snake-nobg-alpha.webm) | 1920×1080、24 fps、15.0 秒（360 フレーム）、VP9 `yuva420p`（ストレートアルファ） |
| [`videos/snake-nobg-black.mp4`](videos/snake-nobg-black.mp4) | H.264 High@4.1、黒背景（アルファ乗算済み premultiplied） |
| [`videos/snake-nobg-mask.mp4`](videos/snake-nobg-mask.mp4) | H.264 High@4.1、白黒アルファマット |
| [`videos/snake-nobg-preview.png`](videos/snake-nobg-preview.png) | 市松模様背景の 9 コマ一覧 |
| [`metadata.json`](metadata.json) | カメラ・光源・寸法・1 秒ごとの吻端トラック座標（右手系・Y-up・mm） |
| `python/` + `data/appearance.npz` | 手続きメッシュ生成コード（NumPy / SciPy）、Cycles 頂点色・粗さベイク器とベイク済み外観データ |
| `src/` + `Cargo.toml` | [`symplect3d`](https://github.com/tuzuminami/symplect3d) v0.3.0 ベースのメッシュローダー（[`src/mesh_seq.rs`](src/mesh_seq.rs)）とレンダラー |

## 構図と前後関係（三すくみレイアウト）

- **奥行きレイヤー**: 全フレームを通じて `z = -135 mm 〜 -13 mm`（手前下段 `z ≈ -1 〜 +4.6 mm` を這うナメクジより奥）に位置します。2D 合成では **背景 → `snake` →（中景の `frog`）→ 最前面 `slug`** の順、または中景との前後関係に応じた重ね順でそのまま綺麗に収まります。
- **カエル用の空きスペース**: 画面の左〜中央中景（`x ≈ -55 〜 -10 mm`, `z ≈ -15 〜 -45 mm`、画面座標で左中段〜下段寄り）を大きく空けてあり、減速して止まったヘビが右奥から手前のナメクジと左中景へ視線と二股の舌を向ける芝居になっています。

## `symplect3d` 空間への連番メッシュ受け渡し（`3sukumi-mesh-v1`）

Blender が入っていない環境でも **Python 3（`numpy`, `scipy`）のみ** で、全 360 フレームのメートル単位・右手系 Y-up・リニア頂点色／粗さ付き連番三角形メッシュを数秒で展開できます。

```bash
cd snake
pip install -r requirements.txt
python3 python/export_mesh.py                 # 全 360 フレームを mesh/ に出力
python3 python/export_mesh.py --frames 0,260  # 指定フレームのみ出力
python3 python/export_mesh.py --frames 260 --ply-frames 260  # Blender / MeshLab 確認用の .ply も出力
```

### バイナリ仕様（リトルエンディアン・右手系 Y-up・SI メートル単位・地面 `y = 0`）

[`symplect3d::mesh::TriangleMesh::new`](https://github.com/tuzuminami/symplect3d) が面積ゼロの縮退三角形を拒否する仕様に合わせ、出力時点で縮退三角形の除去と頂点コンパクションを済ませています（216,705 頂点 / 302,308 三角形、全フレーム同一トポロジ）。

1. **`mesh/topology.bin`**（全フレーム共通の接続と外観属性）
   - `magic`: `8 bytes` = `b"3SKMTOP1"`
   - `vertex_count`: `u32`, `triangle_count`: `u32`, `flags`: `u32`（`bit 0 = 1` のとき末尾に `part_id` を含む）
   - `triangles`: `[[u32; 3]; triangle_count]`
   - `albedo_linear_rgb`: `[[f32; 3]; vertex_count]`（照明を含まないリニア sRGB `0.0..=1.0`）
   - `roughness`: `[f32; vertex_count]`（`0.0..=1.0`）
   - `part_id`: `[u8; vertex_count]`（4 バイト境界までゼロパディング。背鱗 `1`、側鱗 `2`、腹板 `3..=5`、頭板 `6..=9`、角膜＋虹彩 `10`、濡れた二股舌 `11`、鱗間皮膚 `12`、尾端 `13` — 基本 BSDF のみで描く場合は無視して `albedo` と `roughness` だけで完結します）
2. **`mesh/frames/{0000..0359}.bin`**（フレームごとの頂点座標と法線）
   - `magic`: `8 bytes` = `b"3SKMFRM1"`
   - `frame_index`: `u32`, `vertex_count`: `u32`, `flags`: `u32`（`bit 0 = 1` のとき `normals` を含む）
   - `positions_m`: `[[f32; 3]; vertex_count]`（SI メートル単位、右手系 Y-up）
   - `normals`: `[[f32; 3]; vertex_count]`（単位シェーディング法線）

Rust 側からは外部クレート不要の [`src/mesh_seq.rs`](src/mesh_seq.rs)（`MeshTopology::load` / `MeshFrame::load` / `build_mesh` / `sample`）を `collab/` にそのまま持ち込むだけで、`TriangleMesh` の構築と重心座標（`MeshHit::bary`）補間が動きます。

## 動画の再現手順と Beauty / Clay 分割デモ

Rust 1.85 以降、Python 3（`numpy`, `scipy`）、および `libvpx-vp9` / `libx264` 対応の FFmpeg が必要です（`mesh/` が未生成の場合は `cargo run` から自動的に `python/export_mesh.py` を呼び出します）。

```bash
cd snake
cargo run --release                       # 全 360 フレーム描画 + preview / videos / metadata 出力
cargo run --release -- --frames 0,120,260 # 指定フレームのみ PNG 描画
cargo run --release -- --resume           # 描画済みフレームを飛ばして再開
cargo run --release -- --encode-only      # frames/ の PNG から動画のみエンコード
```

`symplect3d::render::try_render_with` による **地面への 3D レイトレース影 ＋ 0 px 一致の Beauty | Clay 分割描画** は次のコマンドで単体確認できます。

```bash
cargo run --release -- --frames 260 --clay-shadow-demo clay_split_260.png
```

（任意）Blender 5.3 Cycles の手続きシェーダノード（[`python/shading.py`](python/shading.py)）から頂点外観テーブル `data/appearance.npz` 自体を再ベイクする場合は、`BLENDER_BIN=/path/to/blender python3 python/bake_appearance.py` を実行してください。

## ライセンス

リポジトリ全体の [MIT License](../LICENSE) に準拠します（`Copyright (c) 2026 AkiWeb Hakoniwa`）。外部テクスチャ画像や第三者アセットは一切使用していません。
