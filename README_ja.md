# 分子3Dビューア (Rustライブラリ)

Rustで書かれた軽量な3D分子可視化ライブラリです。[graphics](https://crates.io/crates/graphics)クレート（WGPUベース）をレンダリングに、[bio_files](https://crates.io/crates/bio_files)を分子データの解析に使用しています。

このライブラリは`MoleculeViewer`構造体を提供し、Rustアプリケーションに3D分子モデルのレンダリング機能を組み込むことができます。

## 機能

- **3D可視化**: 分子をボール・アンド・スティックモデルとしてレンダリングします。
  - 原子は球（スフィア）として描画されます。
  - 結合は円柱（シリンダー）として描画されます。
- **元素ごとの色分け**: 原子は元素の種類（C, H, O, N, S, P, Clなど）に基づいて色分けされます。
- **カメラ操作**: Arc-ball制御方式を使用したインタラクティブなカメラ操作（基底のグラフィックスエンジンにより提供）。
- **フライモード**: ビュー上で **F** を押すと一人称のフライ操作（`FlyCamera`）に切り替わる。カーソルは固定され、マウス移動で視点回転、**W/A/S/D** で移動、**Space**（または **Enter**）で上昇、**Shift+Space** で下降。**Esc** で元のオービット操作に戻る（視点は飛ばない）。`FlySettings` で感度・速度の調整や無効化ができる。
- **インタラクション**: 原子および結合のピッキング（選択）機能。
- **ファイルフォーマット**: `bio_files`を介した`.mol2`形式の読み込みヘルパー。



## 使用方法

基本的なビューアアプリケーションを作成する方法の例です：

```rust
use graphics::{run, Scene, UiSettings, GraphicsSettings, EngineUpdates, EntityUpdate, ControlScheme};
use lin_alg::f32::Vec3;
use moleucle_3dview_rs::{Molecule, MoleculeViewer};
use std::path::Path;

fn main() {
    // 1. ビューアの初期化
    let mut viewer = MoleculeViewer::new();

    // 2. 分子のロード
    if let Ok(mol) = Molecule::from_mol2(Path::new("Benzene.mol2")) {
        viewer.set_molecule(mol);
    }

    // 3. シーンの初期化
    let mut scene = Scene::default();
    scene.camera.position = Vec3::new(0.0, 0.0, -10.0);
    scene.input_settings.control_scheme = ControlScheme::Arc {
        center: Vec3::new(0.0, 0.0, 0.0),
    };

    // 4. 分子メッシュでシーンを更新
    viewer.update_scene(&mut scene);

    // 5. アプリケーションループの実行
    run(
        viewer,
        scene,
        UiSettings::default(),
        GraphicsSettings::default(),
        // 描画ハンドラ
        |viewer, scene, _dt| {
            if viewer.dirty {
                viewer.update_scene(scene);
                EngineUpdates {
                    meshes: true,
                    entities: EntityUpdate::All,
                    ..Default::default()
                }
            } else {
                EngineUpdates::default()
            }
        },
        // ... (その他のハンドラ)
        |_viewer, _event, _scene, _is_synthetic, _dt| EngineUpdates::default(),
        |viewer, event, scene, _dt| { /* ピッキングなどのイベント処理 */ EngineUpdates::default() },
        |viewer, ctx, scene| { /* 追加UIの描画 */ EngineUpdates::default() },
    );
}
```

完全な実行可能な例については、`examples/simple_viewer.rs`を参照してください。

## 外観に依らない背景色と輪郭線

`PresentationRenderer`（`Look` の各外観）・`SchematicRenderer`・`SketchRenderer` はそれぞれ独自の背景と線を持ちますが、ホスト側で外観とは独立に上書きできます。

- 背景色を指定する: `PresentationRenderer::set_use_look_background(false)`、スケマティックは `palette.background = None`（または `Some(色)`）、スケッチは `SketchBackground::FrameClearColor` にして、フレームの `clear_color` に不透明な色を渡す。深度キューはその色へフェードし、Porcelain/Titanium の背景影はその色の上に落ち、スケマティックのハローはその色で切り抜かれる。
- 輪郭線あり: プレゼンテーションは `set_outline(Some(look.outline_when_on()))`（線のない外観は `look::FORCED_OUTLINE_WIDTH_PX` 幅・テーマのインク色。ガラスでも描かれる）。スケマティックは `set_outline(Some(..))`、スケッチは正の幅。
- 輪郭線なし: `set_outline(None)`、スケッチは負の幅（ピクセルスケールは保持）。Editorial の原子ごとの線も輪郭線として消える。
- 書き出しは背景の設定に関わらず常に透明。既定のままなら各レンダラーの描画は従来と完全に同一。

## 原子ごとの描画形式と不透明度

モデルを区間（PDB の残基、セグメント、鎖）に分けて描き分けたいホストは、原子ごとに `AtomStyle`（`AtomMode` と不透明度）を渡せます。

```rust,no_run
use moleucle_3dview_rs::{AtomMode, AtomStyle, InteractiveMoleculeViewport};

fn show_parts(viewport: &mut InteractiveMoleculeViewport, part_of_atom: &[usize]) {
    let styles = part_of_atom
        .iter()
        .map(|&part| match part {
            0 => AtomStyle::opaque(AtomMode::BallStick),
            1 => AtomStyle::new(AtomMode::Spheres, 0.4), // 半透明の球
            _ => AtomStyle::opaque(AtomMode::Wireframe),
        })
        .collect();
    viewport.set_atom_styles(Some(styles));
}
```

- `MoleculeViewer` にも同じメソッドがあり、レンダラーを直接使う場合は `RenderFrameState::with_atom_styles` で渡す。`None`（既定）なら全原子が従来どおり全体のスタイルで描かれ、追加のパスも確保も発生しない。リストより後ろの原子は全体のスタイル・不透明で描かれる。
- 結合は色と同じく半分ずつ、それぞれ端の原子の形式で描かれる: `BallStick` はスティック、`Spheres` は何も描かず、`Wireframe` は線（結合の描かれない `Wireframe` 原子は小さな十字）。
- `Spheres` は `Circles` の球（ファンデルワールス半径の半分）。原子ごとの半径（`set_atom_radii`）は `BallStick` と `Spheres` の原子に重ねて効くので、空間充填にはファンデルワールス半径を渡す。
- `opacity` は色のアルファと分子全体の不透明度に掛かる。不透明な形状を先に描き、半透明の原子とその結合の半分を後から、原子・結合中心の視線方向の深度で奥から手前へ並べ、深度テストあり・深度書き込みなしでブレンドするので、奥のものが透けて見える。輪郭線のリムも原子と一緒に薄くなる。不透明度 `0` の原子は描かれずピックもされない（半透明の原子はピックできる）。透明背景の書き出しでも部分的なアルファが保たれる。

レンダラーごとの解釈:

| | `BallStick` | `Spheres` | `Wireframe` | 半透明 |
|---|---|---|---|---|
| `OffscreenRenderer` | 球 + スティック半分 | 球（スティックなし） | 線の半分 / 十字 | 整列してブレンド |
| `PresentationRenderer` | ボール＆スティック | ファンデルワールス球 | リコリス | 整列してブレンド（ガラスは順序非依存） |
| `SketchRenderer` | 自身のボール＆スティック | 自身の `Circles` の球 | 自身のリコリス | 最も手前の半透明層を描いて不透明な絵に重ねる |
| `SchematicRenderer` | 通常の線 | 区間の原子上のビーズ | 細い線（環の板は縁のみ） | 整列してブレンド、ハローなし |

スケマティックは原子ではなく部品を描くので、部品はその原子の多数派の形式と平均の不透明度で描かれる。標準レンダラーでは原子ごとの形式を使うフレームの球はすべて厳密なレイトレース球（`Spheres` も）で、輪郭線は全体のスタイルに関わらずすべての球とスティックに付く。

## サンプルの実行

提供されているサンプルを使用してビューアを動作させるには：

1.  プロジェクトのルートに`.mol2`ファイル（例：`Benzene.mol2`）があることを確認してください。
2.  サンプルを実行します：

```bash
cargo run --example simple_viewer
```

## ライセンス

MIT
