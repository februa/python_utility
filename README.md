# 信号処理ユーティリティ

他の Python プロジェクトから利用する、信号処理向けの便利関数・クラスを集めたパッケージです。
Python 3.10 以上に対応し、NumPy を使用します。

## 構成

公開 API は `from utils.<名前空間> import <機能>` の形式で利用します。

| 名前空間 | 主な機能 |
|---|---|
| `utils.buffer` | `Buffer`、`HistoryBuffer` |
| `utils.grid` | `BeamGrid`、`BeamInterpolationGrid`、`GridScale`、`FrequencyGrid`、`BeamDirections` |
| `utils.geometry` | `ArrayGeometry`, `arrays` |
| `utils.filter` | `OverlapSaveFilter` |
| `utils.signal` | 信号・雑音の設定、ファクトリ関数、`SignalGenerator` |
| `utils.plot` | `DataTip`, `SliceViewer` |
| `utils.secret` | AES-256-GCM の `NumericStore` |

実装は `src/utils/<名前空間>/` に配置しています。
配布名は `signal-processing-utils`、Python の import 名は `utils` です。
新しい機能は用途に合う名前空間へ追加します。

### 数値定義の暗号化（NumericStore）

生成側・読み出し側の両方の Python 環境に追加依存をインストールします。
この utils リポジトリのルートで実行する場合は次のコマンドを使います。

```bash
python -m pip install -e '.[secret]'
```

別のプロジェクトのディレクトリから実行する場合は、`.` の代わりに utils
リポジトリのパスを指定してください。`secret` は utils の追加依存であり、
利用側プロジェクトの追加依存として自動的に定義されるものではありません。
そのプロジェクトの仮想環境を有効にしてから実行します。

```bash
python -m pip install -e '/Users/leberac/Documents/projects/my_repo/utils[secret]'
```

パスは環境に合わせて変更してください。`[secret]` を含む引数全体を引用符で囲みます。

生成側では、暗号化データと自動生成した鍵を別ファイルに出力します。
例の数値はダミーです。実際の数値を含むスクリプトと鍵はリポジトリ外で管理してください。

```python
from utils.secret import NumericStore

NumericStore.create(
    {"Y11": 123, "P33": 0.125},
    data_path="constants.enc",
    key_path="constants.key",
)
```

別プロジェクトの読み出し用スクリプトでは次のように使います。

```python
from utils.secret import NumericStore

store = NumericStore(data_path="constants.enc", key_path="constants.key")
y = store.get("Y11")
p = store.get("P33")
```

- 方式は AES-256-GCM 固定。数値ごとに個別暗号化し、1つの `.enc` にまとめます。
  構築時はファイル全体の認証のみ行い、数値は復号しません。
  `get("Y11")` で該当する数値だけを復号し、平文を Store にキャッシュしません。
- `.key` は `NumericStore-key-v1:` + URL-safe Base64 の32バイトマスター鍵 + LF の
  ASCII テキストです。生成ごとに新しい鍵と16バイトの salt をランダム生成します。
  鍵は `.enc` に含めません。鍵ファイルは暗号化していないため別途保管・受け渡しします。
- HKDF-SHA256（info は `NumericStore-v2`、出力96バイト）から、暗号化・検索・
  全体認証用にそれぞれ32バイトの鍵を分離します。
  検索名は検索用鍵による HMAC-SHA256 に置き換え、平文では保存しません。
- v2 の `.enc` は `NumericStore\0` + バージョン2（1バイト）+ `AES-256-GCM\0`、
  salt（16バイト）、項目数（8バイト）、各レコード、全体 HMAC-SHA256（32バイト）の順です。
  各レコードは検索トークン（32バイト）、nonce（12バイト）、暗号文長（8バイト）、
  認証タグ込み暗号文です。整数フィールドは符号なしビッグエンディアンです。
- nonce は0から始まるレコード番号で、生成単位で新しい暗号鍵を使うため重複しません。
  個別認証にはヘッダー・salt・検索トークンを含め、すり替えを検出します。
  ファイル末尾の HMAC はそれ以前の全バイトを認証し、削除・追加・改ざんを検出します。
- 各数値を JSON / UTF-8 に変換して暗号化します。平文をファイルには書きません。
  項目数・各暗号文の長さ・格納順序は隠しません。
- 旧 v1 の `.enc` は読み込みを拒否します。元の数値定義から別パスへ再生成してください。
  `create()` と `get()` の API は変更ありません。
- キーは `[A-Z]+[0-9]+`、値は Python の `int` または有限の `float`。
  型と値を維持します。`bool`、配列、NaN、無限大は受け付けません。
- 未登録キーは `KeyError`、不正な形式・鍵の不一致・改ざんは `ValueError`、
  ファイルがない場合は `FileNotFoundError` です。認証が成功するまで値は返しません。
- 既存ファイルは上書きしません。親ディレクトリは事前に作成してください。
  POSIX では両ファイルを所有者だけが読み書きできる権限（0600）で作成します。
  Windows のアクセス制限は保存先の ACL で管理してください。
- 通常の書き込み失敗では新規ファイルを削除しますが、2ファイルの保存はクラッシュ時に
  一括で完了する保証はありません。正常終了した組を利用してください。
- 更新時は新しいパスに生成してデータと鍵を組で切り替え、`NumericStore` を作り直します。
  派生鍵は Store のメモリ内に保持します。返した値や一時的な平文の確実な消去は Python では
  保証できず、実行中のプロセスや鍵を入手した人から値を隠すものではありません。

テストでは鍵の欠落、ランダムな誤った鍵、各バイトの改ざん、切り詰め・追記が
拒否されることを確認しています。これは暗号の解読不可能性の数学的証明ではありません。

### 旧 import からの移行

トップレベルの再エクスポートと旧モジュールパスは廃止しました。
例えば `from utils import Buffer` は `from utils.buffer import Buffer` に、
`from utils.beam_grid import BeamGrid` は `from utils.grid import BeamGrid` に変更してください。
信号の設定と波形生成はどちらも `utils.signal` にまとめています。

## 他プロジェクトからの利用

利用するプロジェクトの仮想環境で、次を実行します。

```bash
python -m pip install -e /Users/leberac/Documents/projects/my_repo/utils
```

編集可能なインストールなので、このフォルダ内のコード変更が利用側にも反映されます。
通常のインストールには `-e` を外してください。
利用側に同名の `utils` パッケージがある場合は import が競合するため、名前の整理が必要です。

```python
import numpy as np
from utils.grid import BeamGrid

grid = BeamGrid.from_range(
    start=-np.pi / 2,
    stop=np.pi / 2,
    nbeam=5,
    scale="sin",
)
print(np.rad2deg(grid.angles))
```

`BeamGrid` は ANGLE / SIN / COS スケールの角度格子を扱います。
生成時の `scale` は `"angle"`（既定値）・`"sin"`・`"cos"` で指定します。
内部の `grid.scale` は `GridScale` として保持します。`GridScale` の直接指定も可能です。
角度の単位はラジアンです。`from_array()` で指定角度の格子も作成できます。
詳しい利用例は `python -m utils.grid.beam_grid` で実行できます。

参照・選択APIは `FrequencyGrid` と同じ形式です。

```python
len(grid)                            # ビーム数（grid.nbeam）
grid.indices                         # 全ビーム番号の独立した配列
grid[-1]                             # 最後の実ビームの角度
grid.nearest_index(np.deg2rad(20))    # 角度差が最小のビーム番号
selected = grid.get_slice(np.deg2rad([0, 30]), n=1)
angles = grid[selected]               # 複数角度の最近傍と左右各1点
band = grid.get_slice(*np.deg2rad([-30, 30]))
for i in grid.beam_indices(selected):
    angle = grid[i]
```

`get_slice(angle, n=0)` は最近傍と左右各 `n` 点の `slice` を返します。
`n` は省略可能です。角度配列を渡すと、近傍の和集合を昇順・重複なしの
整数配列で返します（空配列も可）。NumPy配列にこの整数配列を使うと、
選択結果はコピーになります。`get_slice(start, stop)` は両端を含む角度区間内の
既存点だけを選び、該当点がなければ空になります。`stop` と `n` は併用できません。

最近傍は SIN/COS スケールでも角度差で判定し、同距離なら大きい角度側を選びます。
範囲外の角度は端点へ寄せ、近傍は格子の端で切り詰めます。周期的な折り返しは行いません。
これらの参照・選択は `from_array()` の不等間隔格子でも利用できます。
`grid[key]` は NumPy の添字規則に従い、負の添字は末尾基準です。
一方、既存の `index_at()` / `angle_at()` は補間・外挿用であり、
等間隔格子の `angle_at(-1)` は開始点の1点手前へ外挿します。

`beam_indices(selection)` は繰り返し使える番号列を返します。
`slice` からは `range`、1次元整数配列からは独立した `int64` 配列を返し、
配列の順序・重複を保持します。負の番号は末尾基準で解決し、
`slice` は範囲を切り詰めますが、整数配列の範囲外番号は `IndexError` になります。

### 折り返しのない補間座標

`BeamInterpolationGrid` は `BeamGrid` から補間専用の座標列を作ります。
ANGLE は角度、SIN/COS は実際の sin/cos 値を使い、元のビーム順を保持して
両端に `npad` 点ずつ等間隔で追加します。座標は降順の場合もあります。

```python
from utils.grid import BeamInterpolationGrid

az = BeamGrid.from_range(0, np.pi, 5, scale="cos")
interp = BeamInterpolationGrid(az, npad=1)
print(interp.coordinates)  # [1.5, 1, 0.5, 0, -0.5, -1, -1.5]
physical_coordinates = interp.coordinates[interp.physical_slice]
evaluation_coordinates = interp.to_coordinate(np.deg2rad([30, 60, 90]))
```

基本の参照は BeamGrid と同じ形式です。`nbeam`・`len(interp)`・`indices` は
外側の点を含む座標列全体を対象とし、`interp[key]` は座標を返します。
`beam_indices(selection)` は slice から range、整数配列から独立した番号配列を
返します。負の添字は列全体の末尾基準です。
`coordinate_at(index)` と `index_at(coordinate)` は小数添字を含む相互変換で、
範囲外へも外挿します。`interp[-1]` は最後の点ですが、`coordinate_at(-1)` は
先頭の1点手前です。角度から座標への変換は `to_coordinate(angle)` を使います。

SIN/COS の実ビームは単調な半周期内に限定します。評価角度も同じ半周期内で
指定しますが、実ビーム範囲の外でも構いません。外側の補間座標は `[-1, 1]` を
超えてよく、クリップや折り返しを行いません。`from_array()` の格子は
刻み幅が未定義なので対象外です。1点の格子が半周期の境界上にある場合は、
角度が増加する側の半周期を使います。

補間座標は範囲外の値を保持します。`angles` は SIN/COS 座標を `[-1, 1]` へ
クリップしてから元の半周期の枝へ戻した角度配列です。例えば COS の `0〜π` では
`1` 超は `0`、`-1` 未満は `π` に対応し、`π〜2π` では元の枝の端点に対応します。
`cos`・`sin` もクリップ後の角度から求めます。外側の信号値や補間方式は利用側で決めます。

```python
interp.angles              # 全点の角度（範囲外は半周期の端へクリップ）
interp.angles_valid_slice  # クリップなしで角度へ変換できる点の範囲
interp.angles_valid        # interp.angles[interp.angles_valid_slice]
```

`angles_valid_slice` は SIN/COS 座標の `[-1, 1]` 内の点を選び、端点の丸め誤差を
`1e-12` まで許容します。元の実ビーム外でもこの範囲内なら含みます。
ANGLE スケールでは全点が対象です。`physical_slice` は元の実ビームだけを表します。

### 2D格子の方向余弦

`BeamDirections` は方位角・仰角それぞれに `BeamGrid` または
`BeamInterpolationGrid` を受け取り、その直積に対応する3次元の方向余弦を生成します。
両方を補間格子にすることも、片方だけを補間格子にすることもできます。

```python
from utils.grid import BeamDirections, BeamGrid, BeamInterpolationGrid

az = BeamGrid.from_range(0, np.pi, 9, scale="cos")
el = BeamGrid.from_array(np.deg2rad([-15, 0, 15]))
az_interp = BeamInterpolationGrid(az, npad=2)
beams = BeamDirections(az_grid=az_interp, el_grid=el)

directions = beams.directions
assert directions.shape == (3, 13, 3)  # (el, az, xyz)
physical = directions[:, az_interp.physical_slice, :]

beams.cosaz  # (13,): 方位角の余弦
beams.sinaz  # (13,): 方位角の正弦
beams.cosel  # (3,): 仰角の余弦
beams.sinel  # (3,): 仰角の正弦
```

最後の軸は `(x, y, z)` で、成分は
`(cos(el)*cos(az), cos(el)*sin(az), sin(el))` です。
az=0 は +x、az=π/2 は +y、el=π/2 は +z を向きます。
`cosaz`・`sinaz` は方位角軸の1次元配列、`cosel`・`sinel` は仰角軸の1次元配列です。
各プロパティは独立した配列を返すため、変更しても格子や後続の取得結果に影響しません。

補間格子では外側の点も含むクリップ後の角度を使用し、同じ方向になる点も省略しません。
元の補間座標列と方向配列の対応は保たれます。パディングは `BeamInterpolationGrid` で
指定します。通常の `BeamGrid` は全周や不等間隔も扱え、方向余弦の生成自体には
半周期制約を課しません。信号値やビームフォーミングの重みは生成しません。

船首を +x、右舷を +y、下向きを +z とすれば、COS の `0→π` は右舷、
`π→2π` は左舷を表し、方向ベクトルの y 成分で区別できます。

### シミュレーション範囲だけを生成する

`get_slice(start, stop)` で指定範囲内の既存の az 格子点を選択します。
両端を含む選択で、角度の単位はラジアンです。範囲の端に新しい格子点を
追加したり、元の格子の刻み幅を変更したりはしません。

虚ビームが不要なら、選択した角度から格子を作れます。
この方法は `from_array()` で作った元格子にも使えます。

```python
import numpy as np
from utils.grid import BeamDirections, BeamInterpolationGrid
from utils.grid import BeamGrid

az_grid = BeamGrid.from_range(0, np.pi, 9, scale="cos")
el_grid = BeamGrid.from_array(np.deg2rad([-15, 0, 15]))
selected = az_grid.get_slice(*np.deg2rad([30, 120]))
if selected.start == selected.stop:
    raise ValueError("指定範囲にビームがありません")

az_sim = BeamGrid.from_array(az_grid.angles[selected])
directions = BeamDirections(az_sim, el_grid).directions
```

`from_array()` はスケールを ANGLE、刻み幅を未定義にするため、
この `az_sim` には虚ビームを追加できません。虚ビームも必要なら、
上の `az_grid` と `selected` から元のスケール・刻み幅を保持した部分格子を作ります。

```python
if az_grid.step is None:
    raise ValueError("虚ビームの追加には刻み幅が定義された格子が必要です")

az_sim = BeamGrid(
    start=float(az_grid.angle_at(selected.start)),
    step=az_grid.step,
    nbeam=selected.stop - selected.start,
    scale=az_grid.scale,
)
npad_az = 2
az_interp = BeamInterpolationGrid(az_sim, npad=npad_az)
directions = BeamDirections(az_interp, el_grid).directions
physical = directions[:, az_interp.physical_slice, :]
```

補間座標は選択範囲の両端へ延長します。方向余弦は、その座標から
クリップして得た角度に対応します。COS／SIN の補間用部分格子にも、
前述の単調な半周期内に収める条件が適用されます。

## 統合コンフィグの使用例

[`examples/simulation_config.py`](examples/simulation_config.py) の
`SimulationConfig` は、初期化引数から `ArrayGeometry`、`FrequencyGrid`、
`BeamGrid`、`BeamDirections`、`SignalScene`、`SignalGenerator` を内部で生成します。
直線アレイ・狭帯域信号1個・無相関雑音を組み合わせた、利用側の設定クラスの例です。

```python
from examples.simulation_config import SimulationConfig

config = SimulationConfig(
    fs=8000, dF=10, overlap=0.5,
    n_channels=8, spacing=0.05,
    signal_frequency=1200, signal_level=0, noise_level=-20,
)
samples = config.generator.generate(config.frequency_grid.nfft)
directions = config.beam_directions.directions
bin_indices = config.bin_indices
```

`fs` は一度だけ指定し、周波数格子と生成器で共有します。角度は rad です。
生成器は状態を持つため、条件変更時は `SimulationConfig` を作り直します。
`examples` は配布パッケージには含まれません。リポジトリのルートから
`python -m examples.simulation_config` で波形生成と FFT の例を実行できます。

## 開発・テスト

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

`beam_grid.py` と回帰テストは既存の beamforming プロジェクトからコピーしたものです。
以後このパッケージで変更した内容は、コピー元には自動反映されません。

## Buffer

`spflow.FrameBuffer` の配列蓄積・切り出し機能を独立させたクラスです。
依存は NumPy のみで、時間軸や特定の信号処理方式を前提にしません。

```python
from utils.buffer import Buffer

buffer = Buffer(frame_size=4, hop_size=2, axis=-1)
assert buffer.push([0, 1, 2]) == []
frames = buffer.push([3, 4, 5])
# frames: [array([0, 1, 2, 3]), array([2, 3, 4, 5])]
tail = buffer.flush()  # [array([4, 5, 0, 0])]
```

- `frame_size`: 出力長。正の整数。
- `hop_size`: 出力開始位置の間隔。省略すると `frame_size`。
  小さければ重複、大きければ隙間が生じます。入力の分割位置には依存しません。
- `axis`: 蓄積・切り出し軸。その他の軸の shape と軸順序は保持します。
- `push(x)` / `process(x)`: 完成した配列をリストで返します。不足時は空リストです。
- `pending`: 次の出力に使用する保持要素数。重複部分を含みます。
- `flush(pad=True, fill_value=0)`: 残余を埋めて最大一つ返し、系列をリセットします。
  重複部分のみ残っていても出力します。`pad=False` は残余を破棄します。
- `reset()`: 残余とスキップ待ちを破棄します。

最初の空でない入力で dtype と対象軸以外の shape が決まり、系列中の変更はエラーです。
変更する場合は先に `reset()` または `flush()` を呼んでください。
空入力は検証のみ行い、未確定の shape/dtype を固定しません。
`fill_value` は NumPy の代入規則に従って保持 dtype に変換されます。
入力と各出力はコピーで分離されます。参照先を共有する object dtype は非対応です。
設定値は読み取り専用で、窓掛け、FFT、スレッド間同期、容量制限は担当しません。

元の `FrameBuffer` からはクラス名と import を変更して移行できます。
相違点は、dtype の暗黙変換を拒否すること、設定値が読み取り専用であること、
整数引数と object dtype の検証、および `hop_size > frame_size` の分割入力の修正です。

## HistoryBuffer：周期間の入力履歴

時間領域のブロック畳み込みなどで、過去の末尾を今回の入力の先頭に付けます。
長さ M の FIR フィルタには M−1 サンプルの履歴が必要です。

```python
import numpy as np
from utils.buffer import HistoryBuffer

h = np.array([0.25, 0.5, 0.25])
history = HistoryBuffer(history_size=len(h) - 1)

x1 = np.array([1., 2., 3.])
x2 = np.array([4., 5.])
extended1 = history.process(x1)  # [0., 0., 1., 2., 3.]
extended2 = history.process(x2)  # [2., 3., 4., 5.]
y1 = np.convolve(extended1, h, mode="valid")
y2 = np.convolve(extended2, h, mode="valid")
# 各出力長は今回の入力長と同じ。連結すると、全入力の因果的 FIR 出力と一致。
np.testing.assert_allclose(
    np.concatenate([y1, y2]),
    np.convolve(np.concatenate([x1, x2]), h)[:5],
)
```

- `history_size`: 保持する要素数。0 なら入力のコピーを返します。
- `axis`: 時間軸（既定値 −1）。例えば `(samples, channels)` なら `axis=0`。
- `process(x)`: 履歴と今回の入力を連結した配列を返し、末尾を次回用に保持します。
  初回の履歴はゼロで、短い入力でも複数周期をまたいで保持します。
- `reset()`: 履歴を破棄し、独立した系列を始めます。

入力長は周期ごとに変更できます。dtype と時間軸以外の shape は最初の空でない
入力で固定され、変更には `reset()` が必要です。空入力は履歴のみを返し、状態を
変更しません（上の `np.convolve` の例は空でないブロックを対象とします）。
入力・出力・内部履歴はコピーで分離され、複素数にも対応します。
畳み込みそのものは呼び出し側で行います。系列終了後の FIR の残響も必要なら、
同じ dtype とチャンネル shape で M−1 サンプルのゼロを追加入力して畳み込みます。
`Buffer` が固定長フレームを切り出すのに対し、こちらは入力周期ごとに一つの配列を返します。

## 入力信号・雑音の設定管理

`SignalScene` は信号と雑音を別々に複数登録し、設定の時間評価・RMS 電圧への
変換・片側パワースペクトル密度（PSD）の計算を行います。波形生成、フィルタの
設計・適用、アレイへの伝搬処理は含みません。

```python
from utils.signal import SignalScene, db_to_voltage, linear

scene = SignalScene(db_to_v=db_to_voltage(1e-6))
scene.add_narrowband("target", linear(1000, 10), SL=100)
scene.add_broadband("interference", 500, 2000, SL=90, TL=10,
                az=linear(0, 0.01), spectrum=lambda f: (f / 1000)**2)
scene.add_isotropic_noise("background", 500, 2000, NL=linear(60, 1))
scene.add_uncorr_noise("sensor", 100, 800, NL=50)

snapshot = scene.at(2.0)
voltage = scene.voltage("target", t=2.0)
psd = scene.psd("interference", edges=[0, 500, 1000, 1500, 2000, 2500], t=2.0)
noise_psd = scene.noise_psd("background", edges=[0, 500, 1000, 2000], t=2.0)
```

`scene.add_` の補完から `add_narrowband` / `add_broadband` / `add_isotropic_noise` /
`add_uncorr_noise` を選んで名前付きで登録できます。各メソッドは引数と型を明示しており、
戻り値は `None`、同じ種類の管理領域（信号／雑音）で重複した名前はエラーです。
個別に設定を作成・再利用する場合は、従来のファクトリと `add` / `add_noise` も使えます。


- `SL` は音源レベル、`TL` は伝搬損失（既定値 0 dB）。信号の変換入力は `SL - TL`。
  広帯域の `SL` は帯域全体、`TL` は帯域内で一様です。`rl` 属性はありません。
- `NL` はバンドパス適用後の帯域全体のレベル。雑音の変換入力は `NL`。
- レベル、周波数、帯域端、方位・仰角には、有限のスカラーまたは `value(t)` を指定できます。
  時刻は秒、周波数は Hz、角度は rad。`f(t)` は瞬時周波数です。
- `at(t)` は固定値に評価した新しい設定を返します。関数は指定時刻で評価されるため、
  同じ引数には同じ値を返す関数を使ってください。帯域の大小関係は評価時にも検証します。
- `db_to_v` は dB を非負の有限な RMS 電圧に変換する関数です。
  各信号・雑音に設定すると共通設定より優先されます。既定の変換式は設けず、
  未設定でも設定管理は可能ですが、電圧・PSD の計算時にはエラーになります。
- `spectrum(f)` は非負の相対**パワー**形状を返すスカラー関数です。
  広帯域信号と雑音に指定でき、省略時は帯域内で一様です。雑音ではフィルタ適用後の
  形状を表します。帯域全体の積分で正規化するため、形状の倍率は総パワーを変えません。
- PSD は非負で単調増加するビン境界 `edges` を指定し、各ビンの平均密度 [V²/Hz] を返します。
  帯域全体を含めると `sum(psd * diff(edges))` が RMS 電圧の二乗になります。
  一部分のみを要求した場合は、その部分のパワーだけを返します。
- 狭帯域は線スペクトルのパワーを瞬時周波数が属するビンに割り当てます。
  内部境界上では右側のビン、最後の境界上では最後のビンに含めます。
  これは指定時刻のモデル上の PSD で、有限長波形の FFT や周波数変化による広がりではありません。
- 任意形状の積分は区間ごとの Gauss–Legendre 求積（既定64点）による近似です。
  非常に鋭いピークや不連続点には、ビン境界や `quadrature` を調整し収束を確認してください。
  負値・非有限値の検証も求積点で行います。白色の場合は帯域の重なりを厳密に計算します。
- `IsotropicNoise.dimension` は 2（水平面全方位）または 3（球面全体、既定値）。
  PSD は単一点の値であり、素子間相関やクロススペクトルは計算しません。
- リスト登録時の名前は信号・雑音それぞれで `"0"`, `"1"`, ...。
  作成済みの設定は `add(name, signal)` / `add_noise(name, noise)` で追加し、
  `get(name)` / `get_noise(name)` で参照できます。信号と雑音は別の名前空間で、
  それぞれの中で重複名はエラーです。
  `signals` / `noises` はリストのコピー、各設定は変更不可の dataclass です。
- シーンは追加・参照・評価を行うためのクラスで、登録済みの設定を更新・削除するAPIはありません。
  条件を変えて比較する場合は新しいシーンを作り、時間変化は `linear` などで最初から定義します。

### 白色雑音の設定

`spectrum` を省略する（または `None` を指定する）と、指定帯域内で PSD が
一定の帯域制限白色雑音になります。`isotropic_noise` はこれに空間的な等方性を
指定するファクトリです。白色という周波数特性と、等方性という空間特性は別であり、
素子ごとに独立な雑音を意味するものではありません。

```python
from utils.signal import SignalScene, isotropic_noise, db_to_voltage

fs = 8000.0
inputs = SignalScene(
    noises=[
        # 500～2000 Hz の帯域制限白色雑音（帯域幅 1500 Hz）
        isotropic_noise(500, 2000, NL=60),
        # 全ナイキスト帯域の白色雑音（帯域幅 fs/2）
        isotropic_noise(0, fs / 2, NL=60),
    ],
    db_to_v=db_to_voltage(reference_v=1e-6),
)

rms = inputs.noise_voltage("0", t=0)  # 0.001 V RMS
psd = inputs.noise_psd("0", edges=[0, 500, 1000, 2000, 2500])
# [0, 6.666...e-10, 6.666...e-10, 0] V²/Hz
```

`NL` は指定帯域全体のレベルです。帯域幅を `B = f_high - f_low`、変換後の
RMS 電圧を `V` とすると、総パワーは `V**2`、帯域内の片側 PSD は `V**2 / B`。
同じ NL と変換関数なら、帯域を変えても総パワーは変わりません。
ビンが帯域の端をまたぐ場合、PSD はビン幅全体で平均した値を返します。

この定義では、電圧変換に `sqrt(fs/2)` や `sqrt(B)` を追加しません。
その係数が必要なのは、NL を 1 Hz 当たりのスペクトルレベルとして与える場合です。
上の例は設定と理論 PSD の評価で、波形生成は行いません。

### 素子間で無相関な雑音

`UncorrNoise`（ファクトリ `uncorr_noise`）は、異なる素子間で、すべての時間差に
おいて相互相関がゼロとなる雑音の設定です。時間方向の自己相関は許容します。
同じ雑音を素子間で遅延させて使い回すモデルではありません。

```python
from utils.signal import SignalScene, uncorr_noise, isotropic_noise, db_to_voltage

inputs = SignalScene(
    noises=[
        uncorr_noise(500, 2000, NL=60),  # 帯域内白色、素子間で無相関
        uncorr_noise(100, 800, NL=50, spectrum=lambda f: 1/f),  # 有色
        isotropic_noise(500, 2000, NL=40),  # 等方性雑音とも混在可能
    ],
    db_to_v=db_to_voltage(1e-6),
)
psd = inputs.noise_psd("0", edges=[0, 500, 1000, 2000])
```

`NL` は各素子の帯域全体のレベルです。各素子の PSD は共通で、素子間の
クロス PSD はゼロとするモデルです。`spectrum`、時間変化する `NL`、個別の
`db_to_v` は他の雑音設定と同様に使用できます。空間的な方向設定はありません。
帯域制限や有色化に伴う時間相関は、素子間の無相関とは独立に扱います。

同一 PSD の素子間無相関雑音に対し、M 素子の遅延和を 1/M で正規化した場合、
出力の雑音 PSD は各素子の 1/M になります。時間方向に相関があっても成立します。
一般の重みでは低減率は重みに依存します。

`SignalGenerator` で波形生成にも対応しています。

```python
from utils.signal import SignalGenerator
from utils.geometry import ArrayGeometry

array = ArrayGeometry([[0, 0, 0], [0.1, 0, 0]])
generator = SignalGenerator(inputs, fs=8000, array=array, speed=1500, seed=42)
x = generator.generate(4096)  # (2, 4096)
```

内部の `UncorrNoiseGenerator` はチャネルごとに独立したガウス乱数系列と履歴を持ち、
共通の帯域整形 FIR を適用します。`NL` は各チャネルの定常 RMS を指定し、チャネル数で
割りません。同じ座標の素子にも独立な雑音を生成し、アレイなしでは1チャネルを返します。
有限長の標本から計算した相互相関は、厳密なゼロではなく統計的にゼロに近づきます。

伝搬方向・遅延投影は適用せず、アレイ座標や `speed` は生成波形の物理モデルに影響しません。
既存 API と同様、`array` 指定時は `speed` の指定が必要です。
群遅延は帯域整形 FIR の `(fir_taps-1)/2` サンプルで、初期履歴はゼロです。
他の広帯域音源用の共通伝搬遅延は加えません。
帯域・NL のブロック単位評価、帯域変更時のクロスフェード、`reset()` の再現性は
他の雑音生成器と共通です。各チャネルの入力 FFT に共通のフィルタ応答を掛け、
他の音源と周波数領域で加算するため、出力 IFFT の共有も維持します。

### ファクトリ関数で短く定義する

既存のクラスと同じ設定オブジェクトを返す関数を用意しています。
`narrowband` / `broadband` は `az=0`, `el=0`, `TL=0` が既定値です。
`isotropic_noise` は帯域指定から `BandPassSpec` も作成します。
単位は既存クラスと同じ（Hz、rad、秒、dB）です。

```python
from utils.signal import (
    SignalScene,
    narrowband,
    broadband,
    isotropic_noise,
    linear,
    sinusoidal,
    db_to_voltage,
)

inputs = SignalScene(
    signals=[
        narrowband(1000, SL=100),
        narrowband(linear(1000, 10), SL=90, az=linear(0, 0.01)),
        broadband(500, 2000, SL=80, spectrum=lambda f: 1/f),
    ],
    noises=[
        isotropic_noise(500, 2000, NL=60),
        isotropic_noise(100, 800, NL=sinusoidal(50, 3, period=10), dimension=2),
    ],
    db_to_v=db_to_voltage(reference_v=1e-6),
)
```

- `linear(initial, rate, t0=0)` は `initial + rate*(t-t0)`。
  瞬時周波数、移動方位、レベルなどに共通して使用できます。
  `rate` は設定値の単位/秒で、時間範囲の制限はありません。
- `sinusoidal(mean, amplitude, period, phase=0, t0=0)` は設定値の周期変化。
  周期は秒、位相は rad。SL/NL に指定した場合は dB 上で変動します。
- `db_to_voltage(reference_v, reference_db=0)` は
  `reference_v * 10**((level_db-reference_db)/20)` を返す変換関数を作ります。
  `reference_v` は `reference_db` に対応する正の RMS 電圧です。
  個別の信号・雑音の `db_to_v` にも使用できます。

ファクトリは設定だけを作成します。時間変化によって周波数が負になるなどの
不正な設定は、従来どおり指定時刻での評価時に検出されます。

## OverlapSaveFilter：連続 FIR フィルタ

`HistoryBuffer` に入力履歴を保持し、overlap-save 法で FFT 畳み込みを行います。
NumPy のみを使用し、固定の一次元 FIR を各チャンネルに独立に適用します。

```python
import numpy as np
from utils.filter import OverlapSaveFilter

h = np.array([0.25, 0.5, 0.25])
filt = OverlapSaveFilter(h, fft_size=8, axis=-1)
y1 = filt.process([1., 2., 3.])
y2 = filt.process([4., 5.])
# 系列終了後の残響が必要な場合は M−1 点のゼロを入力する。
tail = filt.process(np.zeros(len(h) - 1))
np.testing.assert_allclose(
    np.concatenate([y1, y2, tail]),
    np.convolve([1., 2., 3., 4., 5.], h),
)
filt.reset()
```

- `coefficients`: 有限値からなる空でない一次元 FIR。先頭が遅延ゼロの係数。
  内部にコピーし、`coefficients` プロパティもコピーを返します。
- `fft_size`: 係数数 M 以上の整数。既定値は `2*M-1` 以上の最小の2の累乗。
  フィルタの FFT は初期化時に計算して再利用します。
- `block_size`: 一回の FFT で扱える新規入力長 `fft_size-M+1`（読み取り専用）。
- `axis`: 時間軸。その他の軸は独立したチャンネルとして扱います。
- `process(x)`: 任意長の入力を内部で分割し、入力と同じ shape の出力を返します。
  ブロックが満杯になるまで待つことはありません。初回の履歴はゼロです。
- `reset()`: 履歴と入力の shape/dtype 制約を解除します。係数は変更しません。

実数は float64、複素入力または複素係数の場合は complex128 で計算します。
最初の空でない入力で、変換後の dtype と時間軸以外の shape が固定されます。
実数係数の場合、系列途中での実数・複素入力の切替には `reset()` が必要です。
空入力は検証のみ行い、同じ shape の空配列を返して状態を変更しません。
入力には有限の数値を指定してください。入力・出力・履歴は独立した配列です。

出力は因果的な線形畳み込みに対応し、初期の立ち上がり過渡を含みます。
末尾の残響は自動出力しません。必要なら同じチャンネル shape と適切な dtype で
M−1 点のゼロを入力してください。フィルタ設計、係数の時間変化、アレイ投影、
チャンネル間の混合はこのクラスには含みません。

## ArrayGeometry：アレイの素子座標

`positions` に `(チャネル数, 3)` の実数配列を渡します。各行は `[x, y, z]` [m]、
行順がチャネル順です。1素子から使用でき、有限値と形状を検証します。
座標はコピーして保持し、原点や重心への自動移動は行いません。

```python
from utils.geometry import ArrayGeometry

array = ArrayGeometry([[0, 0, 0], [0.5, 0, 0], [1.0, 0, 0]])
assert array.n_channels == 3
positions = array.positions  # コピー
relative = array.relative_to([0.5, 0, 0])  # 相対座標の配列
# +x 方向にある遠方音源。+x 側の素子ほど先に受信する。
tau = array.delays(az=0, el=0, speed=1500)
# [0, -0.5/1500, -1.0/1500] 秒
```

- `positions`: 座標のコピー。変更しても内部の座標には影響しません。
- `n_channels`: 素子数（読み取り専用）。
- `relative_to(reference)`: 基準点 `[x, y, z]` [m] からの相対座標を新しい配列で返します。
- `delays(az, el, speed, reference=(0, 0, 0))`: 遠方音源の平面波に対する
  相対到達時間を `(チャネル数,)` の配列 [s] で返します。

方位角 `az` は +x から +y 方向、仰角 `el` は xy 平面から +z 方向で、単位は rad。
両方とも有限のスカラーで、アレイから音源を見る方向を指定します。
単位方向ベクトルは `u = [cos(el)*cos(az), cos(el)*sin(az), sin(el)]`、
相対到達時間は `tau = -(positions-reference) @ u / speed` です。
正の値は基準点より遅く到達することを表します。伝搬速度 `speed` [m/s] は
正の有限値を呼び出し時に指定します。遅延は波形に適用する補償量ではなく、
物理的な相対到達時間です。近距離音源、波形への遅延適用、ステアリングベクトル、
素子ごとの感度・指向性は扱いません。

### 代表的なアレイ配置の生成

`ArrayGeometry` は座標の保持と幾何計算を行う軽いラッパーです。
配置の生成は独立した `utils.geometry.arrays` に分離しており、各関数は
`(素子数, 3)` の float64 座標配列を返します。距離は m、角度は rad です。

```python
import numpy as np
from utils.geometry import ArrayGeometry, arrays

# 正横を +z、エンドファイアを +x に向けたライン
positions = arrays.linear(16, spacing=0.05,
                          broadside=(0, 0, 1), endfire=(1, 0, 0))
array = ArrayGeometry(positions)

plane = arrays.planar(nx=8, ny=4, dx=0.05, dy=0.08,
                      broadside=(0, 0, 1), endfire=(1, 0, 0))
curved = arrays.arc(16, radius=1.0, angle_span=np.pi / 2)
circle = arrays.circular(16, radius=0.5)
cylinder = arrays.cylindrical(n_around=16, n_layers=4, radius=0.5, dz=0.1)
sparse = arrays.sparse(positions, [0, 1, 4, 8, 15])

rng = np.random.default_rng(42)
random_sparse = arrays.sparse(plane, np.sort(rng.choice(len(plane), 12, replace=False)))
```

生成関数共通のキーワード引数 `broadside` と `endfire` は xyz 空間の方向ベクトルです。
既定値はそれぞれ `(1, 0, 0)` と `(0, 1, 0)`。長さは内部で正規化します。
ゼロ・非有限値・非直交の組は拒否します。第3方向は `cross(broadside, endfire)` です。
両方を指定することで配置の向きと回転を決められます。

| 関数 | 配置とチャネル順 |
| --- | --- |
| `linear(n_channels, spacing)` | `endfire` 方向のライン。負側から正側へ。`broadside` はラインに直交する正横方向を選ぶ。 |
| `planar(nx, ny, dx, dy)` | `broadside` を法線とする矩形。nx/dx は `endfire` 方向、ny/dy は第3方向。nx 側が先に増える。 |
| `arc(n_channels, radius, angle_span, angle_center=0)` | `broadside` / `endfire` 平面の円弧。角度0の半径方向が `broadside`、接線方向が `endfire`。両端を含み、角度順に並ぶ。 |
| `circular(n_channels, radius, start_angle=0)` | 同じ平面の円周。角度0は `broadside`、正方向は `endfire`。終端を重複させない。 |
| `cylindrical(n_around, n_layers, radius, dz, start_angle=0)` | 第3方向を軸とする円筒側面。軸の負側から正側へ、層内では円形と同じ角度順。 |
| `sparse(positions, indices)` | 指定順に素子を抽出。非負の整数インデックスを重複なしで指定。座標の再中心化はしない。 |

円弧では `angle_center=0` のとき中央素子位置の半径・接線が指定した2方向に一致します。
円形・円筒の `broadside` / `endfire` は角度0の配置基準であり、
アレイ全体の一意の正横・エンドファイアやビームの指向性を意味しません。

`center=(0, 0, 0)` はラインと平面では重心、円弧と円形では曲率中心、
円筒では軸上の高さの中央を指定します。
素子数は正の整数、間隔・半径は正の有限値です（1素子の場合も同様）。
円弧は `0 < angle_span < 2π`。1素子なら中心角に配置し、全周には `circular()` を使います。

## SignalGenerator：信号・雑音の連続生成

`SignalScene` を受け取り、狭帯域・広帯域・等方性雑音の内部生成器を管理して加算します。
出力は常に実数 float64 の `(n_channels, n_samples)` です。

```python
from utils.signal import SignalScene, SignalGenerator, db_to_voltage
from utils.geometry import ArrayGeometry

scene = SignalScene(db_to_v=db_to_voltage(reference_v=1.0))
scene.add_narrowband("target", 1000, SL=0)
scene.add_broadband("interference", 500, 2000, SL=-10)
scene.add_isotropic_noise("background", 200, 3000, NL=-20)
array = ArrayGeometry([[0, 0, 0], [0.1, 0, 0]])
generator = SignalGenerator(scene, fs=48000, array=array, speed=1500, seed=42)
x1 = generator.generate(4096)
x2 = generator.generate(4096)  # 位相・乱数・FIR 履歴を継続
print(generator.time)  # 次に返すサンプルの時刻 [s]
generator.reset()  # 同じ設定・乱数系列で時刻 0 から再開

single = SignalGenerator(scene, fs=48000, seed=42)
x = single.generate(1024)  # アレイなしは原点での (1, 1024)
```

### 設定と状態

- `fs`: 正の有限なサンプリング周波数 [Hz]。
- `array`: `ArrayGeometry` または `None`。指定時には正の伝搬速度 `speed` [m/s] が必要です。
- `seed`: 非負整数または `None`。音源・雑音方向ごとに独立した乱数生成器を持ちます。
  `reset()` は `seed=None` の場合もそのインスタンスの初期系列を再現します。
- `block_size=256`: 内部の固定生成長（2以上）。外側の `generate()` は任意長を受け取ります。
  余りは内部で保持し、呼び出しの分割位置によらず同じ系列を返します。
- `fir_taps=129`: 帯域整形 FIR の長さ（3以上の奇数）。長くすると帯域形状の近似が改善します。
- `noise_directions=32`: アレイでの等方性雑音に使う方向数。多いほど角度積分の近似が改善します。
- `generate(0)` は空配列を返し、状態を進めません。`n_channels`、`fs`、`time` は読み取り専用です。

設定一覧と共通 `db_to_v` は構築時に取得します。後から `SignalScene` に設定を追加しても
既存の生成器には反映されません。新しい生成器を作成してください。時間変化する設定は
元の callable を評価するので、時刻だけで値が決まる副作用のない関数を指定してください。
内部で先読みするため、callable は要求サンプル数より先の時刻でも呼ばれます。
生成中の設定エラー等が発生した場合は、部分的に状態が進む可能性があるため、
再使用前に `reset()` が必要です。同一インスタンスの同時実行は非対応です。

### 信号ごとの生成方法

- 狭帯域：初期位相0の cosine。RMS 電圧に `sqrt(2)` を掛けた振幅で生成します。
  周波数・レベル・方向はサンプル時刻で評価し、周波数を台形積分して位相を維持します。
  周波数は `0 < f < fs/2` に限定します。素子間の位相差は `-2*pi*f*tau` です。
  時変周波数・方向に対する投影は瞬時の狭帯域近似であり、遅延時刻での厳密な
  波形再評価や移動音源のドップラー計算ではありません。
- 広帯域：独立なガウス白色雑音を、PSD の平方根から設計した帯域整形 FIR に通します。
  窓は Hann、固定設定での定常 RMS が指定値になるよう FIR の二乗和を正規化します。
  帯域は `0 <= f_low < f_high <= fs/2` が必要です。有限長 FIR のため帯域外漏れと
  遷移帯域があり、任意の鋭いスペクトル形状を厳密には再現しません。
- 等方性雑音：2D は水平面の等角度方向、3D は球面上の Fibonacci 配置から、
  独立した広帯域雑音を投影して加算します。方向数の平方根で割り、各素子の
  定常 RMS を保ちます。空間相関は有限方向による近似です。
  全素子が原点なら単一の雑音系列で同じ単一点統計を生成します。

広帯域と等方性雑音は内部ブロックの先頭時刻で設定を評価します。帯域・方向の変更時は
新しいフィルタに過去の白色入力を引き継ぎ、旧出力から1ブロックかけて線形クロスフェード
します。遷移中の PSD・RMS は指定値からずれる場合があります。SL/TL/NL の変化は
ブロックごとの振幅変更で、追加の平滑化はしません。時間分解能は `block_size/fs` です。
`spectrum(f)` は固定の周波数形状として扱い、外部状態の変更による更新は検知しません。

### アレイ投影と立ち上がり

広帯域の相対遅延には、半幅16サンプルの窓付き sinc による分数遅延近似を使います。
負の相対遅延も因果的に扱えるよう、全素子共通の遅延
`ceil(max(norm(positions))*fs/speed) + 16` サンプルを加えます。
帯域 FIR 自体の群遅延 `(fir_taps-1)/2` も加わります。合成 FIR を素子ごとに正規化し、
`HistoryBuffer` を使う共有 overlap-save 処理に通します。素子間の相対遅延の符号は
`ArrayGeometry.delays()` と同じです。

初期履歴はゼロで、広帯域・雑音には立ち上がり過渡があります。定常雑音が必要なら、
合成 FIR の長さ以上を事前に生成して捨ててください。狭帯域の直接生成にはこの共通遅延は
ありません。したがって、この版は異種音源の過渡現象を共通の伝搬遅延で同期するモデルでは
ありません。レベルは各音源の指定であり、加算後の総 RMS を再正規化しません。

公開 API は `SignalGenerator`。内部では `NarrowBandGenerator`、`BroadBandGenerator`、
`IsotropicNoiseGenerator` に分離しています。広帯域・等方性雑音は以下の共有
FFT 処理を使います。単独利用の `OverlapSaveFilter` の API は変更していません。

### 音源間・素子間の FFT 共有

合成 FIR の履歴長を L、内部生成長を B とし、FFT 長を `B+L` 以上の最小の2の累乗に
統一します。各独立音源（等方性雑音では各方向）の白色入力に `HistoryBuffer` で履歴を
付けて FFT し、その結果を全素子で再利用します。キャッシュした各 FIR の周波数応答を
掛け、音源間で加算してから、素子ごとに一度 IFFT して先頭 L 点を捨てます。
入力履歴は音源単位で保持し、素子ごとには複製しません。

固定設定で、独立音源数 S・素子数 C に対して入力 FFT は S 本、出力 IFFT は C 本です。
等方性雑音の方向はまとめてバッチ変換します。帯域・方向の切替時は、旧応答による通常成分と
新旧応答の差分成分をそれぞれ音源間で加算し、2系統の IFFT 出力を使います。
`通常出力 + weight * 差分出力` とすることで、従来と同じ線形クロスフェードを維持します。
切替音源数が増えても出力 IFFT は最大 2*C 本です（係数設計時の変換は別）。
狭帯域は従来どおり時間領域で直接生成して加算します。

FFT 長・加算順序が変わるため、最適化前との差は浮動小数点の丸め誤差を含みます。
固定・時変設定、内部ブロック長32/256/1024の比較で最大絶対差は約 `3.1e-15` でした。

ローカル測定例（fs=8000、ブロック長256、FIR長129、4広帯域音源、素子間隔0.03 m、
伝搬速度1500 m/s、1024点生成で初期化後の16384点生成、5回の中央値）：

| 構成 | 最適化前 | 共有後 | 速度比 |
|---|---:|---:|---:|
| 1素子 | 11.1 ms | 8.25 ms | 1.34倍 |
| 16素子 | 79.2 ms | 12.7 ms | 6.26倍 |
| 16素子＋32方向の等方性雑音 | 663 ms | 33.4 ms | 19.9倍 |

この測定は固定設定での定常生成です。フィルタ再設計、ハードウェア、FFT 長、音源数で
速度差は変わります。キャッシュする応答のメモリ量は方向数×素子数×周波数ビン数に比例します。

## FrequencyGrid：周波数格子とスライス

`overlap` に重複率（`0 <= overlap < 1`、既定値 `0.0`）を指定すると、
`hop_size` でフレームの移動サンプル数を取得できます。
`nfft * (1 - overlap)` を四捨五入し、最小値を1とします。
整数化により実際の重複率 `1 - hop_size / nfft` は指定値と異なる場合があります。

```python
freq = FrequencyGrid(fs=8000, dF=10, overlap=0.5)
freq.nfft      # 800
freq.overlap   # 0.5
freq.hop_size  # 400
```

`FrequencyGrid(fs, dF)` は 0 Hz から fs Hz **まで両端を含む**格子です。
`fs / dF` は正の整数が必要で、`nfft = fs / dF`、`nbin = nfft + 1`。
浮動小数点の丸め誤差のみ許容し、`dF` は `fs / nfft` に正規化します。
設定とビン数は読み取り専用、`frequencies` と `indices` は独立した配列です。

```python
from utils.grid import FrequencyGrid

freq = FrequencyGrid(fs=8000, dF=10)
print(freq.fs, freq.dF, freq.nfft, freq.nbin)  # 8000, 10, 800, 801
freq.nearest_index(1003)       # 100
freq.get_slice(1003, n=0)       # slice(100, 101)
freq.get_slice(1003, n=2)   # slice(98, 103): 中心＋左右各2ビン
freq.get_slice(1003, 1050)     # slice(101, 106): 区間内のビンのみ
freq.frequencies_full_slice               # slice(0, 800): 0〜fs未満（nfft点）
freq.frequencies_half_slice               # slice(0, 401): 0〜fs/2（両端含む）
selected_hz = freq.frequencies[freq.get_slice(1000, 2000)]
# spectrum = np.fft.fft(x, n=freq.nfft)
# band = spectrum[..., freq.get_slice(1000, 2000)]
```

最近傍が同距離なら高周波側を選び、範囲外は最寄りの端点を選びます。
周囲のスライスは端で切り詰め、反対側への折り返しはしません。
範囲指定は両端を含み、該当ビンがない場合は空になります。
奇数の `nfft` では fs/2 のビンは存在せず、`frequencies_half_slice` はその直下までです。

fs 端点は FFT の DC と同じ周期位置ですが、格子では別の点として保持します。
通常の FFT 配列の長さは `nbin` ではなく `nfft` です。
`full` は FFT 順序を 0〜fs 未満で表現した軸で、
fs/2 より上は負周波数に相当します。`frequencies[frequencies_half_slice]` は
`np.fft.rfft` の周波数軸に対応します。

`get_slice(f)` は `get_slice(f, n=0)` と同じです。
第一引数を1次元配列にすると、各周波数の最近傍と左右各 `n` ビンの和集合を
昇順・重複なしの整数インデックス配列として返します（空配列にも対応）。

```python
selection = freq.get_slice([1003, 1020, 2000], n=1)
# array([99, 100, 101, 102, 103, 199, 200, 201])
selected_hz = freq.frequencies[selection]
# band = spectrum[..., selection]
```

スカラー指定は `slice`、配列指定は整数配列を返します。
配列による NumPy の選択結果はビューではなくコピーになります。
`stop` による範囲指定と `n` の併用、配列と `stop` の併用はエラーです。

`freq[...]` でビン番号から周波数 [Hz] を取得できます。
整数、負の添字、スライス、整数配列、ブールマスクなど、NumPy と同じ添字を使えます。
代入は非対応です。`len(freq)` は `nbin` を返します。

```python
freq[100]                            # 1000.0 Hz
freq[-1]                             # 8000.0 Hz
freq[98:103]                         # [980, 990, 1000, 1010, 1020] Hz
freq[freq.get_slice([1003, 2000])]     # [1000, 2000] Hz
freq[freq.frequencies_half_slice]                 # 0〜fs/2 の周波数配列
```

周波数配列が直接必要な場合は、`frequencies_full`、`frequencies_half` を使えます。
それぞれ `freq[freq.frequencies_full_slice]`、`freq[freq.frequencies_half_slice]` と同じ値を返します。
返された配列を変更しても設定には影響しません。
`frequencies_full` は fs 端点を除く nfft 点です。fs 端点も必要なら `freq.frequencies` または
`freq[:]` を使います。

```python
freq.frequencies_full     # 0〜fs未満（nfft点）
freq.frequencies_half     # 0〜fs/2（rfftの周波数軸）
# ax.plot(freq.frequencies_half, abs(spectrum[..., freq.frequencies_half_slice]))
```

`nbin_full` は `len(freq.frequencies_full)`、`nbin_half` は `len(freq.frequencies_half)` に対応します。
周波数配列を生成せずにビン数を取得できます。

```python
freq.nbin_full  # nfft（fs=8000, dF=10 なら 800）
freq.nbin_half  # nfft // 2 + 1（同じ設定なら 401）
```

### 信号設定から処理対象ビンを選ぶ

`FrequencyGrid.signal_bins()` は信号設定から、処理対象のビン番号を
昇順・重複なしの整数配列で返します。既定の `domain="half"` は `rfft` 用です。

```python
import numpy as np
from utils.grid import FrequencyGrid
from utils.signal import SignalScene, narrowband, broadband, linear

freq = FrequencyGrid(fs=8000, dF=10)
inputs = SignalScene(signals=[
    narrowband(linear(1000, 10), SL=100),
    narrowband(1020, SL=90),
    broadband(2000, 2200, SL=80),
])

bins = freq.signal_bins(inputs, t=2.0, n=1)
# 1020 Hz の最近傍±1ビンと、2000～2200 Hz の帯域内±1ビンの和集合
selected_hz = freq[bins]
x = np.zeros((4, freq.nfft))  # 実データに置き換える（素子数, 時間サンプル数）
X = np.fft.rfft(x, n=freq.nfft, axis=-1)
selected = X[..., bins]  # この配列だけを後段処理へ渡す
for k in bins:
    channel_values = X[..., k]
    frequency_hz = freq[k]
    # この周波数についてステアリング計算やビームフォーミングなどを行う

# 選択ビンのみを残したスペクトルを組み立てる場合
Y = np.zeros_like(X)
Y[..., bins] = selected
```

- 単一の信号、信号リスト（iterable）、`SignalScene` を受け取ります。
  `SignalScene` の雑音設定は選択に含めません。
- `t` は秒。瞬時周波数と帯域端をその時刻で評価します。
- 狭帯域は最近傍ビンと左右各 `n` ビン。広帯域は帯域内に中心周波数があるビンと
  その両側各 `n` ビン。帯域内にビンがなければ空です。既定は `n=0`。
- `domain="half"` は 0～fs/2、`domain="full"` は 0～fs 未満を対象とします。
  対象外の狭帯域信号は無視します。対象内では最近傍の有効ビンを選びます
  （奇数 FFT 長の fs/2 など、端点にビンがない場合も最後の有効ビン）。
- 選択範囲は配列端で切り詰めます。周波数の折り返しや、実信号の負周波数側に
  対応するビンの自動追加はしません。`full` では通常の FFT と同じ添字です。
- 配列選択はコピーです。処理結果を反映するには `Y[..., bins] = result` と代入します。
  FFT 自体は全ビンを計算し、その後段の処理対象を限定するユーティリティです。

### 選択したビンを for 文で処理する

`bin_indices(selection)` は `slice` または1次元整数配列を受け取り、
再利用可能なビン番号列を返します。`slice` には `range`、整数配列には独立した
NumPy の int64 配列を返します。`slice` ではビン配列を作りません。

```python
selection = freq.get_slice(1000, n=2)
bins = freq.bin_indices(selection)
for k in bins:
    channel_values = X[..., k]
    frequency_hz = freq[k]
    # このビンの処理を行う

# 複数信号から選んだビン配列も同じ書き方で扱える
for k in freq.bin_indices(freq.signal_bins(inputs, t=2.0, n=1)):
    channel_values = X[..., k]

# 通常の FFT の全ビンを反復
for k in freq.bin_indices(freq.frequencies_full_slice):
    frequency_hz = freq[k]
```

添字は fs 端点を含む格子全体（`nbin` 点）を基準に解釈します。
FFT の全ビンには `freq.frequencies_full_slice`、rfft の全ビンには `freq.frequencies_half_slice` を渡します。
`bin_indices()` に `domain` 引数はありません。`signal_bins()` の `domain` は維持しています。
`slice` は Python と同じ規則で端を切り詰め、負の添字や逆順にも対応します。
整数配列は順序・重複を保持し、負の添字は格子全体の末尾から数えます。
配列の範囲外の添字は呼び出し時にエラーになります。配列は内部でコピーするため、
呼び出し後に元の配列を変更しても反復対象は変わりません。
返り値は変数に保持し、何度でも `for k in bins:` で反復できます。
配列に統一したい場合は `np.asarray(bins)` を使えます。

## 2・3次元データの断面表示

`SliceViewer` は3次元の実数配列から指定軸の1点を取り出し、残る2軸を
ヒートマップで表示します。図の周囲のスライダーで断面位置を変更できます。
2次元配列を渡すと、指定軸の1点を取り出した1次元データをライン表示します。
`pip install -e '.[plot]'` で描画用の追加依存をインストールしてください。

```python
import numpy as np
import matplotlib.pyplot as plt
from utils.plot import SliceViewer

# 例: (時刻, 周波数, 方向)
data = np.random.default_rng(0).random((30, 64, 90))
viewer = SliceViewer(data, axis=0, index=10, slider_label="Time index",
                     cmap="viridis")
viewer.axes.set_xlabel("Direction index")
viewer.axes.set_ylabel("Frequency index")
viewer.figure.colorbar(viewer.image, ax=viewer.axes, label="Power")
plt.show()
```

2次元データの例です。`axis=0` なら行、`axis=1` なら列を切り替えます。

```python
data = np.random.default_rng(0).random((30, 128))  # (時刻, サンプル)
viewer = SliceViewer(data, axis=0, index=10, slider_label="Time index",
                     color="tab:blue", linewidth=1.5)
viewer.axes.set_xlabel("Sample index")
viewer.axes.set_ylabel("Amplitude")
plt.show()
```

3次元の整相結果から水平角のラインを表示する場合は、`line_axis` で残す軸を指定します。
残る俯仰角・周波数はそれぞれ独立したスライダーで選びます。

```python
# beam_db.shape == (水平角数, 俯仰角数, 周波数数)
# 複素振幅から振幅・パワー・dBへの変換は呼び出し側で行う
viewer = SliceViewer(
    beam_db,
    coords=(azimuths, elevations, frequencies),
    line_axis=0,
    indices={1: 10, 2: 20},
    axis_labels=("Azimuth [deg]", "Elevation [deg]", "Frequency [Hz]"),
    slider_position="bottom",
)
viewer.axes.set_ylabel("Beam output [dB]")
viewer.axes.grid(True)
viewer.set_index(15, axis=1)  # 俯仰だけ変更
viewer.set_index(30, axis=2)  # 周波数だけ変更
plt.show()
```

- この例の初期表示は `beam_db[:, 10, 20]` です。`indices` で省略した選択軸は0から始まります。
  `line_axis` と `axis` / `index` は同時指定できません。
- `axis_labels` はデータの次元順に指定し、表示軸とスライダーのラベルに使います。
  ラインの縦軸ラベルは `viewer.axes.set_ylabel(...)` で設定します。
- 複数スライダーでは `set_index(index, axis=...)` の軸指定が必須です。
  現在位置は読み取り専用の `viewer.indices`（軸番号→整数位置）で確認できます。
  `viewer.sliders[1]` と `viewer.slider_axes[1]` は軸1のスライダーとAxesです。
- 2本とも `slider_position` の指定側に配置し、軸番号順にプロットに近い側から並べます。
  複数スライダーでは `slider_ax` / `slider_label` は使わず、自動配置と `axis_labels` を使います。
  この場合、単数の `viewer.slider` / `viewer.slider_ax` は `None`、`viewer.index` はエラーになります。
  従来の1本スライダーでは引き続きこれらの属性を使えます。
- ラインの縦軸はデータ全体の範囲で固定し、2本のスライダーを操作しても変えません。

実座標は、入力データの次元順に `coords` で指定します。

```python
times = np.arange(30) * 0.1
frequencies = np.geomspace(100, 8000, 64)
angles = np.linspace(-90, 90, 90)
data = np.random.default_rng(0).random((30, 64, 90))
viewer = SliceViewer(data, coords=(times, frequencies, angles),
                     axis=0, index=10, slider_label="Time [s]", cmap="viridis")
viewer.axes.set(xlabel="Angle [deg]", ylabel="Frequency [Hz]")
viewer.figure.colorbar(viewer.image, ax=viewer.axes)
plt.show()

# 2次元入力: 横軸はfrequencies、スライダーの表示値はtimes
viewer = SliceViewer(data[:, :, 0], coords=(times, frequencies), axis=0)
viewer.axes.set(xlabel="Frequency [Hz]", ylabel="Amplitude")
plt.show()
```

- `coords` は次元数と同数の座標配列を渡します。各配列は対応する次元と同じ長さの
  1次元の有限実数で、厳密な昇順または降順とします。座標配列はコピーして保持します。
  `coords` 全体、または要素の `None` はサンプル番号を使います。
- スライダーは整数のサンプル位置で移動し、選択した実座標を表示します。
  `index` / `set_index()` の引数は実座標ではなく、引き続き整数位置です。
- 3次元入力で `coords` を渡した場合は `pcolormesh` を使い、不等間隔座標にも対応します。
  座標はセル中心とし、境界は隣接座標の中点、両端は半間隔の外挿で求めます。
  1点だけの軸は中心の前後0.5を境界とします。
  `extent`, `origin`, `interpolation`, `shading` との併用はできません。
  この場合の `viewer.image` は `QuadMesh` で、カラーバーや `set_clim()` に使えます。
- `axis` は切断する軸（負の軸番号も可）、`index` は初期位置（0始まり）。
  3次元入力は残る軸の順序を保ち、先の軸が縦、後の軸が横になります。
  2次元入力は残る軸の座標（省略時はサンプル番号）が横、データの値が縦になります。
- `viewer.axes` は描画先のMatplotlib `Axes` です。`set_title`, `set_xlabel`,
  `set_xlim`, `set_ylim`, `set_yscale`, `grid` などで設定を編集できます。
  設定は断面切り替え後も保持されます。`viewer.ax` も同じAxesを参照します。
  スライダー側のAxesは `viewer.slider_ax` です。
- `viewer.set_index(5)` でコードからも切り替えられます。現在位置は `viewer.index`。
- 既存の図には `ax=ax` で配置できます。スライダー用Axesも指定したい場合は、
  同じFigure内の別Axesを `slider_ax=slider_ax` に渡します。
- `slider_position="bottom"`（既定）、`"top"`、`"left"`、`"right"` で
  スライダーの配置を選べます。上下は横向き、左右は縦向きです。
  例: `SliceViewer(data, axis=0, slider_position="right")`。
  `slider_ax` を渡した場合はそのAxesの位置を保ち、`slider_position` は
  スライダーの向きだけを決めます。
- 座標指定なしの3次元入力の `cmap`, `extent`, `vmin`, `vmax`, `norm` などは `imshow` に渡されます。
  既定は `origin="lower", aspect="auto"`。色の範囲は全断面共通で、
  `norm` を指定しない場合は配列全体の有限・非マスク値から決まります。
  `norm` 指定時の範囲はそのNormalizeに従います。
  座標指定時は `pcolormesh` に描画引数を渡し、色範囲の決定方法は共通です。
- 2次元入力の `color`, `linewidth`, `marker` などは `plot` に渡されます。
  縦軸の範囲は配列全体の有限・非マスク値が収まる範囲で固定します。
  `viewer.axes.set_ylim(...)` で変更でき、既存Axesの手動設定も保持します。
  ラインは `viewer.line`、ヒートマップは `viewer.image` で参照でき、
  使用しない側は `None` になります。
- 複素数は `abs(data)` などで実数に変換してください。空の軸は受け付けません。
  切断軸が1点だけの場合はスライダーを無効にします。
- 元配列はコピーせず保持します。表示中は `viewer` への参照を保持してください。
  `viewer.disconnect()` はイベント接続を解除し、画像を残します。Figureを閉じた際にも解除します。
- 操作には対話可能なMatplotlibバックエンドが必要です。Notebookの静止画像表示では操作できません。

## Matplotlib のデータチップ

描画機能を使う場合は `pip install -e '.[plot]'` で追加依存をインストールします。
`DataTip.connect()` でホバー・退出・クリック・ドラッグの4イベントを一括接続できます。

```python
import matplotlib.pyplot as plt
from utils.plot import DataTip

fig, ax = plt.subplots()
ax.plot([0, 1, 2], [1, 4, 2], label="signal")

tip = DataTip(radius=10).connect(fig)  # 点への距離、単位はピクセル
plt.show()
```

`tip` は接続中、変数として保持してください。
`tip.connect()` は現在のFigure（`plt.gcf()`）へ接続します。
同じFigureへの再接続は重複せず、`tip.connect(other_fig)` で接続先を追加できます。
`tip.disconnect()` は一括接続した全Figureのイベントを解除し、ホバーとドラッグを終了します。
固定チップは残り、`tip.connect(fig)` で操作を再開できます。
マウス付近のデータをオレンジ色の点で強調し、元データとインデックス（0始まり）を表示します。
ホバー中のチップは範囲外に移動すると消え、ドラッグ中やツールバーのパン・ズーム中は表示しません。
左クリックで選択点のチップを固定できます。
別の点へ移動しても固定分は残り、複数のチップを表示できます。
固定済みの点やチップ上では重複表示せず、固定チップ本体または同じ点を左クリックすると削除します。
固定チップの枠内を左ドラッグすると、元の点に対するマウスの方向に応じて
右上・左上・左下・右下のいずれかに配置します。点からの間隔は12ポイントです。
5ピクセル以上動かすとドラッグになり、動かさず離すと従来どおり削除します。
固定してからチップの枠をドラッグしてください。Figure外へ出るとドラッグを終了し、
その時点の配置を保持します。3Dでもチップ操作中はグラフを回転させません。
`tip.clear_pinned()` で固定分を一括削除できます。
固定位置はリサイズ・ズーム・3D回転に追従し、値は固定した時点のものを保持します。
ラベル同士の重なりの自動調整は行いません。

### ホバー・スワイプの設定

```python
tip = DataTip(hover=False, swipe=True).connect(fig)

# インスタンス作成後も切り替え可能（次のマウスイベントから反映）
tip.hover = True
tip.swipe = False
```

- `hover=True`（既定）：カーソル付近のデータを表示します。
  `False` にしてもクリックによる固定と固定済みチップの操作は可能です。
- `swipe=False`（既定）：従来の操作を維持します。
  `True` にすると、固定チップのオレンジ色の点から左ボタンで左右にドラッグし、
  離したときに前後のデータ点へ移動します。先にクリックで固定してから操作します。

スワイプは横方向に20ピクセル以上、かつ縦方向より大きく動かすと成立します。
1回につき右でインデックスを1増やし、左で1減らします。
lineは元の配列順、画像・mesh・surfaceは同じ行の列順です。
軸の反転や3Dの視点によらず、この順序を使います。
端や欠損値ではその位置に留まり、次の行への折り返しはしません。
移動先が固定済みなら既存チップへ合流し、重複表示を防ぎます。
スワイプで移動すると、移動先の現在の元データを読み直します。
通常は元のチップ配置を保持し、合流時は移動先の配置を使います。
短いドラッグや縦方向主体のドラッグでは移動・削除せず、
動かさないクリックでは従来どおり削除します。
チップの枠内からのドラッグは、スワイプ設定によらず四方向への配置変更です。

### 対応する描画形式

- `plot(x, y)`：画面上で最も近い実サンプルの `x, y`。線分の補間値は使いません。
- 3D `plot(x, y, z)`：投影後に最も近い実サンプルの `x, y, z`。
- `imshow(A)`：カーソル下の画素の行・列、中心座標、元の値。
  `origin`、`extent`、反転軸に対応し、RGB/RGBAでは色の配列を表示します。
- `pcolormesh(X, Y, C)`：カーソル下のセルの行・列、四隅の平均座標、`C`。
  Gouraud表示は最も近い頂点の元の値を表示します。
- `plot_surface` / `plot_wireframe`：以下のように格子を登録すると、
  投影後に最も近い元の格子点の `x, y, z` を表示します。

```python
import numpy as np

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
X, Y = np.meshgrid(np.linspace(-2, 2, 30), np.linspace(-2, 2, 30))
Z = np.sin(X) * np.cos(Y)
surface = ax.plot_surface(X, Y, Z)

tip = DataTip()
tip.add_mesh(surface, X, Y, Z)  # wireframeでも同じ登録方法
tip.connect(fig)
plt.show()
```

3Dは面による遮蔽を判定せず、登録された格子全体から選びます。
描画側で間引いた場合も登録した元の格子が対象です。登録配列はコピーされるため、
元データを更新した場合は再登録します。点検索は各移動時に全点を走査します。
画像・セルと線が重なる場合は近くの線の点を優先します。
`pcolor` のPolyQuadMeshなど、上記以外のArtistは対象外です。

表示内容は `DataTip(formatter=lambda s: ...)` で変更できます。
引数の `DataTipSelection` には `artist`、`index`、`values`、画面座標 `xy` が入り、
現在の選択は `tip.selection`（未選択時は `None`）からも参照できます。
固定した選択は `tip.pinned` から参照できます。
接続解除は `tip.disconnect()`、一括接続と注釈・マーカー・登録データの削除は
`tip.remove()` で行います。
従来の `plt.connect(event_name, tip)` による手動接続も使えます。
手動接続は一括接続と併用せず、返されたIDを `plt.disconnect(cid)` で解除してください。
対話可能なMatplotlibバックエンドが必要です（静止画像のinline表示では動作しません）。
