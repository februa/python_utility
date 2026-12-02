# 信号処理ユーティリティ

他の Python プロジェクトから利用する、信号処理向けの便利関数・クラスを集めたパッケージです。
Python 3.10 以上に対応し、NumPy を使用します。

## 構成

```text
utils/
├── pyproject.toml
├── README.md
├── src/
│   └── utils/
│       ├── __init__.py
│       ├── beam_grid.py
│       ├── buffer.py
│       └── history.py
└── tests/
    ├── test_beam_grid.py
    ├── test_buffer.py
    └── test_history.py
```

配布名は `signal-processing-utils`、Python の import 名は `utils` です。
新しい機能は用途ごとのモジュールとして `src/utils/` に追加します。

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
from utils.beam_grid import BeamGrid, GridScale

grid = BeamGrid.from_range(
    start=-np.pi / 2,
    stop=np.pi / 2,
    nbeam=5,
    scale=GridScale.SIN,
)
print(np.rad2deg(grid.angles))
```

`BeamGrid` は ANGLE / SIN / COS スケールの角度格子を扱います。
角度の単位はラジアンです。`from_array()` で指定角度の格子も作成できます。
詳しい利用例は `python -m utils.beam_grid` で実行できます。

### 2D格子の方向ベクトルと虚ビーム

```python
from utils import beam_directions

az = BeamGrid.from_range(0, np.pi, 9, GridScale.COS)
el = BeamGrid.from_array(np.deg2rad([-15, 0, 15]))
directions = beam_directions(az, el, npad_az=2)
assert directions.shape == (3, 13, 3)  # (el, az + 両端の虚ビーム, xyz)
physical = directions[:, 2:2 + az.nbeam, :]
```

各点の単位方向ベクトルは `(cos(el)*cos(az), cos(el)*sin(az), sin(el))`。
`npad_az` は az の**片側あたり**の追加数で、既定値は0です。元の ANGLE／SIN／COS
スケールの刻み幅で外挿し、el は延長しません。`from_array()` で作った az は
`npad_az=0` の場合のみ使用できます。虚ビームの信号値や重みは生成しません。

この関数に渡す実ビームの az 範囲は、COS なら `[kπ, (k+1)π]`、
SIN なら `[-π/2+kπ, π/2+kπ]`（k は整数）の一つに収めます。
両端は含められますが、内部で折り返す範囲はパディング数によらずエラーです。
虚ビームはその境界を越えて外挿できます。`BeamGrid` 自体は引き続き全周も表現できます。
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
from utils import beam_directions
from utils.beam_grid import BeamGrid, GridScale

az_grid = BeamGrid.from_range(0, np.pi, 9, GridScale.COS)
el_grid = BeamGrid.from_array(np.deg2rad([-15, 0, 15]))
selected = az_grid.get_slice(*np.deg2rad([30, 120]))
if selected.start == selected.stop:
    raise ValueError("指定範囲にビームがありません")

az_sim = BeamGrid.from_array(az_grid.angles[selected])
directions = beam_directions(az_sim, el_grid)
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
directions = beam_directions(az_sim, el_grid, npad_az=npad_az)
physical = directions[:, npad_az:npad_az + az_sim.nbeam, :]
```

生成されるのは選択範囲内の実ビームと、その両端の虚ビームです。
虚ビームは選択範囲の外にも配置されます。COS／SIN の部分格子にも、
前述の単調な半周期内に収める条件が適用されます。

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
from utils import Buffer  # from utils.buffer import Buffer も可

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
from utils import HistoryBuffer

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

`InputSignals` は信号と雑音を別々に複数登録し、設定の時間評価・RMS 電圧への
変換・片側パワースペクトル密度（PSD）の計算を行います。波形生成、フィルタの
設計・適用、アレイへの伝搬処理は含みません。

```python
from utils import (InputSignals, NarrowBandSignal, BroadBandSignal,
                   IsotropicNoise, BandPassSpec)

inputs = InputSignals(
    signals=[
        NarrowBandSignal(SL=100, f=lambda t: 1000 + 10*t, az=0, el=0),
        BroadBandSignal(SL=90, TL=10, f_low=500, f_high=2000,
                        az=lambda t: 0.01*t, el=0,
                        spectrum=lambda f: (f / 1000)**2),
    ],
    noises=[
        IsotropicNoise(NL=lambda t: 60 + t,
                       bandpass=BandPassSpec(f_low=500, f_high=2000),
                       dimension=3),
        IsotropicNoise(NL=50, bandpass=BandPassSpec(f_low=100, f_high=800),
                       dimension=2, spectrum=lambda f: 1/f),
    ],
    # 一例。使用するレベルの基準・センサ感度に合わせて指定する。
    db_to_v=lambda db: 1e-6 * 10**(db / 20),
)
snapshot = inputs.at(2.0)
voltage = inputs.voltage("0", t=2.0)
psd = inputs.psd("1", edges=[0, 500, 1000, 1500, 2000, 2500], t=2.0)
noise_psd = inputs.noise_psd("0", edges=[0, 500, 1000, 2000], t=2.0)
```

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
  信号には `add/get/update/remove`、雑音には `add_noise/get_noise/update_noise/remove_noise`
  を使い任意の名前で管理できます。重複名はエラーです。
  `signals` / `noises` はリストのコピー、各設定は変更不可の dataclass です。
  更新は新しい設定を渡して行います。

### ファクトリ関数で短く定義する

既存のクラスと同じ設定オブジェクトを返す関数を用意しています。
`narrowband` / `broadband` は `az=0`, `el=0`, `TL=0` が既定値です。
`isotropic_noise` は帯域指定から `BandPassSpec` も作成します。
単位は既存クラスと同じ（Hz、rad、秒、dB）です。

```python
from utils import (InputSignals, narrowband, broadband, isotropic_noise,
                   linear, sinusoidal, db_to_voltage)

inputs = InputSignals(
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
from utils import OverlapSaveFilter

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
from utils import ArrayGeometry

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
