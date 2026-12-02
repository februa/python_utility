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
│       └── beam_grid.py
└── tests/
    └── test_beam_grid.py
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
