"""Matplotlib の motion_notify_event に接続するデータチップ。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DataTipSelection:
    """選択した元データ。xy は注釈を置く画面上の座標（ピクセル）。"""

    artist: object
    index: tuple[int, ...]
    values: dict
    xy: tuple[float, float]


class DataTip:
    """呼び出し可能なホバーハンドラ。

    ``tip = DataTip().connect()`` で現在のFigureへ必要なイベントを一括接続する。
    ``connect(fig)`` でFigureを指定でき、``disconnect()`` で接続を解除する。
    従来どおり ``plt.connect('motion_notify_event', tip)`` でも使える。
    tip は接続中保持すること。plot、imshow、pcolormesh を自動検出する。
    surface/wireframe は ``add_mesh(artist, X, Y, Z)`` で元データを登録する。
    radius は点を選択する距離（ピクセル）。画像と平面メッシュはセル内で選択。
    formatter は DataTipSelection を受け取り表示文字列を返す関数。
    hover=False ではホバー表示のみを無効にする（クリックでの固定は可能）。
    swipe=True では固定点からの左右ドラッグで前後のサンプルへ移動する。
    2D格子では同じ行の前後の列へ移動。チップ本体のドラッグは配置変更。
    Matplotlib はインスタンス生成時にのみ必要。
    """

    def __init__(self, radius=10, formatter=None, *, hover=True, swipe=False):
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be positive and finite")
        from matplotlib.collections import QuadMesh
        from matplotlib.image import AxesImage
        from matplotlib.lines import Line2D

        self._types = (Line2D, AxesImage, QuadMesh)
        self.radius = float(radius)
        self.formatter = formatter or self._format
        self.hover = bool(hover)
        self.swipe = bool(swipe)
        self.selection = None
        self._meshes = {}
        self._annotations = {}
        self._markers = {}
        self._pinned = []
        self._drag = None
        self._connections = {}

    def connect(self, figure=None):
        """Figureへ4イベントを一括接続し、selfを返す。

        省略時は pyplot.gcf() を使用。同じFigureへの重複接続は行わない。
        異なるFigureを渡すと接続先を追加する。接続中はselfを保持すること。
        """
        if figure is None:
            from matplotlib import pyplot as plt
            figure = plt.gcf()
        canvas = figure.canvas
        if canvas not in self._connections:
            self._connections[canvas] = tuple(
                canvas.mpl_connect(name, self) for name in (
                    'motion_notify_event', 'figure_leave_event',
                    'button_press_event', 'button_release_event',
                )
            )
        return self

    def disconnect(self):
        """connect()で作った全接続を解除。固定チップ・登録データは保持する。

        ホバーとドラッグを終了する。手動のplt.connectによる接続は解除しない。
        connect()で再開できる。
        """
        for canvas, ids in self._connections.items():
            for cid in ids:
                canvas.mpl_disconnect(cid)
        self._connections.clear()
        self._drag = None
        self.clear()

    def add_mesh(self, artist, x, y, z):
        """3D surface/wireframe と対応する格子点を登録（配列はコピー）。

        選択は投影後の距離で行い、面による遮蔽は判定しない。
        データを変更した場合は再登録する。
        """
        if artist.axes is None or not hasattr(artist.axes, 'get_proj'):
            raise ValueError("artist must belong to a 3D axes")
        arrays = np.broadcast_arrays(*[
            np.ma.asarray(a, dtype=float).filled(np.nan) for a in (x, y, z)
        ])
        if arrays[0].ndim != 2:
            raise ValueError("x, y, z must broadcast to a 2D grid")
        self._meshes[artist] = tuple(a.copy() for a in arrays)
        return artist

    @staticmethod
    def _format(selection):
        label = selection.artist.get_label()
        lines = [label] if label and not label.startswith('_') else []
        lines.append('index = ' + ', '.join(map(str, selection.index)))
        for name, value in selection.values.items():
            text = f'{value:.6g}' if np.isscalar(value) and isinstance(value, (int, float, np.number)) else str(value)
            lines.append(f'{name} = {text}')
        return '\n'.join(lines)

    def _point(self, artist, arrays, transform, names, originals=None):
        shape = arrays[0].shape
        flat = [np.asarray(a).ravel() for a in arrays]
        if len(flat) == 3:
            from mpl_toolkits.mplot3d import proj3d
            px, py, _ = proj3d.proj_transform(*flat, artist.axes.get_proj())
        else:
            px, py = flat
        pixels = transform.transform(np.column_stack((px, py)))
        valid = np.isfinite(pixels).all(axis=1)
        valid &= np.isfinite(np.column_stack(flat)).all(axis=1)
        if artist.get_clip_on():
            bbox = artist.axes.bbox
            valid &= ((pixels[:, 0] >= bbox.xmin) & (pixels[:, 0] <= bbox.xmax)
                      & (pixels[:, 1] >= bbox.ymin) & (pixels[:, 1] <= bbox.ymax))
        distance = np.linalg.norm(pixels - self._mouse, axis=1)
        distance[~valid] = np.inf
        if not distance.size:
            return None
        i = int(np.argmin(distance))
        if distance[i] > self.radius:
            return None
        values = flat if originals is None else [np.asanyarray(a).ravel() for a in originals]
        return distance[i], DataTipSelection(
            artist, tuple(int(j) for j in np.unravel_index(i, shape)),
            dict(zip(names, (a[i] for a in values))), tuple(pixels[i]),
        )

    def _image(self, artist):
        a = artist.get_array()
        rows, cols = a.shape[:2]
        x, y = artist.get_transform().inverted().transform(self._mouse)
        left, right, bottom, top = artist.get_extent()
        if right == left or top == bottom or not rows or not cols:
            return None
        u, v = (x-left)/(right-left), (y-bottom)/(top-bottom)
        if not (0 <= u < 1 and 0 <= v < 1):
            return None
        if artist.origin == 'upper':
            v = 1-v
        row, col = min(int(v*rows), rows-1), int(u*cols)
        value = a[row, col]
        if np.ma.is_masked(value):
            return None
        cy = (row + .5)/rows
        if artist.origin == 'upper':
            cy = 1-cy
        center = (left + (col+.5)/cols*(right-left), bottom + cy*(top-bottom))
        return 0, DataTipSelection(artist, (row, col),
            dict(x=center[0], y=center[1], value=value),
            tuple(artist.get_transform().transform(center)))

    def _quadmesh(self, artist, event):
        coordinates = artist.get_coordinates()
        a = artist.get_array()
        if a is None:
            return None
        rows, cols = np.array(coordinates.shape[:2])-1
        # Gouraud は頂点値なので、補間せず最近傍の元頂点を選ぶ。
        if a.shape[:2] == coordinates.shape[:2]:
            hit = self._point(artist, (coordinates[..., 0], coordinates[..., 1]),
                              artist.get_transform(), ('x', 'y'))
            if hit is None or np.ma.is_masked(a[hit[1].index]):
                return None
            hit[1].values['value'] = a[hit[1].index]
            return hit
        contains, info = artist.contains(event)
        if not contains:
            return None
        values = a.reshape((rows, cols) + a.shape[2:])
        for i in info['ind']:
            row, col = divmod(int(i), cols)
            value = values[row, col]
            if np.ma.is_masked(value):
                continue
            center = coordinates[row:row+2, col:col+2].mean(axis=(0, 1))
            return 0, DataTipSelection(artist, (row, col),
                dict(x=center[0], y=center[1], value=value),
                tuple(artist.get_transform().transform(center)))
        return None

    def __call__(self, event):
        """移動・ボタン押下/解放・Figure退出イベントを処理する。"""
        if self._drag is not None and self._handle_drag(event):
            return
        if event.name == 'button_release_event':
            return
        clicking = event.name == 'button_press_event'
        if clicking and event.button != 1:
            return
        self.clear()
        if event.inaxes is not None and event.inaxes.get_navigate_mode() is not None:
            return
        # チップ本体を優先し、背後のデータを拾わない。
        if event.name != 'figure_leave_event':
            for i in range(len(self._pinned)-1, -1, -1):
                _, annotation, marker = self._pinned[i]
                if annotation.figure.canvas is not event.canvas:
                    continue
                if annotation.contains(event)[0] or marker.contains(event)[0]:
                    if clicking:
                        # 枠内からの操作だけをドラッグとして扱う。
                        on_label = annotation.get_bbox_patch().contains(event)[0]
                        if on_label or (self.swipe and marker.contains(event)[0]):
                            self._drag = dict(pin=self._pinned[i],
                                start=np.array([event.x, event.y]), moved=False,
                                swipe=not on_label)
                            # Axes3D の既定の左ドラッグ回転との競合を防ぐ。
                            if hasattr(annotation.axes, 'get_proj'):
                                annotation.axes.button_pressed = None
                        else:
                            annotation.remove()
                            marker.remove()
                            del self._pinned[i]
                            event.canvas.draw_idle()
                    return
        ax = event.inaxes
        if ax is None or event.name == 'figure_leave_event' or (not clicking and event.button is not None):
            return
        if not clicking and not self.hover:
            return
        self._mouse = np.array([event.x, event.y])
        hits = []
        line_type, image_type, mesh_type = self._types
        for artist in ax.get_children():
            if not artist.get_visible() or artist in self._annotations.values() or artist in self._markers.values():
                continue
            hit = None
            if artist in self._meshes:
                hit = self._point(artist, self._meshes[artist], ax.transData, ('x', 'y', 'z'))
            elif isinstance(artist, line_type):
                if hasattr(artist, 'get_data_3d'):
                    arrays = tuple(np.ma.asarray(a, dtype=float).filled(np.nan)
                                   for a in artist.get_data_3d())
                    hit = self._point(artist, arrays, ax.transData, ('x', 'y', 'z'))
                else:
                    xy = artist.get_xydata()
                    hit = self._point(artist, (xy[:, 0], xy[:, 1]), artist.get_transform(),
                                      ('x', 'y'), artist.get_data())
            elif isinstance(artist, image_type):
                hit = self._image(artist)
            elif isinstance(artist, mesh_type):
                hit = self._quadmesh(artist, event)
            if hit is not None:
                # 点を背景の画像・セルより優先。同距離なら上の描画順を優先。
                is_cell = isinstance(artist, (image_type, mesh_type))
                hits.append(((is_cell, hit[0], -artist.get_zorder(), -len(hits)), hit[1]))
        if not hits:
            return
        self.selection = min(hits, key=lambda h: h[0])[1]
        if clicking:
            self._toggle_pin(self.selection)
            event.canvas.draw_idle()
            return
        if any(s.artist is self.selection.artist and s.index == self.selection.index
               for s, _, _ in self._pinned):
            return
        annotation = self._annotations.get(ax)
        if annotation is None:
            annotation = ax.annotate('', (0, 0), xycoords='figure pixels',
                xytext=(12, 12), textcoords='offset points',
                bbox=dict(boxstyle='round', fc='white', ec='orange', alpha=.95),
                arrowprops=dict(arrowstyle='->', color='orange'),
                annotation_clip=False, zorder=10000)
            self._annotations[ax] = annotation
            from matplotlib.transforms import IdentityTransform
            marker = line_type([], [], marker='o', markersize=6,
                markerfacecolor='orange', markeredgecolor='orange',
                markeredgewidth=0, linestyle='none', transform=IdentityTransform(),
                zorder=9999)
            ax.add_artist(marker)
            self._markers[ax] = marker
        marker = self._markers[ax]
        marker.set_data([self.selection.xy[0]], [self.selection.xy[1]])
        marker.set_visible(True)
        annotation.xy = self.selection.xy
        annotation.set_text(self.formatter(self.selection))
        annotation.set_visible(True)
        event.canvas.draw_idle()

    def _handle_drag(self, event):
        state = self._drag
        _, annotation, marker = state['pin']
        if event.canvas is not annotation.figure.canvas:
            return False
        if event.name == 'figure_leave_event':
            self._drag = None  # 外でのボタン解放を取り逃してもドラッグを残さない。
            return True
        if event.name not in ('motion_notify_event', 'button_release_event'):
            return True
        if event.name == 'button_release_event' and event.button != 1:
            return True
        mouse = np.array([event.x, event.y])
        if state.get('swipe', False):
            # 点からのスワイプは、解放時に1サンプルだけ移動する。
            if np.linalg.norm(mouse - state['start']) >= 5:
                state['moved'] = True
            if event.name == 'button_release_event':
                dx, dy = mouse - state['start']
                if self.swipe and abs(dx) >= 20 and abs(dx) > abs(dy):
                    self._step_pin(state['pin'], 1 if dx > 0 else -1)
                elif not state['moved']:
                    annotation.remove()
                    marker.remove()
                    self._pinned = [pin for pin in self._pinned if pin is not state['pin']]
                self._drag = None
                event.canvas.draw_idle()
            return True
        if np.linalg.norm(mouse - state['start']) >= 5:
            state['moved'] = True
        if state['moved']:
            renderer = event.canvas.get_renderer()
            anchor = annotation.xycoords(renderer).transform((0, 0))
            right, upper = mouse >= anchor
            annotation.set_position((12 if right else -12, 12 if upper else -12))
            annotation.set_horizontalalignment('left' if right else 'right')
            annotation.set_verticalalignment('bottom' if upper else 'top')
        if event.name == 'button_release_event':
            if not state['moved']:
                annotation.remove()
                marker.remove()
                self._pinned = [pin for pin in self._pinned if pin is not state['pin']]
            self._drag = None
        event.canvas.draw_idle()
        return True

    def _sample_at(self, artist, index):
        """元データの指定位置を取得。2D格子は(row, col)。範囲外・欠損はNone。"""
        if any(i < 0 for i in index):
            return None
        line_type, image_type, mesh_type = self._types
        transform = artist.get_transform()
        try:
            if artist in self._meshes:
                position = [a[index] for a in self._meshes[artist]]
                values = dict(zip(('x', 'y', 'z'), position))
            elif isinstance(artist, line_type):
                if hasattr(artist, 'get_data_3d'):
                    position = [np.asanyarray(a)[index] for a in artist.get_data_3d()]
                    values = dict(zip(('x', 'y', 'z'), position))
                else:
                    position = artist.get_xydata()[index[0]]
                    values = dict(zip(('x', 'y'),
                        (np.asanyarray(a)[index] for a in artist.get_data())))
            elif isinstance(artist, image_type):
                a = artist.get_array()
                value = a[index]
                row, col = index
                rows, cols = a.shape[:2]
                left, right, bottom, top = artist.get_extent()
                v = (row + .5)/rows
                if artist.origin == 'upper':
                    v = 1-v
                position = (left + (col+.5)/cols*(right-left), bottom + v*(top-bottom))
                values = dict(x=position[0], y=position[1], value=value)
            elif isinstance(artist, mesh_type):
                coordinates = artist.get_coordinates()
                a = artist.get_array()
                if a is None:
                    return None
                if a.shape[:2] == coordinates.shape[:2]:
                    position, value = coordinates[index], a[index]
                else:
                    rows, cols = np.array(coordinates.shape[:2])-1
                    value = a.reshape((rows, cols) + a.shape[2:])[index]
                    row, col = index
                    position = coordinates[row:row+2, col:col+2].mean(axis=(0, 1))
                values = dict(x=position[0], y=position[1], value=value)
            else:
                return None
        except IndexError:
            return None
        if any(np.ma.is_masked(v) for v in values.values()):
            return None
        if not np.isfinite(np.asarray(position, dtype=float)).all():
            return None
        if 'value' in values and not np.isfinite(values['value']).all():
            return None
        if 'z' in values:
            from mpl_toolkits.mplot3d import proj3d
            x, y, _ = proj3d.proj_transform(*position, artist.axes.get_proj())
            pixel = artist.axes.transData.transform((x, y))
        else:
            pixel = transform.transform(position)
        if not np.isfinite(pixel).all():
            return None
        return DataTipSelection(artist, index, values, tuple(pixel))

    def _step_pin(self, pin, step):
        selection, annotation, marker = pin
        index = (*selection.index[:-1], selection.index[-1] + step)
        target = self._sample_at(selection.artist, index)
        if target is None:
            return
        placement = annotation.get_position(), annotation.get_ha(), annotation.get_va()
        annotation.remove()
        marker.remove()
        self._pinned = [p for p in self._pinned if p is not pin]
        self.selection = target
        # 移動先がすでに固定済みなら、そのチップへ合流する。
        if any(s.artist is target.artist and s.index == target.index for s, _, _ in self._pinned):
            return
        self._toggle_pin(target)
        annotation = self._pinned[-1][1]
        annotation.set_position(placement[0])
        annotation.set_horizontalalignment(placement[1])
        annotation.set_verticalalignment(placement[2])

    @property
    def pinned(self):
        """固定した選択のタプル。値は固定時点のスナップショット。"""
        return tuple(s for s, _, _ in self._pinned)

    def _toggle_pin(self, selection):
        for i, (s, annotation, marker) in enumerate(self._pinned):
            if s.artist is selection.artist and s.index == selection.index:
                annotation.remove()
                marker.remove()
                del self._pinned[i]
                return
        from matplotlib.transforms import Affine2D

        selection = DataTipSelection(selection.artist, selection.index,
            {k: v.copy() if isinstance(v, np.ndarray) else v
             for k, v in selection.values.items()}, selection.xy)
        artist = selection.artist
        ax = artist.axes
        is_3d = 'z' in selection.values
        if not is_3d:
            position = artist.get_transform().inverted().transform(selection.xy)

        def coordinates(renderer):
            # 描画時に再投影するので、リサイズ・ズーム・3D回転にも追従する。
            if is_3d:
                from mpl_toolkits.mplot3d import proj3d
                x, y, _ = proj3d.proj_transform(
                    *(selection.values[k] for k in ('x', 'y', 'z')), ax.get_proj())
                pixel = ax.transData.transform((x, y))
            else:
                pixel = artist.get_transform().transform(position)
            return Affine2D().translate(*pixel)

        annotation = ax.annotate(self.formatter(selection), (0, 0), xycoords=coordinates,
            xytext=(12, 12), textcoords='offset points',
            bbox=dict(boxstyle='round', fc='white', ec='orange', alpha=.95),
            arrowprops=dict(arrowstyle='->', color='orange'),
            annotation_clip=False, zorder=10000)
        marker = ax.annotate('●', (0, 0), xycoords=coordinates, color='orange',
            fontsize=8, ha='center', va='center', annotation_clip=False, zorder=9999)
        self._pinned.append((selection, annotation, marker))

    def clear_pinned(self):
        """固定したデータチップをすべて削除する。"""
        self._drag = None
        canvases = set()
        for _, annotation, marker in self._pinned:
            canvases.add(annotation.figure.canvas)
            annotation.remove()
            marker.remove()
        self._pinned.clear()
        for canvas in canvases:
            canvas.draw_idle()

    def clear(self):
        """ホバー中のデータチップを隠す（固定分は残す）。"""
        self.selection = None
        for marker in self._markers.values():
            marker.set_visible(False)
        for annotation in self._annotations.values():
            if annotation.get_visible():
                annotation.set_visible(False)
                annotation.figure.canvas.draw_idle()

    def remove(self):
        """一括接続・注釈・登録データを解放。手動接続は呼び出し側で解除。"""
        self.disconnect()
        self.clear_pinned()
        for annotation in self._annotations.values():
            annotation.remove()
        for marker in self._markers.values():
            marker.remove()
        self._markers.clear()
        self._annotations.clear()
        self._meshes.clear()
