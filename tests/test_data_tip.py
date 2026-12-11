import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
from mpl_toolkits.mplot3d import proj3d

from utils.plot import DataTip


@pytest.fixture
def axes():
    fig, ax = plt.subplots()
    yield fig, ax
    plt.close(fig)


def move(fig, ax, tip, xy, transform=None):
    fig.canvas.draw()
    px, py = (transform or ax.transData).transform(xy)
    event = MouseEvent('motion_notify_event', fig.canvas, px, py)
    tip(event)
    fig.canvas.draw()  # 注釈・強調マーカーも描画可能であること
    return tip.selection


def test_line_selects_sample_not_segment_and_clears(axes):
    fig, ax = axes
    line, = ax.plot([0, 10], [0, 10], label='samples')
    tip = DataTip()
    cid = fig.canvas.mpl_connect('motion_notify_event', tip)
    assert move(fig, ax, tip, (5, 5)) is None
    selected = move(fig, ax, tip, (10, 10))
    assert selected.artist is line
    assert selected.index == (1,)
    assert selected.values == dict(x=10, y=10)
    # 再選択で強調マーカー自身を拾わない
    assert move(fig, ax, tip, (10, 10)).artist is line
    tip(MouseEvent('motion_notify_event', fig.canvas, -10, -10))
    assert tip.selection is None
    assert not any(a.get_visible() for a in tip._annotations.values())
    fig.canvas.mpl_disconnect(cid)
    tip.remove()
    assert len(ax.lines) == 1


def test_log_scale_and_hidden_nan_lines(axes):
    fig, ax = axes
    ax.set_xscale('log')
    ax.plot([1, 10, 100], [0, np.nan, 2])
    hidden, = ax.plot([100], [2])
    hidden.set_visible(False)
    tip = DataTip()
    assert move(fig, ax, tip, (100, 2)).index == (2,)
    ax.set_xlim(20, 200)
    assert move(fig, ax, tip, (100, 2)).index == (2,)


@pytest.mark.parametrize('origin', ['upper', 'lower'])
@pytest.mark.parametrize('extent', [None, (10, 40, 20, 60), (40, 10, 60, 20)])
def test_image_origin_extent(axes, origin, extent):
    fig, ax = axes
    image = ax.imshow(np.arange(6).reshape(2, 3), origin=origin, extent=extent)
    left, right, bottom, top = image.get_extent()
    x = left + (right-left)*.5
    v = .25 if origin == 'upper' else .75
    y = bottom + (top-bottom)*v
    selected = move(fig, ax, DataTip(), (x, y))
    assert selected.index == (1, 1)
    assert selected.values['value'] == 4


def test_masked_image_and_rgb(axes):
    fig, ax = axes
    a = np.ma.array([[1, 2]], mask=[[True, False]])
    image = ax.imshow(a)
    tip = DataTip()
    assert move(fig, ax, tip, (0, 0)) is None
    image.remove()
    ax.imshow(np.array([[[1., 0., 0.], [0., 1., 0.]]]))
    np.testing.assert_array_equal(move(fig, ax, tip, (1, 0)).values['value'], [0, 1, 0])


@pytest.mark.parametrize('shading', ['flat', 'nearest', 'gouraud'])
def test_quadmesh(axes, shading):
    fig, ax = axes
    if shading == 'flat':
        ax.pcolormesh([0, 2, 4], [0, 2, 4], [[1, 2], [3, 4]], shading=shading)
        point = (3, 3)
    else:
        ax.pcolormesh([1, 3], [1, 3], [[1, 2], [3, 4]], shading=shading)
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4)
        point = (3, 3)
    selected = move(fig, ax, DataTip(), point)
    assert selected.index == (1, 1)
    assert selected.values == dict(x=3, y=3, value=4)


@pytest.mark.parametrize('kind', ['plot_surface', 'plot_wireframe', 'plot'])
def test_3d_after_rotation(kind):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    x, y = np.meshgrid(np.arange(3.), np.arange(3.))
    z = x+y
    tip = DataTip()
    if kind == 'plot':
        ax.plot(x.ravel(), y.ravel(), z.ravel())
    else:
        artist = getattr(ax, kind)(x, y, z)
        tip.add_mesh(artist, x, y, z)
    for azimuth in (-60, 30):
        ax.view_init(elev=30, azim=azimuth)
        fig.canvas.draw()
        px, py, _ = proj3d.proj_transform(1, 1, 2, ax.get_proj())
        selected = move(fig, ax, tip, (px, py))
        assert selected.values == dict(x=1, y=1, z=2)
    plt.close(fig)


def test_line_over_image_and_formatter(axes):
    fig, ax = axes
    ax.imshow(np.ones((3, 3)))
    line, = ax.plot([1], [1])
    tip = DataTip(formatter=lambda s: f'point {s.index}')
    assert move(fig, ax, tip, (1, 1)).artist is line
    assert tip._annotations[ax].get_text() == 'point (0,)'


def test_mesh_masked_cell(axes):
    fig, ax = axes
    ax.pcolormesh(np.ma.array([[1, 2], [3, 4]], mask=[[1, 0], [0, 0]]))
    assert move(fig, ax, DataTip(), (.5, .5)) is None


def click(fig, ax, tip, xy, button=1):
    fig.canvas.draw()
    px, py = ax.transData.transform(xy)
    event = MouseEvent('button_press_event', fig.canvas, px, py, button=button)
    tip(event)
    tip(MouseEvent('button_release_event', fig.canvas, px, py, button=button))
    fig.canvas.draw()


def test_pins_coexist_no_duplicates_and_toggle(axes):
    fig, ax = axes
    ax.plot([0, 1, 2], [0, 1, 0])
    tip = DataTip()
    move(fig, ax, tip, (0, 0))
    click(fig, ax, tip, (0, 0))
    assert len(tip.pinned) == 1
    move(fig, ax, tip, (1, 1))
    assert tip._annotations[ax].get_visible()
    assert tip._pinned[0][1].get_visible()
    click(fig, ax, tip, (1, 1))
    assert len(tip.pinned) == 2
    move(fig, ax, tip, (0, 0))
    assert not tip._annotations[ax].get_visible()
    click(fig, ax, tip, (0, 0))
    assert len(tip.pinned) == 1
    tip(MouseEvent('figure_leave_event', fig.canvas, -1, -1))
    assert len(tip.pinned) == 1
    tip.clear_pinned()
    assert tip.pinned == ()


def test_hover_and_click_pinned_label(axes):
    fig, ax = axes
    ax.plot([0, 1, 2], [0, 1, 0])
    tip = DataTip()
    click(fig, ax, tip, (1, 1))
    annotation = tip._pinned[0][1]
    box = annotation.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
    px, py = (box.x0 + box.x1)/2, (box.y0 + box.y1)/2
    # 枠がAxesの外でもクリックできる。
    tip(MouseEvent('motion_notify_event', fig.canvas, px, py))
    assert tip.selection is None
    assert len(tip.pinned) == 1
    tip(MouseEvent('button_press_event', fig.canvas, px, py, button=1))
    assert len(tip.pinned) == 1  # 解放時にクリックかドラッグかが確定
    tip(MouseEvent('button_release_event', fig.canvas, px, py, button=1))
    assert tip.pinned == ()
    assert annotation not in ax.texts


@pytest.mark.parametrize('kind', ['line', 'image', 'mesh', 'surface'])
def test_pinned_tracks_view_changes_and_remove(kind):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d' if kind == 'surface' else None)
    tip = DataTip()
    if kind == 'line':
        ax.plot([0, 1, 2], [0, 1, 0])
    elif kind == 'image':
        ax.imshow(np.arange(9).reshape(3, 3))
    elif kind == 'mesh':
        ax.pcolormesh([.5, 1.5, 2.5], [.5, 1.5, 2.5], [[1, 2], [3, 4]])
    else:
        x, y = np.meshgrid(np.arange(3.), np.arange(3.))
        tip.add_mesh(ax.plot_surface(x, y, x+y), x, y, x+y)
    fig.canvas.draw()
    point = proj3d.proj_transform(1, 1, 2, ax.get_proj())[:2] if kind == 'surface' else (1, 1)
    click(fig, ax, tip, point)
    assert len(tip.pinned) == 1
    annotation = tip._pinned[0][1]
    if kind == 'surface':
        ax.view_init(elev=50, azim=25)
        point = proj3d.proj_transform(1, 1, 2, ax.get_proj())[:2]
    else:
        ax.set_xlim(-2, 4)
    fig.set_size_inches(8, 5)
    fig.canvas.draw()
    anchor = annotation.xycoords(fig.canvas.get_renderer()).transform((0, 0))
    np.testing.assert_allclose(anchor, ax.transData.transform(point), atol=1e-8)
    tip.remove()
    assert not ax.texts
    assert not tip.pinned
    plt.close(fig)


def test_navigation_and_nonleft_click_do_not_pin(axes):
    fig, ax = axes
    ax.plot([0, 1], [0, 1])
    tip = DataTip()
    click(fig, ax, tip, (1, 1), button=3)
    assert not tip.pinned
    from matplotlib.backend_bases import NavigationToolbar2
    toolbar = NavigationToolbar2(fig.canvas)
    toolbar.pan()
    click(fig, ax, tip, (1, 1))
    assert not tip.pinned


@pytest.mark.parametrize('offset', [(80, 80), (-80, 80), (-80, -80), (80, -80)])
@pytest.mark.parametrize('three_d', [False, True])
def test_drag_pinned_tip_to_corner(offset, three_d):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d' if three_d else None)
    if three_d:
        ax.plot([0, 1, 2], [0, 1, 2], [0, 1, 2])
    else:
        ax.plot([0, 1, 2], [0, 1, 0])
    tip = DataTip()
    tip.connect(fig)
    fig.canvas.draw()
    point = proj3d.proj_transform(1, 1, 1, ax.get_proj())[:2] if three_d else (1, 1)
    click(fig, ax, tip, point)
    annotation = tip._pinned[0][1]
    box = annotation.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
    start = ((box.x0+box.x1)/2, (box.y0+box.y1)/2)
    anchor = annotation.xycoords(fig.canvas.get_renderer()).transform((0, 0))
    end = anchor + offset
    original_view = (ax.elev, ax.azim) if three_d else None
    for name, xy in [('button_press_event', start), ('motion_notify_event', end),
                     ('button_release_event', end)]:
        event = MouseEvent(name, fig.canvas, *xy, button=1)
        fig.canvas.callbacks.process(name, event)
    assert len(tip.pinned) == 1
    assert tip._drag is None
    assert annotation.get_position() == tuple(12 if n > 0 else -12 for n in offset)
    assert annotation.get_ha() == ('left' if offset[0] > 0 else 'right')
    assert annotation.get_va() == ('bottom' if offset[1] > 0 else 'top')
    if three_d:
        assert (ax.elev, ax.azim) == original_view
    fig.set_size_inches(8, 5)
    fig.canvas.draw()
    assert annotation.get_position() == tuple(12 if n > 0 else -12 for n in offset)
    # 移動後のチップもクリックで削除可能。
    box = annotation.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
    center = ((box.x0+box.x1)/2, (box.y0+box.y1)/2)
    for name in ('button_press_event', 'button_release_event'):
        fig.canvas.callbacks.process(name, MouseEvent(name, fig.canvas, *center, button=1))
    assert not tip.pinned
    plt.close(fig)


def test_drag_cancellation_and_click_jitter(axes):
    fig, ax = axes
    ax.plot([0, 1, 2], [0, 1, 0])
    tip = DataTip()
    click(fig, ax, tip, (1, 1))
    annotation = tip._pinned[0][1]
    box = annotation.get_bbox_patch().get_window_extent(fig.canvas.get_renderer())
    x, y = (box.x0+box.x1)/2, (box.y0+box.y1)/2
    tip(MouseEvent('button_press_event', fig.canvas, x, y, button=1))
    tip(MouseEvent('figure_leave_event', fig.canvas, -1, -1))
    assert tip._drag is None
    assert len(tip.pinned) == 1
    tip(MouseEvent('button_press_event', fig.canvas, x, y, button=1))
    tip(MouseEvent('motion_notify_event', fig.canvas, x+1, y+1, button=1))
    tip(MouseEvent('button_release_event', fig.canvas, x+1, y+1, button=1))
    assert not tip.pinned
    click(fig, ax, tip, (1, 1))
    tip(MouseEvent('button_press_event', fig.canvas, x, y, button=1))
    tip.clear_pinned()
    assert tip._drag is None


def emit(fig, ax, name, xy=(1, 1), button=None):
    px, py = ax.transData.transform(xy)
    event = MouseEvent(name, fig.canvas, px, py, button=button)
    fig.canvas.callbacks.process(name, event)


def test_connect_default_duplicate_disconnect_and_reconnect(axes):
    fig, ax = axes
    line, = ax.plot([0, 1, 2], [0, 1, 0])
    fig.canvas.draw()
    tip = DataTip().connect()
    assert tip.connect(fig) is tip
    emit(fig, ax, 'motion_notify_event')
    assert tip.selection.artist is line
    emit(fig, ax, 'figure_leave_event')
    assert tip.selection is None
    emit(fig, ax, 'button_press_event', button=1)
    emit(fig, ax, 'button_release_event', button=1)
    assert len(tip.pinned) == 1
    tip.disconnect()
    tip.disconnect()
    emit(fig, ax, 'button_press_event', button=1)
    emit(fig, ax, 'button_release_event', button=1)
    assert len(tip.pinned) == 1
    emit(fig, ax, 'motion_notify_event', (0, 0))
    assert tip.selection is None
    tip.connect(fig)
    emit(fig, ax, 'button_press_event', button=1)
    emit(fig, ax, 'button_release_event', button=1)
    assert not tip.pinned
    tip.remove()
    emit(fig, ax, 'motion_notify_event')
    assert tip.selection is None
    assert not ax.texts


def test_connect_multiple_figures_and_preserve_other_callbacks():
    fig1, ax1 = plt.subplots()
    fig2, ax2 = plt.subplots()
    tip = DataTip().connect(fig1).connect(fig2)
    received = []
    fig1.canvas.mpl_connect('motion_notify_event', lambda event: received.append(event))
    for fig, ax in [(fig1, ax1), (fig2, ax2)]:
        line, = ax.plot([0, 1, 2], [0, 1, 0])
        fig.canvas.draw()
        emit(fig, ax, 'motion_notify_event')
        assert tip.selection.artist is line
    tip.disconnect()
    for fig, ax in [(fig1, ax1), (fig2, ax2)]:
        emit(fig, ax, 'motion_notify_event')
        assert tip.selection is None
    assert len(received) == 2
    tip.remove()
    plt.close(fig1)
    plt.close(fig2)


def swipe_pin(fig, tip, dx, dy=0, which=0):
    fig.canvas.draw()
    annotation = tip._pinned[which][1]
    start = annotation.xycoords(fig.canvas.get_renderer()).transform((0, 0))
    end = start + (dx, dy)
    for name, xy in [('button_press_event', start), ('motion_notify_event', end),
                     ('button_release_event', end)]:
        fig.canvas.callbacks.process(name, MouseEvent(name, fig.canvas, *xy, button=1))


def test_hover_option_and_click_when_disabled(axes):
    fig, ax = axes
    ax.plot([0, 1, 2], [0, 1, 0])
    fig.canvas.draw()
    tip = DataTip(hover=False).connect(fig)
    emit(fig, ax, 'motion_notify_event')
    assert tip.selection is None
    emit(fig, ax, 'button_press_event', button=1)
    emit(fig, ax, 'button_release_event', button=1)
    assert len(tip.pinned) == 1
    tip.hover = True
    emit(fig, ax, 'motion_notify_event', (0, 0))
    assert tip.selection.index == (0,)
    tip.hover = False
    emit(fig, ax, 'motion_notify_event', (0, 0))
    assert tip.selection is None
    assert not tip._annotations[ax].get_visible()


@pytest.mark.parametrize('kind', ['line', 'image', 'mesh', 'gouraud', 'surface', 'line3d'])
def test_swipe_previous_next_and_limits(kind):
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d' if kind in ('surface', 'line3d') else None)
    tip = DataTip(hover=False, swipe=True).connect(fig)
    if kind == 'line':
        ax.plot([2, 1, 0], [0, 1, 0])  # xの大小ではなく元の配列順
    elif kind == 'line3d':
        ax.plot([0, 1, 2], [0, 1, 2], [0, 1, 2])
    elif kind == 'image':
        ax.imshow(np.arange(9).reshape(3, 3), origin='upper', extent=(-.5, 2.5, 2.5, -.5))
    elif kind == 'mesh':
        ax.pcolormesh(np.arange(4)-.5, np.arange(4)-.5, np.arange(9).reshape(3, 3))
    elif kind == 'gouraud':
        ax.pcolormesh(np.arange(3), np.arange(3), np.arange(9).reshape(3, 3), shading='gouraud')
    else:
        x, y = np.meshgrid(np.arange(3.), np.arange(3.))
        tip.add_mesh(ax.plot_surface(x, y, x+y), x, y, x+y)
    fig.canvas.draw()
    point = (1, 1)
    if kind in ('surface', 'line3d'):
        point = proj3d.proj_transform(1, 1, 2 if kind == 'surface' else 1, ax.get_proj())[:2]
    click(fig, ax, tip, point)
    original_index = tip.pinned[0].index
    # チップ位置はスワイプ後も保持。
    tip._pinned[0][1].set_position((-12, -12))
    tip._pinned[0][1].set_ha('right')
    tip._pinned[0][1].set_va('top')
    swipe_pin(fig, tip, 30)
    assert tip.pinned[0].index == (*original_index[:-1], 2)
    assert tip._pinned[0][1].get_position() == (-12, -12)
    assert tip.pinned[0].values['x'] == (0 if kind == 'line' else 2)
    if kind in ('image', 'mesh', 'gouraud'):
        assert tip.pinned[0].values['value'] == 5
    if kind == 'surface':
        assert tip.pinned[0].values['z'] == 3
    swipe_pin(fig, tip, 40)  # 端では停止し、次の行へ折り返さない。
    assert tip.pinned[0].index[-1] == 2
    swipe_pin(fig, tip, -30)
    assert tip.pinned[0].index == original_index
    swipe_pin(fig, tip, -30)
    assert tip.pinned[0].index[-1] == 0
    swipe_pin(fig, tip, -30)
    assert tip.pinned[0].index[-1] == 0
    plt.close(fig)


def test_swipe_threshold_duplicate_and_disable(axes):
    fig, ax = axes
    ax.plot([0, 1, 2], [0, 1, 0])
    tip = DataTip(swipe=True).connect(fig)
    click(fig, ax, tip, (1, 1))
    swipe_pin(fig, tip, 10)  # 小さい動きは移動にも削除にもならない。
    assert tip.pinned[0].index == (1,)
    swipe_pin(fig, tip, 25, 40)  # 縦方向主体の動きは無視。
    assert tip.pinned[0].index == (1,)
    click(fig, ax, tip, (2, 0))
    swipe_pin(fig, tip, 30)
    assert len(tip.pinned) == 1
    assert tip.pinned[0].index == (2,)
    tip.swipe = False
    click(fig, ax, tip, (2, 0))  # 無効時は従来のクリック削除。
    assert not tip.pinned


@pytest.mark.parametrize('kind', ['line', 'image'])
def test_swipe_missing_sample_keeps_current(axes, kind):
    fig, ax = axes
    if kind == 'line':
        ax.plot([0, 1, 2], [0, 1, np.nan])
    else:
        ax.imshow(np.ma.array([[1, 2, 3]], mask=[[0, 0, 1]]))
    tip = DataTip(swipe=True).connect(fig)
    click(fig, ax, tip, (1, 1 if kind == 'line' else 0))
    previous = tip.pinned[0]
    swipe_pin(fig, tip, 30)
    assert tip.pinned[0] is previous
