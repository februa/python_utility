import numpy as np
import pytest

matplotlib = pytest.importorskip('matplotlib')
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent

from utils.plot import SliceViewer


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.mark.parametrize('axis', [0, 1, 2, -1, -2, -3])
def test_slice_orientation_and_fixed_colors(axis):
    data = np.arange(60).reshape(3, 4, 5)
    viewer = SliceViewer(data, axis=axis, index=1)
    np.testing.assert_array_equal(viewer.image.get_array(), np.take(data, 1, axis=axis))
    viewer.set_index(2)
    np.testing.assert_array_equal(viewer.image.get_array(), np.take(data, 2, axis=axis))
    assert viewer.index == viewer.slider.val == 2
    assert viewer.image.get_clim() == (0, 59)
    assert len(viewer.ax.images) == 1
    viewer.figure.canvas.draw()


def test_mouse_slider_and_disconnect():
    viewer = SliceViewer(np.arange(60).reshape(3, 4, 5))
    viewer.figure.canvas.draw()
    x, y = viewer.slider_ax.transData.transform((2, .5))
    for name in ('button_press_event', 'button_release_event'):
        event = MouseEvent(name, viewer.figure.canvas, x, y, button=1)
        viewer.figure.canvas.callbacks.process(name, event)
    assert viewer.index == 2
    np.testing.assert_array_equal(viewer.image.get_array(), viewer.data[2])
    viewer.disconnect()
    viewer.disconnect()
    viewer.slider.set_val(0)
    assert viewer.index == 2


def test_existing_axes_mask_and_colorbar():
    fig, (ax, slider_ax) = plt.subplots(2)
    data = np.ma.array(np.arange(24.).reshape(2, 3, 4))
    data[0, 0, 0] = np.ma.masked
    data[1, 0, 0] = np.nan
    viewer = SliceViewer(data, ax=ax, slider_ax=slider_ax, vmin=-10, vmax=30)
    colorbar = fig.colorbar(viewer.image, ax=ax)
    assert viewer.image.get_array().mask[0, 0]
    viewer.set_index(1)
    assert viewer.image.get_array().mask[0, 0]
    assert viewer.image.get_clim() == (-10, 30)
    assert colorbar.mappable is viewer.image
    fig.canvas.draw()


def test_single_slice_and_invalid_index():
    viewer = SliceViewer(np.ones((1, 2, 3)))
    assert not viewer.slider.active
    viewer.set_index(0)
    for value in (-1, 1):
        with pytest.raises(ValueError):
            viewer.set_index(value)
    with pytest.raises(TypeError):
        viewer.set_index(.5)
    assert viewer.index == 0


@pytest.mark.parametrize('data, kwargs, error', [
    (np.zeros((3,)), {}, ValueError),
    (np.zeros((0, 2, 3)), {}, ValueError),
    (np.zeros((2, 3, 4), dtype=complex), {}, TypeError),
    (np.zeros((2, 3, 4)), {'axis': 3}, ValueError),
    (np.zeros((2, 3, 4)), {'index': 2}, ValueError),
])
def test_invalid_input(data, kwargs, error):
    with pytest.raises(error):
        SliceViewer(data, **kwargs)
    assert not plt.get_fignums()


@pytest.mark.parametrize('axis', [0, 1, -1, -2])
def test_line_slices_and_fixed_limits(axis):
    data = np.arange(12.).reshape(3, 4)
    viewer = SliceViewer(data, axis=axis, index=1, color='red', marker='o')
    assert viewer.image is None
    assert viewer.line.get_color() == 'red'
    np.testing.assert_array_equal(viewer.line.get_ydata(), np.take(data, 1, axis=axis))
    np.testing.assert_array_equal(viewer.line.get_xdata(), np.arange(data.shape[1-axis % 2]))
    limits = viewer.ax.get_ylim()
    assert limits[0] <= data.min() and limits[1] >= data.max()
    viewer.slider.set_val(2)
    assert viewer.index == 2
    np.testing.assert_array_equal(viewer.line.get_ydata(), np.take(data, 2, axis=axis))
    assert viewer.ax.get_ylim() == limits
    assert len(viewer.ax.lines) == 1
    viewer.figure.canvas.draw()


def test_line_mask_nonfinite_and_existing_limits():
    data = np.ma.array([[1., 2., 3.], [np.nan, 10., np.inf]],
                       mask=[[False, True, False], [False, False, False]])
    fig, ax = plt.subplots()
    ax.set_ylim(-20, 20)
    viewer = SliceViewer(data, ax=ax)
    assert viewer.line.get_ydata().mask[1]
    viewer.set_index(1)
    assert np.isnan(viewer.line.get_ydata()[0])
    assert viewer.ax.get_ylim() == (-20, 20)
    fig.canvas.draw()


@pytest.mark.parametrize('data', [np.ones((1, 3)), np.full((1, 3), np.nan)])
def test_single_line(data):
    viewer = SliceViewer(data)
    assert not viewer.slider.active
    viewer.set_index(0)
    viewer.figure.canvas.draw()


@pytest.mark.parametrize('axis', [0, 1, -1, -2])
def test_line_coordinates(axis):
    data = np.arange(6).reshape(2, 3)
    coords = ([.1, .7], [100, 300, 900])
    viewer = SliceViewer(data, coords=coords, axis=axis)
    np.testing.assert_array_equal(viewer.line.get_xdata(), coords[1-axis % 2])
    viewer.set_index(1)
    assert viewer.slider.valtext.get_text() == f'{coords[axis % 2][1]:g}'
    np.testing.assert_array_equal(viewer.line.get_ydata(), np.take(data, 1, axis=axis))
    assert viewer.axes is viewer.ax
    viewer.figure.canvas.draw()


@pytest.mark.parametrize('axis', [0, 1, 2, -1])
def test_mesh_coordinates_update_and_colorbar(axis):
    data = np.arange(12).reshape(2, 3, 2)
    coords = ([.1, .7], [100, 300, 900], [20, -20])
    edges = ([-.2, .4, 1.], [0, 200, 600, 1200], [40, 0, -40])
    viewer = SliceViewer(data, coords=coords, axis=axis)
    remaining = [i for i in range(3) if i != axis % 3]
    grid = viewer.image.get_coordinates()
    np.testing.assert_allclose(grid[0, :, 0], edges[remaining[1]])
    np.testing.assert_allclose(grid[:, 0, 1], edges[remaining[0]])
    colorbar = viewer.figure.colorbar(viewer.image, ax=viewer.axes)
    viewer.axes.set(title='Slice', xlim=(-50, 1000))
    viewer.set_index(1)
    np.testing.assert_array_equal(viewer.image.get_array(), np.take(data, 1, axis=axis))
    assert viewer.image.get_clim() == (0, 11)
    assert viewer.axes.get_xlim() == (-50, 1000)
    assert colorbar.mappable is viewer.image
    viewer.figure.canvas.draw()


def test_partial_coordinates_singleton_and_mask():
    data = np.ma.array(np.ones((2, 1, 3)))
    data[1, 0, 1] = np.ma.masked
    viewer = SliceViewer(data, coords=(None, [10], None))
    np.testing.assert_allclose(viewer.image.get_coordinates()[:, 0, 1], [9.5, 10.5])
    np.testing.assert_allclose(viewer.image.get_coordinates()[0, :, 0], [-.5, .5, 1.5, 2.5])
    viewer.set_index(1)
    assert viewer.image.get_array().mask[0, 1]
    assert viewer.slider.valtext.get_text() == '1'
    viewer.figure.canvas.draw()


@pytest.mark.parametrize('coords', [
    ([0, 1],), ([0], None), ([0, np.nan], None),
    ([0, 0], None), (None, [0, 2, 1]), ([[0, 1]], None),
    ([0, 1j], None), (np.ma.array([0, 1], mask=[0, 1]), None),
])
def test_invalid_coordinates(coords):
    with pytest.raises(ValueError):
        SliceViewer(np.ones((2, 3)), coords=coords)
    assert not plt.get_fignums()


@pytest.mark.parametrize('kwargs', [{'extent': (0, 1, 0, 1)}, {'origin': 'lower'},
                                   {'interpolation': 'nearest'}, {'shading': 'auto'}])
def test_mesh_rejects_conflicting_options(kwargs):
    with pytest.raises(ValueError):
        SliceViewer(np.ones((2, 3, 4)), coords=(None, None, None), **kwargs)
    assert not plt.get_fignums()


@pytest.mark.parametrize('position', ['bottom', 'top', 'left', 'right'])
@pytest.mark.parametrize('shape', [(3, 4), (3, 4, 5)])
def test_slider_positions_and_mouse(position, shape):
    viewer = SliceViewer(np.arange(np.prod(shape)).reshape(shape),
                         slider_position=position, coords=([.1, .4, .9],) + (None,) * (len(shape)-1))
    viewer.axes.set(xlabel='X', ylabel='Y', title='Slice')
    viewer.figure.canvas.draw()
    plot = viewer.axes.get_position()
    slider = viewer.slider_ax.get_position()
    if position == 'bottom':
        assert slider.y1 < plot.y0
    elif position == 'top':
        assert slider.y0 > plot.y1
    elif position == 'left':
        assert slider.x1 < plot.x0
    else:
        assert slider.x0 > plot.x1
    vertical = position in ('left', 'right')
    assert viewer.slider.orientation == ('vertical' if vertical else 'horizontal')
    xy = (.5, 2) if vertical else (2, .5)
    x, y = viewer.slider_ax.transData.transform(xy)
    for name in ('button_press_event', 'button_release_event'):
        viewer.figure.canvas.callbacks.process(
            name, MouseEvent(name, viewer.figure.canvas, x, y, button=1))
    assert viewer.index == 2
    assert viewer.slider.valtext.get_text() == '0.9'
    actual = viewer.line.get_ydata() if len(shape) == 2 else viewer.image.get_array()
    np.testing.assert_array_equal(actual, viewer.data[2])


def test_explicit_slider_axes_keeps_position():
    fig = plt.figure()
    ax = fig.add_axes([.1, .1, .6, .7])
    slider_ax = fig.add_axes([.8, .2, .03, .5])
    before = slider_ax.get_position().bounds
    viewer = SliceViewer(np.ones((2, 3)), ax=ax, slider_ax=slider_ax, slider_position='right')
    fig.canvas.draw()
    assert slider_ax.get_position().bounds == before
    assert viewer.slider.orientation == 'vertical'


def test_invalid_slider_position():
    with pytest.raises(ValueError, match='slider_position'):
        SliceViewer(np.ones((2, 3)), slider_position='center')
    assert not plt.get_fignums()


@pytest.mark.parametrize('line_axis', [0, 1, 2, -1, -2, -3])
def test_volume_line_all_axes(line_axis):
    data = np.arange(60).reshape(3, 4, 5)
    coords = ([-30, 0, 30], [-10, 0, 10, 20], [100, 200, 400, 800, 1600])
    kept = line_axis % 3
    controlled = [i for i in range(3) if i != kept]
    viewer = SliceViewer(data, line_axis=line_axis, indices={i: 1 for i in controlled},
                         coords=coords, axis_labels=('Azimuth', 'Elevation', 'Frequency'))
    assert viewer.image is None
    assert viewer.slider is viewer.slider_ax is None
    assert set(viewer.sliders) == set(controlled)
    np.testing.assert_array_equal(viewer.line.get_xdata(), coords[kept])
    key = [1, 1, 1]
    key[kept] = slice(None)
    np.testing.assert_array_equal(viewer.line.get_ydata(), data[tuple(key)])
    limits = viewer.axes.get_ylim()
    for axis in controlled:
        viewer.set_index(2, axis=axis)
        key[axis] = 2
        np.testing.assert_array_equal(viewer.line.get_ydata(), data[tuple(key)])
        assert viewer.sliders[axis].valtext.get_text() == f'{coords[axis][2]:g}'
    assert viewer.axes.get_ylim() == limits
    assert viewer.indices == {i: 2 for i in controlled}
    with pytest.raises(TypeError):
        viewer.indices[controlled[0]] = 0
    with pytest.raises(ValueError):
        viewer.set_index(0)
    with pytest.raises(ValueError):
        viewer.set_index(0, axis=kept)
    viewer.disconnect()
    for axis in controlled:
        viewer.sliders[axis].set_val(0)
    assert viewer.indices == {i: 2 for i in controlled}


@pytest.mark.parametrize('position', ['bottom', 'top', 'left', 'right'])
def test_two_sliders_mouse_and_layout(position):
    data = np.arange(60).reshape(5, 3, 4)
    viewer = SliceViewer(data, line_axis=0, slider_position=position)
    viewer.figure.canvas.draw()
    first, second = [ax.get_window_extent() for ax in viewer.slider_axes.values()]
    assert not first.overlaps(second)
    vertical = position in ('left', 'right')
    for axis, slider_ax in viewer.slider_axes.items():
        x, y = slider_ax.transData.transform((.5, 2) if vertical else (2, .5))
        for name in ('button_press_event', 'button_release_event'):
            viewer.figure.canvas.callbacks.process(
                name, MouseEvent(name, viewer.figure.canvas, x, y, button=1))
        assert viewer.indices[axis] == 2
    np.testing.assert_array_equal(viewer.line.get_ydata(), data[:, 2, 2])


def test_volume_line_singleton_mask_and_negative_indices_axis():
    data = np.ma.array(np.arange(12.).reshape(4, 1, 3))
    data[2, 0, 2] = np.ma.masked
    viewer = SliceViewer(data, line_axis=0, indices={-1: 2})
    assert not viewer.sliders[1].active
    assert viewer.sliders[2].active
    assert viewer.line.get_ydata().mask[2]
    viewer.set_index(1, axis=-1)
    np.testing.assert_array_equal(viewer.line.get_ydata(), data[:, 0, 1])


@pytest.mark.parametrize('kwargs', [
    {'line_axis': 0, 'axis': 0}, {'line_axis': 0, 'index': 0},
    {'indices': {1: 0}}, {'line_axis': 3},
    {'line_axis': 0, 'indices': {0: 0}},
    {'line_axis': 0, 'indices': {1: 10}},
    {'line_axis': 0, 'indices': {2: 0, -1: 0}},
    {'line_axis': 0, 'slider_label': 'Ambiguous'},
    {'axis_labels': ('a',)}, {'axis_labels': 'abc'},
])
def test_invalid_volume_line_options(kwargs):
    with pytest.raises(ValueError):
        SliceViewer(np.ones((2, 3, 4)), **kwargs)
    assert not plt.get_fignums()
