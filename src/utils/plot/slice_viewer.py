"""2・3次元配列の断面をスライダーで選択するライン・ヒートマップ。"""

import operator
from functools import partial
from types import MappingProxyType

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.widgets import Slider
from mpl_toolkits.axes_grid1 import make_axes_locatable


class _CoordinateSlider(Slider):
    def __init__(self, *args, coordinates, **kwargs):
        self.coordinates = coordinates
        super().__init__(*args, **kwargs)

    def _format(self, value):
        index = min(max(int(value), 0), len(self.coordinates) - 1)
        return f'{self.coordinates[index]:g}'


class SliceViewer:
    """Display slices of real 2-D or 3-D data with an integer index slider.

    Remaining dimensions keep their order: the first is vertical, the second
    horizontal. ``coords`` supplies one finite, strictly monotonic coordinate
    array per dimension (None means sample indices). 2-D input produces a line.
    Keep this object alive while using the slider. ``plot_kwargs`` are forwarded
    to ``Axes.plot`` (2-D), ``Axes.imshow`` (3-D without coords), or
    ``Axes.pcolormesh`` (3-D with coords). Color limits and line y
    limits default to the whole array and remain fixed when changing slices.
    The input array is not copied. ``image`` or ``line`` is None when unused.
    ``slider_position`` selects bottom/top (horizontal) or left/right (vertical).
    ``line_axis`` retains one dimension as a line and creates sliders for all
    others; ``indices`` supplies their initial positions. ``axis_labels`` names
    dimensions in data order. ``axis`` and ``index`` cannot be combined with
    ``line_axis``. With a single explicit ``slider_ax``, only orientation is
    selected; its position is left unchanged.
    """

    def __init__(self, data, *, axis=None, index=None, line_axis=None, indices=None,
                 coords=None, axis_labels=None, ax=None, slider_ax=None,
                 slider_label=None, slider_position='bottom', **plot_kwargs):
        if slider_position not in ('bottom', 'top', 'left', 'right'):
            raise ValueError('slider_position must be bottom, top, left, or right')
        self.slider_position = slider_position
        vertical = slider_position in ('left', 'right')
        data = np.ma.asarray(data)
        if data.ndim not in (2, 3) or any(size == 0 for size in data.shape):
            raise ValueError('data must be a non-empty 2-D or 3-D array')
        if data.dtype.kind not in 'buif':
            raise TypeError('data must contain real numeric values')
        self.data = data
        if line_axis is not None:
            if axis is not None or index is not None:
                raise ValueError('line_axis cannot be combined with axis or index; use indices')
            self.line_axis = self._normalize_axis(line_axis)
            self.axis = None
            controlled = tuple(i for i in range(data.ndim) if i != self.line_axis)
        else:
            if indices is not None:
                raise ValueError('indices requires line_axis')
            self.axis = self._normalize_axis(0 if axis is None else axis)
            controlled = (self.axis,)
            self.line_axis = 1 - self.axis if data.ndim == 2 else None
        self._indices = {i: 0 for i in controlled}
        if line_axis is None:
            self._indices[self.axis] = self._validate_index(0 if index is None else index, self.axis)
        elif indices is not None:
            seen = set()
            for i, value in indices.items():
                i = self._normalize_axis(i)
                if i not in self._indices or i in seen:
                    raise ValueError('indices must uniquely identify slider axes')
                seen.add(i)
                self._indices[i] = self._validate_index(value, i)
        if axis_labels is None:
            self.axis_labels = tuple(f'axis {i}' for i in range(data.ndim))
        else:
            if isinstance(axis_labels, str):
                raise ValueError('axis_labels must contain one string per dimension')
            self.axis_labels = tuple(axis_labels)
            if len(self.axis_labels) != data.ndim or not all(isinstance(v, str) for v in self.axis_labels):
                raise ValueError('axis_labels must contain one string per dimension')
        if len(controlled) > 1 and (slider_ax is not None or slider_label is not None):
            raise ValueError('multiple sliders use automatic axes and axis_labels, not slider_ax or slider_label')
        self._mesh = self.line_axis is None and coords is not None
        self.coords = self._validate_coords(coords)
        remaining = [i for i in range(data.ndim) if i not in controlled]
        if self._mesh:
            for name in ('extent', 'origin', 'interpolation', 'shading'):
                if name in plot_kwargs:
                    raise ValueError(f'{name} cannot be used with coords; cell boundaries are derived from centers')
        if slider_ax is not None and (ax is None or slider_ax.figure is not ax.figure
                                      or slider_ax is ax):
            raise ValueError('slider_ax must be a separate Axes in the same figure as ax')

        # Let a caller-supplied norm control its own range.
        if self.line_axis is None and plot_kwargs.get('norm') is None:
            valid = np.ma.masked_invalid(data)
            if valid.count():
                plot_kwargs.setdefault('vmin', valid.min())
                plot_kwargs.setdefault('vmax', valid.max())
        if self.line_axis is None and not self._mesh:
            plot_kwargs.setdefault('origin', 'lower')
            plot_kwargs.setdefault('aspect', 'auto')
        if ax is None:
            _, ax = plt.subplots()
        self.ax = ax
        self.figure = ax.figure
        self.image = None
        self.line = None
        if self._mesh:
            y, x = (self.coords[i] for i in remaining)
            aspect = plot_kwargs.pop('aspect', 'auto')
            self.image = ax.pcolormesh(self._edges(x), self._edges(y),
                                      self._slice(), shading='flat', **plot_kwargs)
            ax.set_aspect(aspect)
        elif self.line_axis is None:
            self.image = ax.imshow(self._slice(), **plot_kwargs)
        else:
            self.line, = ax.plot(self.coords[remaining[0]], self._slice(), **plot_kwargs)
            valid = np.ma.masked_invalid(data)
            if valid.count():
                ax.update_datalim([(self.coords[remaining[0]][0], valid.min()),
                                   (self.coords[remaining[0]][-1], valid.max())])
                ax.autoscale_view(scalex=False)
        if axis_labels is not None:
            ax.set_xlabel(self.axis_labels[remaining[-1]])
            if self.line_axis is None:
                ax.set_ylabel(self.axis_labels[remaining[0]])
        self.sliders = {}
        self.slider_axes = {}
        self._callback_ids = {}
        divider = make_axes_locatable(ax) if slider_ax is None else None
        for number, i in enumerate(controlled):
            if divider is not None:
                pad = (0.8 if vertical else 0.6) if number == 0 else (0.45 if vertical else 0.35)
                slider_axes = divider.append_axes(slider_position, size=0.2, pad=pad)
            else:
                slider_axes = slider_ax
            self.slider_axes[i] = slider_axes
            size = data.shape[i]
            slider = _CoordinateSlider(
                slider_axes, slider_label if slider_label is not None else self.axis_labels[i],
                0, max(1, size - 1), valinit=self._indices[i],
                valstep=1, coordinates=self.coords[i],
                orientation='vertical' if vertical else 'horizontal')
            self.sliders[i] = slider
            if vertical:
                slider.label.set(position=(1.3, 1), rotation=90,
                                 horizontalalignment='left', verticalalignment='top')
                slider.valtext.set(position=(1.3, 0), rotation=90,
                                   horizontalalignment='left', verticalalignment='bottom')
            else:
                slider.label.set(position=(0, 1.3), horizontalalignment='left')
                slider.valtext.set(position=(1, 1.3), horizontalalignment='right')
            if size == 1:
                slider.set_active(False)
            self._callback_ids[i] = slider.on_changed(partial(self._update, axis=i))
        self.slider = self.sliders[controlled[0]] if len(controlled) == 1 else None
        self.slider_ax = self.slider_axes[controlled[0]] if len(controlled) == 1 else None
        self._close_id = self.figure.canvas.mpl_connect('close_event', self.disconnect)

    def _normalize_axis(self, axis):
        axis = operator.index(axis)
        if not -self.data.ndim <= axis < self.data.ndim:
            raise ValueError(f'axis must be between {-self.data.ndim} and {self.data.ndim - 1}')
        return axis % self.data.ndim

    def _validate_coords(self, coords):
        if coords is None:
            coords = (None,) * self.data.ndim
        else:
            coords = tuple(coords)
        if len(coords) != self.data.ndim:
            raise ValueError('coords must contain one array or None per dimension')
        result = []
        for size, values in zip(self.data.shape, coords):
            if values is None:
                values = np.arange(size, dtype=float)
            values = np.ma.asarray(values)
            if values.ndim != 1 or len(values) != size:
                raise ValueError('each coordinate array must match its dimension length')
            if values.dtype.kind not in 'buif' or np.ma.getmaskarray(values).any():
                raise ValueError('coordinates must be finite real numbers without masks')
            values = np.array(values, dtype=float, copy=True)
            if not np.isfinite(values).all():
                raise ValueError('coordinates must be finite')
            steps = np.diff(values)
            if size > 1 and not (np.all(steps > 0) or np.all(steps < 0)):
                raise ValueError('coordinates must be strictly increasing or decreasing')
            values.setflags(write=False)
            result.append(values)
        return tuple(result)

    @staticmethod
    def _edges(centers):
        if len(centers) == 1:
            return np.array([centers[0] - .5, centers[0] + .5])
        midpoints = centers[:-1] + np.diff(centers) / 2
        return np.concatenate(([centers[0] - (midpoints[0] - centers[0])],
                               midpoints,
                               [centers[-1] + (centers[-1] - midpoints[-1])]))

    @property
    def axes(self):
        """The plot's Matplotlib Axes, for labels, limits, scales and styling.

        This is the same object as ``ax``; the slider uses ``slider_ax``.
        """
        return self.ax

    @property
    def indices(self):
        """Read-only mapping of slider axis numbers to current indices."""
        return MappingProxyType(self._indices)

    @property
    def index(self):
        """Current index for a single slider; use indices for multiple sliders."""
        if len(self._indices) != 1:
            raise ValueError('use indices when there are multiple sliders')
        return next(iter(self._indices.values()))

    def _validate_index(self, index, axis):
        index = operator.index(index)
        if not 0 <= index < self.data.shape[axis]:
            raise ValueError('index is outside the selected axis')
        return index

    def _slice(self):
        key = [slice(None)] * self.data.ndim
        for axis, index in self._indices.items():
            key[axis] = index
        return self.data[tuple(key)]

    def set_index(self, index, *, axis=None):
        """Select a slice; axis is required when there are multiple sliders."""
        if axis is None:
            if len(self.sliders) != 1:
                raise ValueError('axis is required when there are multiple sliders')
            axis = next(iter(self.sliders))
        else:
            axis = self._normalize_axis(axis)
        if axis not in self.sliders:
            raise ValueError('axis must identify a slider axis')
        self.sliders[axis].set_val(self._validate_index(index, axis))

    def _update(self, value, *, axis):
        self._indices[axis] = self._validate_index(int(value), axis)
        if self._mesh:
            self.image.set_array(self._slice())
        elif self.image is not None:
            self.image.set_data(self._slice())
        else:
            self.line.set_ydata(self._slice())
        self.figure.canvas.draw_idle()

    def disconnect(self, event=None):
        """Disconnect all sliders and close callbacks; leave the plot visible."""
        for axis, slider in self.sliders.items():
            slider.disconnect(self._callback_ids[axis])
            slider.disconnect_events()
        self.figure.canvas.mpl_disconnect(self._close_id)
