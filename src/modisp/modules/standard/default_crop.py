"""Default crop: DefaultCropOrigin / DefaultCropSize, with the DNG SDK's DefaultScale resample."""

import torch
from torch import Tensor
from typing import List, Optional, Tuple, Union
import numpy as np

from ...core.base import Stage
from ...crops.geometry import Geometry
from ...crops.planner import Rect, crop_plans
from ...metadata.batch import Metadata


class DefaultCrop(Stage):
    """Crops to the DNG default crop area.

    Required metadata:
        - default_crop_origin: (x, y) origin of the crop region
        - default_crop_size: (width, height) size of the crop region

    Input (N, C, H, W); output (N, C, crop_H, crop_W). Images with different crop sizes in a batch
    are zero-padded to the largest crop; the true sizes go to the geometry record.
    """
    needs_position = True
    out_space = "same"

    required_metadata = ['default_crop_origin', 'default_crop_size']
    optional_metadata = ['cfa_layout', 'default_scale', 'original_height', 'original_width']

    def __init__(self, trainable: bool = False, **kwargs):
        """This module has no trainable parameters."""
        super().__init__(trainable, **kwargs)

    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Cache ``_crop_origins`` [(x, y)] and ``_crop_sizes`` [(w, h)] in metadata."""
        self._check_not_empty(metadata, image_shape)
        if '_crop_origins' in metadata:
            return

        N = image_shape[0]
        both_uniform = metadata.is_uniform('default_crop_origin') and metadata.is_uniform('default_crop_size')
        extract_n = 1 if both_uniform else N

        crop_origins = self._extract_crop_params(metadata, 'default_crop_origin', extract_n)
        crop_sizes = self._extract_crop_params(metadata, 'default_crop_size', extract_n)

        metadata.add('_crop_origins', crop_origins, uniform=both_uniform)
        metadata.add('_crop_sizes', crop_sizes, uniform=both_uniform)

    def _check_not_empty(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Raise if the default crop leaves no pixels of this image.

        Only for a whole raw image. A planned crop window is smaller than the frame the default crop
        is given in, and the planner has already checked that the crop lies inside it.
        """
        if '_crop_plans' in metadata:
            return
        H, W = image_shape[-2:]
        n = image_shape[0]
        for o, s in zip(self._extract_crop_params(metadata, 'default_crop_origin', n),
                        self._extract_crop_params(metadata, 'default_crop_size', n)):
            if o is None or s is None or s[0] <= 0 or s[1] <= 0:
                continue
            if min(s[0], W - o[0]) <= 0 or min(s[1], H - o[1]) <= 0:
                raise ValueError(f"the default crop (origin {o}, size {s}) leaves no pixels of this {H}x{W} "
                                 "image; pass the whole raw image and use crop= for crops")

    def _crop_geometry(self, metadata: Metadata, i: int, ctx) -> Tuple:
        """Image i's render geometry: (resample params or None, (top, left), (H, W))."""
        shared = ctx.shared.setdefault('default_crop', {})
        if 'staggered' not in shared:
            n = metadata.batch_size
            shared['staggered'] = self._staggered_render_params(metadata, n)
            shared['origins'] = self._extract_crop_params(metadata, 'default_crop_origin', n)
            shared['sizes'] = self._extract_crop_params(metadata, 'default_crop_size', n)
        H, W = ctx.stage3_hw or (ctx.full_height * ctx.scale[0], ctx.full_width * ctx.scale[1])
        p = shared['staggered'][i] if shared['staggered'] is not None else None
        if p is not None:
            return p, (p['t'], p['l']), (p['out_h'], p['out_w'])
        origin, size = shared['origins'][i], shared['sizes'][i]
        if origin is None or size is None or size[0] <= 0 or size[1] <= 0:
            return None, (0, 0), (H, W)
        ox, oy = max(0, min(origin[0], W - 1)), max(0, min(origin[1], H - 1))
        return None, (oy, ox), (min(size[1], H - oy), min(size[0], W - ox))

    def render_hw(self, metadata: Metadata, i: int, ctx) -> Tuple[int, int]:
        """(H, W) of image i after this module."""
        return self._crop_geometry(metadata, i, ctx)[2]

    def render_rect(self, rect: Rect, metadata: Metadata, i: int, ctx) -> Rect:
        """A stage-3 rectangle in this module's output coordinates."""
        p, (oy, ox), (H, W) = self._crop_geometry(metadata, i, ctx)
        if p is None or (p['w'], p['h']) == (p['out_w'], p['out_h']):
            return rect.shifted(-oy, -ox)
        # Resampled: the output pixels whose centers fall inside the rectangle.
        sy, sx = p['out_h'] / p['h'], p['out_w'] / p['w']
        top = int(np.floor((rect.top - oy) * sy))
        left = int(np.floor((rect.left - ox) * sx))
        out = Rect(top, left, int(np.ceil((rect.bottom - oy) * sy)) - top,
                   int(np.ceil((rect.right - ox) * sx)) - left).clipped(H, W)
        if out.height <= 0 or out.width <= 0:
            raise ValueError(f"Crop {tuple(rect)} (stage 3) lies outside the default crop of this "
                             "resampled render: it holds no output pixel")
        return out

    def input_rect(self, rect: Rect, metadata: Metadata, i: int, ctx) -> Rect:
        p, (oy, ox), _ = self._crop_geometry(metadata, i, ctx)
        if p is None or (p['w'], p['h']) == (p['out_w'], p['out_h']):
            return rect.shifted(oy, ox)
        # Source rows/columns read by the two bicubic passes (_sdk_resample).
        H, W = ctx.stage3_hw or (ctx.full_height * ctx.scale[0], ctx.full_width * ctx.scale[1])
        rc = self._resample_coords(p['t'], p['h'], p['out_h'])[rect.top:rect.bottom]
        cc = self._resample_coords(p['l'], p['w'], p['out_w'])[rect.left:rect.right]
        _, rad_v = self._resample_weights16(p['out_h'] / p['h'])
        _, rad_h = self._resample_weights16(p['out_w'] / p['w'])
        top = max(0, int((rc >> 7).min()) + 1 - rad_v)
        bottom = min(H, int((rc >> 7).max()) + 1 + rad_v)
        left = max(0, int((cc >> 7).min()) + 1 - rad_h)
        right = min(W, int((cc >> 7).max()) + 1 + rad_h)
        ctx.resample = dict(p, full_h=H, full_w=W, dst=tuple(rect))
        return Rect(top, left, bottom - top, right - left)

    def _forward_crops(self, x: Tensor, metadata: Metadata, plans: List) -> Tensor:
        """List 3 already cut each image to what this stage needs; only resampling is left."""
        if not any(p.resample is not None for p in plans):
            return x
        N = x.shape[0]
        outs = [self._sdk_resample(x[i, :, :p.stage3.height, :p.stage3.width], p.resample, p.stage3)
                if p.resample is not None else x[i, :, :p.stage3.height, :p.stage3.width]
                for i, p in enumerate(plans)]
        sizes = [(o.shape[-2], o.shape[-1]) for o in outs]
        self._record_output_sizes(metadata, sizes, uniform=len(set(sizes)) == 1)
        if len(set(sizes)) == 1:
            return torch.stack(outs)
        batch = x.new_zeros((N, x.shape[1], max(h for h, _ in sizes), max(w for _, w in sizes)))
        for i, o in enumerate(outs):
            batch[i, :, :o.shape[-2], :o.shape[-1]] = o
        return batch

    def _forward(self, x: Tensor, metadata: Metadata) -> Tensor:
        """Crop a (N, C, H, W) batch to each image's default crop area."""
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype

        plans = crop_plans(metadata)
        if plans is not None:
            return self._forward_crops(x, metadata, plans)

        # Staggered CFA: demosaic doubled a dimension and DefaultScale asks for a bicubic resize to
        # the final size. Kept separate so the square-pixel crop below is untouched.
        staggered = self._staggered_render_params(metadata, batch_size, (x.shape[2], x.shape[3]))
        if staggered is not None:
            return self._staggered_crop_resize(x, staggered, metadata)

        if '_crop_origins' in metadata:
            crop_origins = metadata.get('_crop_origins')
            crop_sizes = metadata.get('_crop_sizes')
            is_uniform = metadata.is_uniform('_crop_origins')
        else:
            crop_origins = self._extract_crop_params(metadata, 'default_crop_origin', batch_size)
            crop_sizes = self._extract_crop_params(metadata, 'default_crop_size', batch_size)
            is_uniform = False

        # Uniform: one slice for the whole batch
        if is_uniform and len(crop_origins) == 1:
            origin = crop_origins[0]
            size = crop_sizes[0]
            if origin is not None and size is not None:
                origin_x, origin_y = origin
                crop_w, crop_h = size
                if crop_w > 0 and crop_h > 0:
                    input_h, input_w = x.shape[2], x.shape[3]
                    origin_x = max(0, min(origin_x, input_w - 1))
                    origin_y = max(0, min(origin_y, input_h - 1))
                    crop_w = min(crop_w, input_w - origin_x)
                    crop_h = min(crop_h, input_h - origin_y)
                    self._record_output_sizes(
                        metadata, [(crop_h, crop_w)] * batch_size, uniform=True,
                        origins=[(origin_y, origin_x)] * batch_size
                    )
                    return x[:, :, origin_y:origin_y + crop_h, origin_x:origin_x + crop_w]
            return x

        # Per-image crops; expand a precomputed N=1 list
        if len(crop_origins) == 1 and batch_size > 1:
            crop_origins = crop_origins * batch_size
            crop_sizes = crop_sizes * batch_size

        # Per-image unpadded (H, W). An image without DefaultCropSize is not cropped.
        real_dims = self._per_image_real_dims(metadata, batch_size, x.shape[2], x.shape[3])
        input_h, input_w = x.shape[2], x.shape[3]

        def _valid_crop(i: int) -> bool:
            return (crop_origins[i] is not None and crop_sizes[i] is not None
                    and crop_sizes[i][0] > 0 and crop_sizes[i][1] > 0)

        # Output (H, W): the crop size, or the full real size if there is no valid crop.
        out_hw: List[tuple] = []
        for i in range(batch_size):
            rh = min(real_dims[i][0], input_h)
            rw = min(real_dims[i][1], input_w)
            if _valid_crop(i):
                origin_x, origin_y = crop_origins[i]
                crop_w, crop_h = crop_sizes[i]
                ox = max(0, min(origin_x, input_w - 1))
                oy = max(0, min(origin_y, input_h - 1))
                out_hw.append((min(crop_h, input_h - oy), min(crop_w, input_w - ox)))
            else:
                out_hw.append((rh, rw))

        max_crop_h = max((h for h, _ in out_hw), default=0)
        max_crop_w = max((w for _, w in out_hw), default=0)

        if max_crop_h == 0 or max_crop_w == 0:
            return x

        num_channels = x.shape[1]
        output = torch.zeros(
            (batch_size, num_channels, max_crop_h, max_crop_w),
            device=device,
            dtype=dtype
        )

        out_sizes: List[tuple] = []
        out_origins: List[Optional[tuple]] = []
        for i in range(batch_size):
            oh, ow = out_hw[i]
            if _valid_crop(i):
                origin_x, origin_y = crop_origins[i]
                oy = max(0, min(origin_y, input_h - 1))
                ox = max(0, min(origin_x, input_w - 1))
                cropped = x[i, :, oy:oy + oh, ox:ox + ow]
                out_origins.append((oy, ox))
            else:
                # No crop: the real (top-left) region
                cropped = x[i, :, :oh, :ow]
                out_origins.append(None)
            ch, cw = cropped.shape[-2], cropped.shape[-1]
            output[i, :, :ch, :cw] = cropped
            out_sizes.append((ch, cw))

        self._record_output_sizes(metadata, out_sizes, uniform=False, origins=out_origins)
        return output

    @staticmethod
    def _per_image_real_dims(
        metadata: Metadata,
        batch_size: int,
        fallback_h: int,
        fallback_w: int,
    ) -> List[Tuple[int, int]]:
        """Per-image unpadded (H, W) from original_height/width, else the padded tensor size."""
        geom = Geometry.of(metadata, batch_size)
        # TrimBounds in OpcodeList2/3 shrinks the stage-3 image.
        trimmed = geom.trimmed((51009, 51022), (fallback_h, fallback_w))
        if trimmed is not None:
            return trimmed
        return geom.original((fallback_h, fallback_w))

    @staticmethod
    def _record_output_sizes(metadata: Metadata, sizes: List[tuple], uniform: bool = False,
                             origins: Optional[List[Optional[tuple]]] = None) -> None:
        """Record per-image (H, W) after cropping, and the applied origins, in the geometry record.

        The collate-time PaddingInfo describes raw sizes, so Pipeline.forward reads these sizes
        before unpadding. Orientation transposes them for orientations 5-8.
        """
        geom = Geometry.ensure(metadata, len(sizes))
        geom.set_output_sizes(sizes)
        for g, o in zip(geom.images, origins or ()):
            if o is not None:
                g.default_crop_origin = (int(o[0]), int(o[1]))

    @staticmethod
    def _round_int(v: float) -> int:
        """Round half away from zero."""
        return int(v + 0.5) if v > 0 else int(v - 0.5)

    def _staggered_render_params(self, metadata: Metadata, batch_size: int,
                                 input_hw: Tuple[int, int] = None):
        """Per-image render geometry if the DNG SDK would resample, else None.

        Follows the DNG spec: the source rectangle is DefaultCropArea (crop origin/size times
        RawToFullScale, i.e. the stage 3 / stage 2 size ratio, rounded and slid inside the stage 3
        image); the destination is DefaultFinalWidth/Height (DefaultCropSize times DefaultScale).
        When the two sizes differ the SDK bicubic-resamples (ResampleImage). None (the common case)
        keeps the plain crop path.

        Returns one dict {l, t, w, h, out_w, out_h, img_h, img_w} per image, using that image's own
        stage-3 size so a resample never reads padding. A crop-only image has w == out_w, h == out_h.
        """
        def _first(key, default):
            try:
                v = metadata.per_image(key)
            except (KeyError, AttributeError):
                return [default] * batch_size
            return [(v[i] if i < len(v) and v[i] is not None else (v[0] if len(v) == 1 else default))
                    for i in range(batch_size)]

        layouts = _first('cfa_layout', 1)
        scales = _first('default_scale', (1.0, 1.0))
        origins = _first('default_crop_origin', None)
        sizes = _first('default_crop_size', None)
        real = self._per_image_real_dims(metadata, batch_size,
                                         *(input_hw if input_hw is not None else (0, 0)))
        # With TrimBounds the sizes are already on the stage-3 grid.
        on_stage3 = Geometry.of(metadata, batch_size).trimmed((51009, 51022), (0, 0)) is not None

        def _pair(v):
            if v is None:
                return None
            try:
                if isinstance(v, Tensor):
                    v = v.flatten().tolist()
                return (float(v[0]), float(v[1]))
            except (TypeError, ValueError, IndexError):
                return None

        needed = False
        out = []
        for i in range(batch_size):
            try:
                layout = int(layouts[i])
            except (TypeError, ValueError):
                layout = 1
            sv, sh = (2, 1) if layout in (2, 3) else (1, 2) if layout in (4, 5) else (1, 1)
            ds = _pair(scales[i]) or (1.0, 1.0)
            origin = _pair(origins[i])
            size = _pair(sizes[i])
            img_w, img_h = (real[i][1], real[i][0]) if on_stage3 else (real[i][1] * sh, real[i][0] * sv)
            if origin is None or size is None or size[0] <= 0 or size[1] <= 0:
                # No crop: the whole image, at its own size.
                out.append({'l': 0, 't': 0, 'w': img_w, 'h': img_h, 'out_w': img_w, 'out_h': img_h,
                            'img_h': img_h, 'img_w': img_w} if img_w and img_h else None)
                continue
            # DefaultCropArea in stage 3 coordinates
            l = self._round_int(origin[0] * sh)
            t = self._round_int(origin[1] * sv)
            r = l + self._round_int(size[0] * sh)
            b = t + self._round_int(size[1] * sv)
            # A crop past the image (e.g. after a TrimBounds) slides back inside, not clipped.
            needed = needed or bool(img_w and img_h and (r > img_w or b > img_h))
            if img_w and img_h:
                if r > img_w:
                    l -= r - img_w
                    r = img_w
                l = max(0, l)
                if b > img_h:
                    t -= b - img_h
                    b = img_h
                t = max(0, t)
            # DefaultFinalWidth/Height: Round(SquareWidth/Height * DefaultScaleH)
            out_w = self._round_int(size[0] * ds[0])
            out_h = self._round_int(size[1] * ds[1] / ds[0] * ds[0])
            needed = needed or (sv, sh) != (1, 1) or (r - l, b - t) != (out_w, out_h)
            out.append({'l': l, 't': t, 'w': r - l, 'h': b - t, 'out_w': out_w, 'out_h': out_h,
                        'img_h': img_h, 'img_w': img_w})
        return out if needed else None

    @staticmethod
    def _resample_weights16(scale: float):
        """Bicubic weights: int16 table (128 subsample positions x width taps) and the radius."""
        kSub = 128
        scale = min(scale, 1.0)
        radius = int(np.ceil(2.0 / scale))
        width = 2 * radius

        def bicubic(x):
            A = -0.75
            x = abs(x)
            if x >= 2.0:
                return 0.0
            if x >= 1.0:
                return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
            return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0

        w16 = np.zeros((kSub, width), dtype=np.int64)
        for sample in range(kSub):
            fract = sample * (1.0 / kSub)
            w32 = np.array([np.float32(bicubic(((j - radius + 1) - fract) * scale)) for j in range(width)],
                           dtype=np.float32)
            t32 = float(np.sum(w32.astype(np.float64)))
            s32 = np.float32(1.0 / t32)
            w32 = (w32 * s32).astype(np.float32)
            row = np.array([DefaultCrop._round_int(float(w) * 16384.0) for w in w32], dtype=np.int64)
            row[radius - (0 if fract >= 0.5 else 1)] += 16384 - int(row.sum())
            w16[sample] = row
        return w16, radius

    @staticmethod
    def _resample_coords(src_origin: int, src_count: int, dst_count: int) -> np.ndarray:
        """1/128-pixel source coordinates."""
        inv = src_count / dst_count
        y = (np.arange(dst_count, dtype=np.float64) + 0.5) * inv - 0.5 + src_origin
        t = y * 128.0
        return np.where(t > 0, np.trunc(t + 0.5), np.trunc(t - 0.5)).astype(np.int64)

    def _pin16(self, v: Tensor) -> Tensor:
        """Pin a resampled uint16 code to [0, 65535]; soft mode keeps ``eps * excess`` past a limit."""
        if self.leaky:
            from ..kernels.differentiable_ops import leaky_clip
            return leaky_clip(v, 0.0, 65535.0, self.clip_softness, self.clip_grad, unit=65535.0, tail=self.soft_tail)
        return self._keep_gradient(v, torch.clamp(v, 0.0, 65535.0))

    def _sdk_resample(self, img: Tensor, p: dict, rect: Optional[Rect] = None) -> Tensor:
        """ResampleImage(srcBounds=DefaultCropArea, dst=final size, bicubic), 16-bit path.

        img: (C, H, W) stage 3 image in [0, 1] (uint16 grid). Integer emulation of the SDK's
        two-pass resample: vertical (8192 + sum w*s) >> 14 pinned to uint16, then horizontal
        (sum w*s + 8192) >> 14 pinned. Source pixels come from the whole stage 3 image (also
        outside the crop), edge-repeated past its bounds. The floor has an identity backward, so
        gradients flow through the bicubic weights.

        For a crop, ``img`` holds ``rect`` of the stage 3 image and p['dst'] is the
        (top, left, height, width) of the output to produce.
        """
        C, H, W = img.shape
        dev = img.device
        dt = torch.float32 if dev.type == 'mps' else torch.float64
        top, left, full_h, full_w = 0, 0, H, W
        dst_t, dst_l, out_h, out_w = 0, 0, p['out_h'], p['out_w']
        if rect is not None:
            top, left, full_h, full_w = rect.top, rect.left, p['full_h'], p['full_w']
            dst_t, dst_l, out_h, out_w = p['dst']

        def ste_floor(v):
            return v + (torch.floor(v) - v).detach()

        s = img.to(dt) * 65535.0
        s = s + (torch.round(s) - s).detach()

        # vertical pass
        rc = self._resample_coords(p['t'], p['h'], p['out_h'])[dst_t:dst_t + out_h]
        wv, rad_v = self._resample_weights16(p['out_h'] / p['h'])
        row0 = (rc >> 7) + (1 - rad_v)
        fr = rc & 127
        acc = torch.full((C, out_h, W), 8192.0, dtype=dt, device=dev)
        for k in range(wv.shape[1]):
            idx = torch.as_tensor(np.clip(row0 + k, 0, full_h - 1) - top, device=dev)
            wk = torch.as_tensor(wv[fr, k].astype(np.float64), dtype=dt, device=dev).view(1, -1, 1)
            acc = acc + wk * s.index_select(1, idx)
        tmp = self._pin16(ste_floor(acc / 16384.0))

        # horizontal pass
        cc = self._resample_coords(p['l'], p['w'], p['out_w'])[dst_l:dst_l + out_w]
        wh, rad_h = self._resample_weights16(p['out_w'] / p['w'])
        col0 = (cc >> 7) + (1 - rad_h)
        fc = cc & 127
        acc = torch.zeros((C, out_h, out_w), dtype=dt, device=dev)
        for k in range(wh.shape[1]):
            idx = torch.as_tensor(np.clip(col0 + k, 0, full_w - 1) - left, device=dev)
            wk = torch.as_tensor(wh[fc, k].astype(np.float64), dtype=dt, device=dev).view(1, 1, -1)
            acc = acc + wk * tmp.index_select(2, idx)
        out = self._pin16(ste_floor((acc + 8192.0) / 16384.0))
        return (out / 65535.0).to(img.dtype)

    def _staggered_crop_resize(self, x: Tensor, params: List, metadata: Metadata) -> Tensor:
        """Crop to DefaultCropArea and resample to the final size where the DNG SDK would."""
        N = x.shape[0]
        outs = []
        for i in range(N):
            p = params[i]
            if p is None:
                outs.append(x[i:i + 1])
            elif (p['w'], p['h']) == (p['out_w'], p['out_h']):
                outs.append(x[i:i + 1, :, p['t']:p['t'] + p['h'], p['l']:p['l'] + p['w']])
            else:
                outs.append(self._sdk_resample(x[i, :, :p['img_h'], :p['img_w']], p)[None])

        sizes = [(o.shape[2], o.shape[3]) for o in outs]
        self._record_output_sizes(metadata, sizes, uniform=len(set(sizes)) == 1)
        if len(outs) == 1:
            return outs[0]
        max_h = max(h for h, _ in sizes)
        max_w = max(w for _, w in sizes)
        batch = x.new_zeros((N, x.shape[1], max_h, max_w))
        for i, o in enumerate(outs):
            batch[i, :, :o.shape[2], :o.shape[3]] = o[0]
        return batch

    def _extract_crop_params(
        self,
        metadata: Metadata,
        key: str,
        batch_size: int
    ) -> List[Optional[tuple]]:
        """(x, y) origins or (w, h) sizes for each image (key: 'default_crop_origin' / 'default_crop_size')."""
        try:
            param_list = metadata.per_image(key)
        except (KeyError, AttributeError):
            return [None] * batch_size

        result = []
        for i in range(batch_size):
            if i >= len(param_list) or param_list[i] is None:
                result.append(None)
                continue

            value = param_list[i]

            # The DNG SDK rounds these rationals.
            if isinstance(value, (list, tuple)) and len(value) >= 2:
                result.append((self._round_int(float(value[0])), self._round_int(float(value[1]))))
            elif isinstance(value, Tensor):
                if value.numel() >= 2:
                    flat = value.flatten()
                    result.append((self._round_int(float(flat[0].item())), self._round_int(float(flat[1].item()))))
                else:
                    result.append(None)
            elif isinstance(value, np.ndarray):
                if value.size >= 2:
                    flat = value.flatten()
                    result.append((self._round_int(float(flat[0])), self._round_int(float(flat[1]))))
                else:
                    result.append(None)
            else:
                result.append(None)

        return result

    def extra_repr(self) -> str:
        return f'trainable={self.trainable}'


def create_default_crop_module(trainable: bool = False) -> DefaultCrop:
    """Create a DefaultCrop module."""
    return DefaultCrop(trainable=trainable)
