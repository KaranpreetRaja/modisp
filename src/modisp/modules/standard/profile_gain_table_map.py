"""ProfileGainTableMap stage: a 3D gain table over (row, column, input weight) applied to RGB."""

import numpy as np
import torch
from typing import List, Dict, Any, Tuple

from ...crops.geometry import Geometry
from ...core.base import Stage
from ...runtime import STRIP_PIXELS, for_each_strip, strip_spans, use_strips
from ...crops.planner import crop_plans
from ...metadata.batch import Metadata


class ProfileGainTableMap(Stage):
    """ProfileGainTableMap with per-image gain tables.

    Per pixel: map its position into the table grid, compute the input weight from RGB, trilinearly
    interpolate the gain, multiply RGB by it. Tables of different sizes are padded with 1.0 and each
    image keeps its own index limits, so coordinates beyond the table edge take the nearest edge gain.
    """
    needs_position = True
    in_space = "prophoto"
    out_space = "prophoto"

    required_metadata = ['profile_gain_table_map']
    # original_height/width: the Stage3Image bounds the map is positioned over (DNG SDK).
    # render_baseline_exposure: the render value (tag + profile offset - log2(Stage3Gain)) that scales the
    # map input weight (exposureWeightGain).
    # support_overrange, default_crop_origin: read live, so replacing them takes effect.
    optional_metadata = ['original_height', 'original_width', 'render_baseline_exposure', 'support_overrange',
                         'default_crop_origin']

    def __init__(self, trainable: bool = False, **kwargs):
        super().__init__(trainable, **kwargs)

    def preprocess_metadata(self, metadata: Metadata, image_shape: Tuple[int, ...]) -> None:
        """Add ``_pgtm_batch_params`` (dict of per-image tensors, see _extract_batch_parameters) to metadata."""
        if '_pgtm_batch_params' in metadata:
            return

        N = image_shape[0]
        device = torch.device('cpu')
        for v in metadata.tensors.values():
            if isinstance(v, torch.Tensor):
                device = v.device
                break

        batch_params = self._extract_batch_parameters(metadata, N, device)
        metadata.add('_pgtm_batch_params', batch_params, uniform=metadata.is_uniform('profile_gain_table_map'))

    def _forward(self, x: torch.Tensor, metadata: Metadata) -> torch.Tensor:
        """Apply the gain table map to (N, 3, H, W) RGB."""
        batch_size, channels, height, width = x.shape
        device = x.device

        if '_pgtm_batch_params' in metadata:
            batch_params = metadata.get('_pgtm_batch_params')
        else:
            batch_params = self._extract_batch_parameters(metadata, batch_size, device)
        
        has_map_mask = batch_params['has_gain_table_map']  # (N,) bool
        if not torch.any(has_map_mask):
            return x

        if not use_strips(x, metadata, self):
            return self._soft_vectorized(x, batch_params, height, width)

        # Each output row needs only its own input row and its position.
        out = x.new_empty(x.shape)

        def one(span: Tuple[int, int]) -> None:
            start, stop = span
            out[:, :, start:stop] = self._soft_vectorized(x[:, :, start:stop], batch_params, stop - start, width, start)

        for_each_strip(one, strip_spans(height, max(1, STRIP_PIXELS // (batch_size * width))))
        return out

    def is_identity(self, metadata: Metadata) -> bool:
        return ('_pgtm_batch_params' in metadata
                and not torch.any(metadata.get('_pgtm_batch_params')['has_gain_table_map']))

    def _extract_batch_parameters(
        self, 
        metadata: Metadata, 
        batch_size: int, 
        device: torch.device
    ) -> Dict[str, Any]:
        """Per-image parameters for the vectorized forward, as a dict of tensors.

        Gain tables are padded to the max size with 1.0, with per-image index limits. Images without
        a map get a 1x1x1 identity table. Expects the pgtm dicts to carry ``has_gain_table_map`` and
        the active_area values from calculate_profile_gain_table_map_parms().
        """
        pgtm_list = metadata.per_image('profile_gain_table_map')

        def per_image(key):
            try:
                vals = metadata.per_image(key)
            except (KeyError, AttributeError):
                return [None] * batch_size
            out = []
            for i in range(batch_size):
                v = vals[i] if i < len(vals) else (vals[0] if vals else None)
                if isinstance(v, torch.Tensor):
                    v = v.flatten()[0].item() if v.numel() else None
                out.append(None if v is None else float(v))
            return out

        geom = Geometry.of(metadata, batch_size)
        stage3_h = [None if g.raw_hw[0] is None else float(g.raw_hw[0]) for g in geom.images]
        stage3_w = [None if g.raw_hw[1] is None else float(g.raw_hw[1]) for g in geom.images]
        trimmed = geom.trimmed((51009, 51022), (0, 0))  # TrimBounds
        if trimmed is not None:
            stage3_h = [float(h) for h, _ in trimmed]
            stage3_w = [float(w) for _, w in trimmed]
        render_baseline = per_image('render_baseline_exposure')
        overrange = per_image('support_overrange')
        try:
            origins = metadata.per_image('default_crop_origin')
        except (KeyError, AttributeError):
            origins = []
        origins = [None if o is None else np.asarray(o.detach().cpu() if isinstance(o, torch.Tensor) else o,
                                                     dtype=np.float64).reshape(-1) for o in origins]
        origins = [o if o is not None and o.size >= 2 else None for o in origins]
        plans = crop_plans(metadata)
        
        has_map = []
        gain_tables = []
        map_points_v_list = []
        map_points_h_list = []
        map_points_n_list = []
        
        map_origin_v_list = []
        map_origin_h_list = []
        map_spacing_v_list = []
        map_spacing_h_list = []
        map_input_weights_list = []
        gamma_list = []
        baseline_exposure_list = []
        support_overrange_list = []
        active_area_l_list = []
        active_area_t_list = []
        active_area_w_list = []
        active_area_h_list = []
        crop_origin_h_list = []
        crop_origin_v_list = []
        
        for i in range(batch_size):
            pgtm = pgtm_list[i] if pgtm_list[i] is not None else {}
            
            # a tensor here is the encoded form of a missing map
            if isinstance(pgtm, torch.Tensor):
                pgtm = {}
            
            has_map_flag = pgtm.get('has_gain_table_map', False)
            if plans is not None and not plans[i].placed:
                has_map_flag = False    # the map is positional
            has_map.append(has_map_flag)
            
            if has_map_flag:
                map_points_v = pgtm.get('map_points_v', 1)
                map_points_h = pgtm.get('map_points_h', 1)
                map_points_n = pgtm.get('map_points_n', 1)
                
                map_points_v_list.append(map_points_v)
                map_points_h_list.append(map_points_h)
                map_points_n_list.append(map_points_n)
                
                gain_table = pgtm.get('gain_table')
                if isinstance(gain_table, torch.Tensor):
                    gain_tables.append(gain_table.to(device).float())
                else:
                    gain_tables.append(torch.tensor(gain_table, dtype=torch.float32, device=device))
                
                map_origin_v_list.append(float(pgtm.get('map_origin_v', 0.0)))
                map_origin_h_list.append(float(pgtm.get('map_origin_h', 0.0)))
                map_spacing_v_list.append(float(pgtm.get('map_spacing_v', 1.0)))
                map_spacing_h_list.append(float(pgtm.get('map_spacing_h', 1.0)))
                gamma_list.append(float(pgtm.get('gamma', 1.0)))
                # ExposureWeightGain = 2^fBaselineExposure (render value)
                be = render_baseline[i]
                baseline_exposure_list.append(be if be is not None else float(pgtm.get('baseline_exposure', 0.0)))
                so = overrange[i]
                support_overrange_list.append(bool(pgtm.get('support_overrange', False)) if so is None else bool(so))
                
                miw = pgtm.get('map_input_weights', [0.0, 0.0, 0.0, 0.0, 1.0])
                if isinstance(miw, torch.Tensor):
                    map_input_weights_list.append(miw.to(device).float())
                else:
                    map_input_weights_list.append(torch.tensor(miw, dtype=torch.float32, device=device))
                
                active_area_l_list.append(float(pgtm.get('active_area_l', 0.0)))
                active_area_t_list.append(float(pgtm.get('active_area_t', 0.0)))
                # Stage3Image bounds (DefaultCrop's input size); the parms dict leaves them None
                # because they need the raw image size.
                aw = pgtm.get('active_area_w') or stage3_w[i]
                ah = pgtm.get('active_area_h') or stage3_h[i]
                if not aw or not ah:
                    raise ValueError(
                        "ProfileGainTableMap needs the Stage3Image size: provide "
                        "'original_height'/'original_width' metadata")
                active_area_w_list.append(float(aw))
                active_area_h_list.append(float(ah))
                # A crop starts further into the render frame.
                offset_v, offset_h = (0, 0) if plans is None else (plans[i].render_top, plans[i].render_left)
                o = origins[i] if i < len(origins) else None
                crop_origin_h_list.append((float(pgtm.get('crop_origin_h', 0.0)) if o is None else float(o[0])) + offset_h)
                crop_origin_v_list.append((float(pgtm.get('crop_origin_v', 0.0)) if o is None else float(o[1])) + offset_v)
            else:
                # Identity: 1x1x1 table of 1.0, limits 0 (all indices land on it), support_overrange=True.
                map_points_v_list.append(1)
                map_points_h_list.append(1)
                map_points_n_list.append(1)
                gain_tables.append(None)  # padding supplies the 1.0
                
                map_origin_v_list.append(0.0)
                map_origin_h_list.append(0.0)
                map_spacing_v_list.append(1.0)
                map_spacing_h_list.append(1.0)
                gamma_list.append(1.0)
                baseline_exposure_list.append(0.0)
                support_overrange_list.append(True)
                map_input_weights_list.append(torch.zeros(5, dtype=torch.float32, device=device))
                
                # Unused by the identity, but the coordinate math needs finite values.
                active_area_l_list.append(0.0)
                active_area_t_list.append(0.0)
                active_area_w_list.append(1.0)
                active_area_h_list.append(1.0)
                crop_origin_h_list.append(0.0)
                crop_origin_v_list.append(0.0)
        
        has_map_tensor = torch.tensor(has_map, dtype=torch.bool, device=device)
        
        max_v = max(map_points_v_list) if map_points_v_list else 1
        max_h = max(map_points_h_list) if map_points_h_list else 1
        max_t = max(map_points_n_list) if map_points_n_list else 1
        
        # (N, max_V, max_H, max_T), 1.0 = identity gain
        padded_gain_tables = torch.ones(
            batch_size, max_v, max_h, max_t,
            dtype=torch.float32, device=device
        )
        
        for i, (gt, has) in enumerate(zip(gain_tables, has_map)):
            if has and gt is not None:
                v, h, t = gt.shape
                padded_gain_tables[i, :v, :h, :t] = gt
        
        # (N, 1, 1) tensors, broadcast over (N, H, W)
        def to_tensor_n11(values, dtype=torch.float32):
            return torch.tensor(values, dtype=dtype, device=device).view(-1, 1, 1)
        
        # Per-image index limits; 0 for images without a map (their indices stay on the 1.0 entry)
        x_limit_hi = to_tensor_n11([
            float(h - 1) if has else 0.0 
            for h, has in zip(map_points_h_list, has_map)
        ])
        
        y_limit_hi = to_tensor_n11([
            float(v - 1) if has else 0.0 
            for v, has in zip(map_points_v_list, has_map)
        ])
        
        x_pixel_limit = to_tensor_n11([
            h - 1 if has else 0 
            for h, has in zip(map_points_h_list, has_map)
        ], dtype=torch.long)
        
        y_pixel_limit = to_tensor_n11([
            v - 1 if has else 0 
            for v, has in zip(map_points_v_list, has_map)
        ], dtype=torch.long)
        
        table_size = to_tensor_n11([
            float(n) if has else 1.0 
            for n, has in zip(map_points_n_list, has_map)
        ])
        
        table_limit = to_tensor_n11([
            n - 1 if has else 0 
            for n, has in zip(map_points_n_list, has_map)
        ], dtype=torch.long)
        
        exposure_weight_gain = torch.pow(
            torch.tensor(2.0, device=device),
            to_tensor_n11(baseline_exposure_list)
        )
        
        result = {
            'has_gain_table_map': has_map_tensor,
            'padded_gain_tables': padded_gain_tables,
            
            # per-image limits (N, 1, 1)
            'x_limit_hi': x_limit_hi,
            'y_limit_hi': y_limit_hi,
            'x_pixel_limit': x_pixel_limit,
            'y_pixel_limit': y_pixel_limit,
            'table_size': table_size,
            'table_limit': table_limit,
            
            # (N, 1, 1)
            'map_origin_v': to_tensor_n11(map_origin_v_list),
            'map_origin_h': to_tensor_n11(map_origin_h_list),
            'map_spacing_v': to_tensor_n11(map_spacing_v_list),
            'map_spacing_h': to_tensor_n11(map_spacing_h_list),
            'gamma': to_tensor_n11(gamma_list),
            'exposure_weight_gain': exposure_weight_gain,
            'support_overrange': torch.tensor(support_overrange_list, dtype=torch.bool, device=device),
            
            'active_area_l': to_tensor_n11(active_area_l_list),
            'active_area_t': to_tensor_n11(active_area_t_list),
            'active_area_w': to_tensor_n11(active_area_w_list),
            'active_area_h': to_tensor_n11(active_area_h_list),
            'crop_origin_h': to_tensor_n11(crop_origin_h_list),
            'crop_origin_v': to_tensor_n11(crop_origin_v_list),
            
            # (N, 5)
            'map_input_weights': torch.stack(map_input_weights_list, dim=0),
        }
        
        return result

    def _soft_vectorized(self, x: torch.Tensor, params: Dict[str, Any], height: int, width: int,
                         first_row: int = 0) -> torch.Tensor:
        """``_forward_vectorized``; in soft mode wrapped so it sees an in-range input.

        With ``u = soft_clip(x)`` the result is ``g(clip(u)) + (u - clip(u))`` per channel: weight and
        gain come from the in-range color, the tail passes through with slope eps.
        """
        if not self.leaky:
            return self._forward_vectorized(x, params, height, width, first_row)
        from ..kernels.differentiable_ops import leaky_wrap
        return leaky_wrap(lambda c: self._forward_vectorized(c, params, height, width, first_row), x, 0.0, 1.0,
                          self.clip_softness, self.clip_grad, tail=self.soft_tail)

    def _forward_vectorized(
        self, 
        x: torch.Tensor, 
        params: Dict[str, Any],
        height: int,
        width: int,
        first_row: int = 0,
    ) -> torch.Tensor:
        """One vectorized path for all batches (equal, mixed-size or missing tables).

        Args:
            x: (N, 3, H, W)
            params: output of _extract_batch_parameters
            height: rows in x
            width: image width
            first_row: image row that x starts at
        """
        batch_size = x.shape[0]
        device = x.device
        
        gain_tables = params['padded_gain_tables']
        
        y_coords, x_coords = torch.meshgrid(
            torch.arange(first_row, first_row + height, dtype=torch.float32, device=device),
            torch.arange(width, dtype=torch.float32, device=device),
            indexing='ij'
        )
        
        # pixel centers
        y_coords = y_coords + 0.5
        x_coords = x_coords + 0.5
        
        y_coords = y_coords.unsqueeze(0).expand(batch_size, -1, -1)
        x_coords = x_coords.unsqueeze(0).expand(batch_size, -1, -1)
        
        # crop -> ActiveArea coordinates
        active_x = x_coords + params['crop_origin_h']
        active_y = y_coords + params['crop_origin_v']
        
        # normalize by the ActiveArea size
        u_image = (active_x - params['active_area_l']) / params['active_area_w']
        v_image = (active_y - params['active_area_t']) / params['active_area_h']
        
        # into map grid units
        x_map = (u_image - params['map_origin_h']) / params['map_spacing_h']
        y_map = (v_image - params['map_origin_v']) / params['map_spacing_v']
        
        # Per-image limits via minimum/maximum (scalar-bound clipping can't take per-element limits). NaN from a
        # zero-size active area is replaced by 0 first.
        x_map = torch.nan_to_num(x_map, nan=0.0)
        y_map = torch.nan_to_num(y_map, nan=0.0)

        zero = torch.zeros(1, device=device)
        x_map = torch.maximum(x_map, zero)
        x_map = torch.minimum(x_map, params['x_limit_hi'].expand_as(x_map))

        y_map = torch.maximum(y_map, zero)
        y_map = torch.minimum(y_map, params['y_limit_hi'].expand_as(y_map))

        x0 = torch.floor(x_map).long()
        y0 = torch.floor(y_map).long()
        
        x1 = torch.minimum(x0 + 1, params['x_pixel_limit'].expand_as(x0))
        y1 = torch.minimum(y0 + 1, params['y_pixel_limit'].expand_as(y0))
        
        xf = x_map - x0.float()
        yf = y_map - y0.float()
        
        # (N, 3, H, W) -> (N, H, W, 3)
        rgb = x.permute(0, 2, 3, 1)
        r = rgb[..., 0]
        g = rgb[..., 1]
        b = rgb[..., 2]
        
        min_value = torch.minimum(r, torch.minimum(g, b))
        max_value = torch.maximum(r, torch.maximum(g, b))

        # Input weight = dot(map_input_weights (N, 5), [r, g, b, min, max])
        miw = params['map_input_weights']
        weight = (miw[:, 0:1, None] * r +
                  miw[:, 1:2, None] * g +
                  miw[:, 2:3, None] * b +
                  miw[:, 3:4, None] * min_value +
                  miw[:, 4:5, None] * max_value)

        weight = weight * params['exposure_weight_gain']

        # Weight is clipped to [0, 1] in every mode (pow of a negative base with a fractional gamma is
        # NaN, and the table index needs it). The forward is the exact clip in every mode but soft.
        weight_leak = None
        if self.leaky:
            # Soft mode: lookups see the clipped weight; the continuation eps * (w - clip(w)) is added
            # to the gain afterwards.
            from ..kernels.differentiable_ops import leaky_split
            weight, weight_leak = leaky_split(weight, 0.0, 1.0, self.clip_softness, self.clip_grad, tail=self.soft_tail)
        else:
            weight = self._clip(weight)

        gamma = params['gamma']  # (N, 1, 1)
        gamma_not_one = gamma != 1.0
        if torch.any(gamma_not_one):
            if weight.requires_grad or (isinstance(gamma, torch.Tensor) and gamma.requires_grad):
                # The weight can be exactly 0 (dark or negative input), where a power below 1 has infinite
                # slope: evaluate on a safe base and restore the exact value at 0, in every mode.
                positive = weight > 0
                g0 = gamma.detach() if isinstance(gamma, torch.Tensor) else gamma
                powered = torch.where(positive, torch.pow(torch.where(positive, weight, torch.ones_like(weight)), gamma),
                                      torch.pow(torch.zeros_like(weight), g0))
            else:
                powered = torch.pow(weight, gamma)
            weight = torch.where(
                gamma_not_one.expand_as(weight),
                powered,
                weight
            )
        
        weight_scaled = weight * params['table_size']
        # NaN -> long gives min_int64, so remove NaN first
        weight_scaled = torch.nan_to_num(weight_scaled, nan=0.0)

        # Limit as float first, then convert to long (see the NaN note above)
        table_limit = params['table_limit'].expand_as(weight_scaled)
        w0_float = torch.minimum(torch.floor(weight_scaled), table_limit)
        w0_float = torch.maximum(w0_float, torch.zeros(1, device=device))
        w0 = w0_float.long()
        w1 = torch.minimum(w0 + 1, table_limit.long())
        wf = weight_scaled - w0.float()
        
        gain = self._trilinear_interpolate_batched(
            gain_tables, y0, y1, x0, x1, w0, w1, yf, xf, wf
        )
        
        if weight_leak is not None:
            gain = gain + weight_leak

        result_rgb = rgb * gain.unsqueeze(-1)
        
        # Without SupportOverrange the result is clipped to [0, 1]. Images without a map have it set, so they pass through.
        support_overrange = params['support_overrange']
        if not torch.all(support_overrange):
            clamp_mask = ~support_overrange  # (N,)
            if torch.any(clamp_mask):
                clamp_mask_expanded = clamp_mask.view(-1, 1, 1, 1).expand_as(result_rgb)
                result_rgb = torch.where(
                    clamp_mask_expanded,
                    self._clip(result_rgb),
                    result_rgb
                )
        
        result = result_rgb.permute(0, 3, 1, 2)
        
        return result

    def _trilinear_interpolate_batched(
        self,
        gain_tables: torch.Tensor,
        y0: torch.Tensor, y1: torch.Tensor,
        x0: torch.Tensor, x1: torch.Tensor,
        w0: torch.Tensor, w1: torch.Tensor,
        yf: torch.Tensor, xf: torch.Tensor,
        wf: torch.Tensor
    ) -> torch.Tensor:
        """Trilinear interpolation (weight, then column, then row) in each image's own padded table.

        Args:
            gain_tables: (N, max_V, max_H, max_T)
            y0, y1, x0, x1, w0, w1: corner indices, (N, H, W)
            yf, xf, wf: fractional weights, (N, H, W); gradients flow through them

        Returns:
            Gain, (N, H, W).
        """
        batch_size, img_height, img_width = y0.shape
        
        batch_idx = torch.arange(batch_size, device=gain_tables.device)
        batch_idx = batch_idx.view(-1, 1, 1).expand(batch_size, img_height, img_width)
        
        # 8 corner values
        gain000 = gain_tables[batch_idx, y0, x0, w0]
        gain001 = gain_tables[batch_idx, y0, x0, w1]
        gain010 = gain_tables[batch_idx, y0, x1, w0]
        gain011 = gain_tables[batch_idx, y0, x1, w1]
        gain100 = gain_tables[batch_idx, y1, x0, w0]
        gain101 = gain_tables[batch_idx, y1, x0, w1]
        gain110 = gain_tables[batch_idx, y1, x1, w0]
        gain111 = gain_tables[batch_idx, y1, x1, w1]
        
        # Lerp as in the SDK's Lerp_real32: a + t * (b - a)
        gain00_ = gain000 + wf * (gain001 - gain000)
        gain01_ = gain010 + wf * (gain011 - gain010)
        gain10_ = gain100 + wf * (gain101 - gain100)
        gain11_ = gain110 + wf * (gain111 - gain110)
        
        gain0__ = gain00_ + xf * (gain01_ - gain00_)
        gain1__ = gain10_ + xf * (gain11_ - gain10_)
        
        gain = gain0__ + yf * (gain1__ - gain0__)
        
        return gain

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(trainable={self.trainable})'


def create_profile_gain_table_map_module(trainable: bool = False) -> ProfileGainTableMap:
    """Create a ProfileGainTableMap module."""
    return ProfileGainTableMap(trainable=trainable)