"""MetadataEncoder: packs per-image metadata dicts into a batched Metadata."""

import warnings
from ..warnings import MetadataWarning, warn as _warn
from typing import Dict, List, Any, Optional, Set
import numpy as np

import torch

from fractions import Fraction


from .schema import MetadataSchema, MetadataFieldSchema
from .batch import Metadata


def _curve_pairs(key: str, value: Any) -> Any:
    """Return a 2-D curve as (N, 2) pairs. A flat [x0, y0, x1, y1, ...] value (even length) is
    reshaped; an odd length raises. Tensors stay tensors, so gradients flow."""
    if isinstance(value, (torch.Tensor, np.ndarray)):
        if value.ndim != 1:
            return value
        n = int(value.shape[0])
        if n % 2:
            raise ValueError(f"{key} is a flat curve with odd length {n}; expected x,y pairs "
                             "([x0, y0, x1, y1, ...] or shape (N, 2)).")
        return value.reshape(n // 2, 2)
    if len(value) and not isinstance(value[0], (list, tuple, np.ndarray, torch.Tensor)):
        n = len(value)
        if n % 2:
            raise ValueError(f"{key} is a flat curve with odd length {n}; expected x,y pairs "
                             "([x0, y0, x1, y1, ...] or shape (N, 2)).")
        return [list(value[i:i + 2]) for i in range(0, n, 2)]
    return value


def convert_to_float(value: Any) -> Any:
    """Recursively convert Fractions and other numerics in lists, tuples and arrays to float."""
    if isinstance(value, torch.Tensor):
        return value                    # tensors stay tensors (the encoder moves / casts them with .to)
    if isinstance(value, Fraction):
        if value.denominator == 0:
            _warn("metadata", f"fraction {value} has a zero denominator; it is encoded as 0.0",
                  "check the DNG tag.", MetadataWarning)
            return 0.0
        return float(value)
    elif isinstance(value, (int, float)):
        return float(value)
    elif isinstance(value, (list, tuple)):
        converted = [convert_to_float(v) for v in value]
        return converted
    elif isinstance(value, np.ndarray):
        if value.dtype == np.object_:
            flat = value.flatten()
            converted = np.array([convert_to_float(v) for v in flat], dtype=np.float32)
            return converted.reshape(value.shape)
        else:
            return value.astype(np.float32)
    else:
        try:
            return float(value)
        except (TypeError, ValueError):
            return value


class MetadataEncoder:
    """Encodes metadata dicts into a Metadata of batched tensors."""

    def __init__(self, schema: Optional[MetadataSchema] = None):
        self.schema = schema if schema is not None else MetadataSchema()

    def encode_batch(self, metadata_list: List[Dict[str, Any]], device: Optional[torch.device] = None) -> 'Metadata':
        """Encode one metadata dict per image into a Metadata."""
        if not metadata_list:
            _warn("metadata", "an empty metadata list was passed to encode_batch", "pass one dict per image.", MetadataWarning)
            return Metadata({}, self.schema)

        batch_size = len(metadata_list)
        device = device or torch.device('cpu')
        encoded = {}

        all_keys: Set[str] = set()
        for metadata in metadata_list:
            all_keys.update(metadata.keys())
        # Per-image crop plan set by the dataset; passed through unencoded.
        has_crop_plans = '_crop_plan' in all_keys
        all_keys.discard('_crop_plan')

        for key in all_keys:
            field_schema = self.schema.get_field(key)

            if field_schema and field_schema.keep_as_object:
                encoded[key] = self._encode_object_field(key, metadata_list, batch_size)
                continue

            if field_schema and field_schema.variable_length:
                encoded[key] = self._encode_variable_length_field(
                    key, metadata_list, field_schema, batch_size, device
                )
            else:
                if field_schema is None:
                    # Free-form field: dicts are kept as objects; anything else is stacked when every
                    # image's value has the same shape, else kept as a per-image list.
                    sample_value = metadata_list[0].get(key)
                    if isinstance(sample_value, dict):
                        encoded[key] = self._encode_object_field(key, metadata_list, batch_size)
                        continue

                encoded[key] = self._encode_fixed_size_field(
                    key, metadata_list, field_schema, batch_size, device
                )

        uniform = self._detect_uniformity(encoded, metadata_list)

        batch = Metadata(encoded, self.schema, uniform=uniform)
        batch._sources = list(metadata_list)
        if has_crop_plans:
            batch.add('_crop_plans', [m.get('_crop_plan') for m in metadata_list])
        return batch

    def _encode_object_field(
        self,
        key: str,
        metadata_list: List[Dict[str, Any]],
        batch_size: int
    ) -> List[Any]:
        """Keep objects as a per-image list (read back with ``Metadata.per_image``)."""
        values = []
        for metadata in metadata_list:
            value = metadata.get(key, None)
            values.append(value)
        return values

    def _encode_variable_length_field(
        self,
        key: str,
        metadata_list: List[Dict[str, Any]],
        field_schema: MetadataFieldSchema,
        batch_size: int,
        device: torch.device
    ) -> Dict[str, torch.Tensor]:
        """Encode a variable-length field as zero-padded 'values' plus per-image 'lengths'.

        'values' is (B, L, 2) for (x, y) curves, else (B, L); L is the longest in the batch.
        """
        max_length = field_schema.max_length
        is_2d = field_schema.is_2d_curve

        all_lengths = []
        all_values = []

        for metadata in metadata_list:
            value = metadata.get(key, field_schema.default_value)

            if value is None:
                all_lengths.append(0)
                all_values.append([])
            elif isinstance(value, (list, tuple)):
                value = convert_to_float(value)
                if is_2d:
                    value = _curve_pairs(key, value)
                length = len(value)

                if max_length and length > max_length:
                    _warn("metadata", f"{key} has length {length} and is truncated to {max_length}",
                          "shorten the field.", MetadataWarning)
                    length = max_length
                    value = value[:max_length]

                all_lengths.append(length)
                all_values.append(value)
            elif isinstance(value, (np.ndarray, torch.Tensor)):
                value = convert_to_float(value)
                if is_2d:
                    value = _curve_pairs(key, value)
                length = len(value)

                if max_length and length > max_length:
                    _warn("metadata", f"{key} has length {length} and is truncated to {max_length}",
                          "shorten the field.", MetadataWarning)
                    length = max_length
                    value = value[:max_length]

                all_lengths.append(length)
                all_values.append(value)
            else:
                _warn("metadata", f"variable-length field {key} has unsupported type {type(value)}; it is encoded empty",
                      "pass a list, array or tensor.", MetadataWarning)
                all_lengths.append(0)
                all_values.append([])

        max_len_in_batch = max(all_lengths) if all_lengths else 0

        if max_len_in_batch == 0:
            if is_2d:
                return {
                    'values': torch.zeros(batch_size, 1, 2, dtype=torch.float32, device=device),
                    'lengths': torch.zeros(batch_size, dtype=torch.int64, device=device)
                }
            else:
                return {
                    'values': torch.zeros(batch_size, 1, dtype=torch.float32, device=device),
                    'lengths': torch.zeros(batch_size, dtype=torch.int64, device=device)
                }

        # Curve-like data is detected from the first non-empty value
        first_nonempty = next((v for v in all_values if len(v) > 0), None)
        if first_nonempty is not None:
            first_elem = first_nonempty[0]
            if isinstance(first_elem, (list, tuple)) and len(first_elem) == 2:
                is_2d = True
            elif isinstance(first_elem, np.ndarray) and first_elem.shape == (2,):
                is_2d = True

        if is_2d:
            padded_values = torch.zeros(batch_size, max_len_in_batch, 2, dtype=torch.float32, device=device)

            for i, (value, length) in enumerate(zip(all_values, all_lengths)):
                if length > 0:
                    if isinstance(value, torch.Tensor):
                        tensor_val = value.to(torch.float32)
                    elif isinstance(value, np.ndarray):
                        tensor_val = torch.from_numpy(value.astype(np.float32))
                    else:
                        tensor_val = torch.tensor(value, dtype=torch.float32)

                    if tensor_val.dim() == 1:
                        # _curve_pairs reshapes flat curves; what is left is unusable
                        _warn("metadata", f"{key} cannot be reshaped to a 2-D curve; it is skipped", "pass a (length, 2) curve.", MetadataWarning)
                        continue

                    padded_values[i, :length, :] = tensor_val[:length]
        else:
            padded_values = torch.zeros(batch_size, max_len_in_batch, dtype=torch.float32, device=device)

            for i, (value, length) in enumerate(zip(all_values, all_lengths)):
                if length > 0:
                    if isinstance(value, torch.Tensor):
                        tensor_val = value.to(torch.float32).flatten()
                    elif isinstance(value, np.ndarray):
                        tensor_val = torch.from_numpy(value.astype(np.float32)).flatten()
                    else:
                        tensor_val = torch.tensor(value, dtype=torch.float32).flatten()

                    padded_values[i, :length] = tensor_val[:length]

        lengths_tensor = torch.tensor(all_lengths, dtype=torch.int64, device=device)

        return {
            'values': padded_values,
            'lengths': lengths_tensor
        }

    def _encode_fixed_size_field(
        self,
        key: str,
        metadata_list: List[Dict[str, Any]],
        field_schema: Optional[MetadataFieldSchema],
        batch_size: int,
        device: torch.device
    ) -> torch.Tensor:
        """Encode a fixed-size field as a (B, ...) float32 tensor (int64 for an int64 schema field), or a
        per-image list if shapes differ."""
        values = []
        for metadata in metadata_list:
            value = metadata.get(key, None)

            if value is None and field_schema:
                value = field_schema.default_value

            if value is None:
                if field_schema and field_schema.shape:
                    value = np.zeros(field_schema.shape)
                else:
                    value = 0.0
            else:
                value = convert_to_float(value)

            values.append(value)

        try:
            if all(isinstance(v, torch.Tensor) for v in values):
                # Tensors stay tensors so gradients flow through the stack.
                rows = [v.to(device=device, dtype=torch.float32) for v in values]
                tensor = torch.stack(rows)
                if tensor.dim() == 1:
                    tensor = tensor.unsqueeze(-1)
            elif isinstance(values[0], (int, float)):
                tensor = torch.tensor(values, dtype=torch.float32, device=device)
                if tensor.dim() == 1:
                    tensor = tensor.unsqueeze(-1)
            elif isinstance(values[0], (list, tuple)):
                np_values = np.array(values, dtype=np.float32)
                tensor = torch.from_numpy(np_values).to(device)
            elif isinstance(values[0], np.ndarray):
                stacked = np.stack(values, axis=0).astype(np.float32)
                tensor = torch.from_numpy(stacked).to(device)
            else:
                tensor = torch.tensor(values, dtype=torch.float32, device=device)
        except Exception:
            # Shapes differ across the batch; zero-filling would corrupt the values, so keep a per-image list.
            if field_schema is not None:
                _warn("metadata", f"field '{key}' has a different shape in some images of the batch (expected when "
                      "the images come from cameras with different sensor layouts); it is kept as a per-image list",
                      "to get one tensor, batch images of the same sensor layout.", MetadataWarning)
            return list(values)

        if field_schema is not None and field_schema.dtype == 'int64':
            tensor = tensor.to(torch.int64)       # integer fields (orientation); float32 holds them exactly
        return tensor

    def _detect_uniformity(
        self,
        encoded: Dict[str, Any],
        metadata_list: List[Dict[str, Any]],
    ) -> Dict[str, bool]:
        """Per key: whether all batch items hold identical values."""
        if len(metadata_list) <= 1:
            return {key: True for key in encoded}

        # Same dict repeated, e.g. [meta] * N
        first = metadata_list[0]
        if all(d is first for d in metadata_list):
            return {key: True for key in encoded}

        uniform: Dict[str, bool] = {}
        for key, value in encoded.items():
            uniform[key] = self._check_key_uniform(value)

        return uniform

    @staticmethod
    def _check_key_uniform(value: Any) -> bool:
        """Whether one encoded value is identical across the batch."""
        if isinstance(value, torch.Tensor):
            if value.shape[0] <= 1:
                return True
            return torch.all(value[0:1] == value).item()
        elif isinstance(value, dict):
            # variable-length: lengths first, then the valid part of the values
            lengths = value.get('lengths')
            if lengths is not None and lengths.shape[0] > 1:
                if not torch.all(lengths[0:1] == lengths).item():
                    return False
            values_tensor = value.get('values')
            if values_tensor is not None and values_tensor.shape[0] > 1:
                length = lengths[0].item() if lengths is not None else values_tensor.shape[1]
                if length == 0:
                    return True
                return torch.all(values_tensor[0:1, :length] == values_tensor[:, :length]).item()
            return True
        elif isinstance(value, list):
            if len(value) <= 1:
                return True
            if all(v is value[0] for v in value):
                return True
            return False
        return False

