"""Which runtime optimizations are active (the ``active`` part of ``modisp.options.status()``).

Each entry asks the predicate the code itself uses. With ``MODISP_OPTIMIZE_RUNTIME=0`` (or
``modisp.options.optimize_runtime = False``) every entry is False.

Not listed: gradient checkpointing and the GPU-to-CPU fallback, which are behavior switches, not
optimizations.
"""
from typing import Dict

import torch

from . import STRIP_WORKERS, optimize_runtime, use_strips


def optimization_status() -> Dict[str, bool]:
    from ..crops import planner
    from ..metadata.extractor import memory_cache_enabled
    from ..metadata.fields import header_peek_enabled
    from ..modules.kernels.lut_utils import fast_lut_enabled
    from ..modules.standard.opcodes import warp_rectilinear as warp

    on = optimize_runtime()
    return {
        'plan_cache_and_descriptors': not planner._plan_exact(),
        'no_opcode_fast_path': not planner._plan_exact(),            # part of the descriptor walk
        'warp_source_bound_cache': warp.source_bound_enabled() and not planner._warp_exact(),
        'warp_true_extent_resample': not warp.resample_full(),
        'warp_vectorised_weight_table': warp.vectorised_weight_table(),
        'metadata_memory_cache': memory_cache_enabled(),
        'header_peek_fast_path': header_peek_enabled(),
        'row_strips': use_strips(torch.zeros(1)),
        'strip_worker_threads': STRIP_WORKERS and on,
        'decode_prefetch_thread': on,
        'compiled_stage_fusion': on,
        'malloc_tuning': on,
        'camera_identity_cache': on,
        'demosaic_role_and_parity_tables': on,
        'hsv_lut_fast_kernel': fast_lut_enabled(),   # index_select lookups, in-place temporaries
        'renderer_runtime_defaults': on,     # ISPRenderer: allocator, pinning, worker split, fusion
    }
