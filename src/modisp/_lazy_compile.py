"""``compiler_disable``: ``torch.compiler.disable`` without importing torch._dynamo at import time.

``@torch.compiler.disable`` imports torch._dynamo as soon as the function is defined, which slows
``import modisp``. Until torch._dynamo is loaded the wrapper calls the function directly. Then every
wrapper is switched to ``torch._dynamo.disable(fn)``, so a compile graph-breaks on it.
"""

import functools
import importlib.abc
import sys
import weakref

_wrappers = weakref.WeakSet()
_MARKERS = ("_torchdynamo_disable", "_torchdynamo_disable_msg", "_torchdynamo_disable_recursive")


def _activate(wrapper) -> None:
    import torch._dynamo as dynamo
    disabled = dynamo.disable(wrapper._modisp_fn)
    wrapper._modisp_call = disabled
    for k in _MARKERS:
        if hasattr(disabled, k):
            setattr(wrapper, k, getattr(disabled, k))
    wrapper._torchdynamo_disable = True


def activate_all() -> None:
    """Switch every registered wrapper to Dynamo's disable. Needs torch._dynamo importable."""
    for w in list(_wrappers):
        if w._modisp_call is w._modisp_fn:
            _activate(w)


def compiler_disable(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return wrapper._modisp_call(*args, **kwargs)
    wrapper._modisp_fn = fn
    wrapper._modisp_call = fn
    _wrappers.add(wrapper)
    if "torch._dynamo" in sys.modules:
        _activate(wrapper)
    else:
        _install_hook()
    return wrapper


class _Hook(importlib.abc.MetaPathFinder):
    """Runs ``activate_all`` right after ``torch._dynamo`` has been imported."""

    def find_spec(self, name, path, target=None):
        if name != "torch._dynamo":
            return None
        sys.meta_path.remove(self)
        import importlib.util
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        exec_module = loader.exec_module

        def run(module, _exec=exec_module):
            _exec(module)
            activate_all()
        loader.exec_module = run
        return spec


_hook = None


def _install_hook() -> None:
    global _hook
    if _hook is None:
        _hook = _Hook()
        sys.meta_path.insert(0, _hook)
