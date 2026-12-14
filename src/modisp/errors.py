"""Exceptions MOD-ISP raises on purpose (the warnings are in ``modisp.warnings``)."""


class ModispError(RuntimeError):
    """Base class of the errors MOD-ISP raises itself."""


class ModispMemoryError(ModispError, MemoryError):
    """A render that records gradients ran out of memory.

    Training does not fall back to the CPU or to tiles, so this is raised with options that help."""


class ModispDeviceError(ModispError):
    """A render that records gradients failed on its GPU (unsupported operation or driver error).
    Training does not move to the CPU, so the call stops here."""


class UnknownStageError(KeyError, ModispError):
    """A stage name that is not registered or not in the pipeline. Also a ``KeyError``."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


class MissingMetadataError(KeyError, ModispError):
    """A stage read a metadata field the Metadata does not have. Also a ``KeyError``."""

    def __str__(self):
        return str(self.args[0]) if self.args else ""


class CropError(ModispError, ValueError):
    """A crop or raw window that cannot be placed in its image, such as a tensor smaller than the image
    its metadata describes, passed without ``input_origin``."""


__all__ = ["ModispError", "ModispMemoryError", "ModispDeviceError", "UnknownStageError", "MissingMetadataError",
           "CropError"]
