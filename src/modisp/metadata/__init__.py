"""Metadata extraction, encoding and batching.

exif parses the file, fields/dng compute fields lazily, encoder/batch build the Metadata the pipeline
reads.
"""

from .extractor import MetadataExtractor
from .derived import compute_dependant_metadata
from .encoder import MetadataEncoder
from .batch import Metadata
from .learnable import LEARNABLE_FIELDS, LearnableMetadata
from .collator import MetadataCollator
from .schema import MetadataSchema, MetadataFieldSchema
from .dng import DNGFile, extract_metadata, dump_metadata
from .fields import (
    available_metadata_fields,
    field_dependencies,
    resolve_requirements,
    FieldSpec,
    FIELD_REGISTRY,
)
from .workers import resolve_num_workers

__all__ = [
    'MetadataFieldSchema',
    'MetadataSchema',
    'MetadataExtractor',
    'MetadataEncoder',
    'Metadata',
    'LEARNABLE_FIELDS',
    'LearnableMetadata',
    'MetadataCollator',
    'compute_dependant_metadata',
    'DNGFile',
    'extract_metadata',
    'dump_metadata',
    'available_metadata_fields',
    'field_dependencies',
    'resolve_requirements',
    'FieldSpec',
    'FIELD_REGISTRY',
    'resolve_num_workers',
]
