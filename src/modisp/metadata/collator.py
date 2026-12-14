"""MetadataCollator: DataLoader collate function for (image, metadata) pairs."""

from typing import Dict, List, Any, Optional, Tuple

import torch

from .encoder import MetadataEncoder
from .batch import Metadata
    
class MetadataCollator:
    """DataLoader collate function: stacks images and encodes the metadata dicts."""

    def __init__(self, encoder: Optional[MetadataEncoder] = None, device: Optional[torch.device] = None):
        self.encoder = encoder or MetadataEncoder()

        self.device = device or torch.device('cpu')

    def __call__(self, batch: List[Tuple[torch.Tensor, Dict[str, Any]]]) -> Tuple[torch.Tensor, Metadata]:
        images = []
        metadata_list = []

        for image, metadata in batch:
            images.append(image)
            metadata_list.append(metadata)
        
        batched_images = torch.stack(images)
        if self.device:
            batched_images = batched_images.to(self.device)

        metadata_batch = self.encoder.encode_batch(metadata_list, device=self.device)

        return batched_images, metadata_batch


    