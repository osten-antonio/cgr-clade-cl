from pathlib import Path

import numpy as np
import torch
import torchvision

from torchvision.models.vision_transformer import VisionTransformer


class ViTS(VisionTransformer):
    def __init__(self, num_classes=10, positional=False, image_size=64, patch_size=16):
        super().__init__(
            image_size=image_size,
            patch_size=patch_size,
            num_layers=12,
            num_heads=6,
            hidden_dim=384,
            mlp_dim=1536,
            num_classes=num_classes
        )
        # adapt patchify conv to accept 1 or 5 channels
        self.conv_proj = torch.nn.Conv2d(
            5 if positional else 1,
            384, kernel_size=patch_size, stride=patch_size,
        )

if __name__ == "__main__":
    SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"
    fcgr = torch.from_numpy(np.load(SAMPLE_DIR / "fcgr.npy"))
    pfcgr = torch.from_numpy(np.load(SAMPLE_DIR / "pfcgr.npy"))

    m_fcgr = ViTS(num_classes=10, positional=False)
    m_pfcgr = ViTS(num_classes=10, positional=True)

    print(f"trainable parameters: {sum(p.numel() for p in m_fcgr.parameters() if p.requires_grad)}")
    print(f"trainable parameters: {sum(p.numel() for p in m_pfcgr.parameters() if p.requires_grad)}")
    
    with torch.no_grad():
        out_fcgr = m_fcgr(fcgr)
        out_pfcgr = m_pfcgr(pfcgr)

    print("FCGR in:", tuple(fcgr.shape), ", out:", tuple(out_fcgr.shape))
    print("PFCGR in:", tuple(pfcgr.shape), ", out:", tuple(out_pfcgr.shape))
