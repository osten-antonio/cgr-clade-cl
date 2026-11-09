from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import timm


class CoAtNet0(nn.Module):
    """CoAtNet-0 (randomly initialized, no pretrained weights) adapted for
    FCGR (1 channel) and PFCGR (5 channels) 64x64 images. 
    
    Built via timm; `img_size=64` re-builds the relative-position tables for
    the 64x64 resolution instead of the canonical 224x224.
    """

    def __init__(self, num_classes=10, positional=False):
        super(CoAtNet0, self).__init__()
        self.model = timm.create_model(
            "coatnet_0_224", pretrained=False, img_size=64,
            in_chans=5 if positional else 1, num_classes=num_classes,
        )

    def forward(self, x):
        return self.model(x)

if __name__ == "__main__":
    SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"
    fcgr = torch.from_numpy(np.load(SAMPLE_DIR / "fcgr.npy"))
    pfcgr = torch.from_numpy(np.load(SAMPLE_DIR / "pfcgr.npy"))

    m_fcgr = CoAtNet0(num_classes=10, positional=False)
    m_pfcgr = CoAtNet0(num_classes=10, positional=True)

    print(f"trainable parameters: {sum(p.numel() for p in m_fcgr.parameters() if p.requires_grad)}")
    print(f"trainable parameters: {sum(p.numel() for p in m_pfcgr.parameters() if p.requires_grad)}")
    with torch.no_grad():
        out_fcgr = m_fcgr(fcgr)
        out_pfcgr = m_pfcgr(pfcgr)

    print("FCGR in:", tuple(fcgr.shape), ", out:", tuple(out_fcgr.shape))
    print("PFCGR in:", tuple(pfcgr.shape), ", out:", tuple(out_pfcgr.shape))
