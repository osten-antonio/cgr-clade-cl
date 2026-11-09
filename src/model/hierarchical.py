from pathlib import Path

import numpy as np
import torch
import torchvision
import torch.nn as nn


class SwinT(nn.Module):
    """Swin-T (randomly initialized, no pretrained weights) adapted for
    FCGR (1 channel) and PFCGR (5 channels) 64x64 images."""
    def __init__(self, num_classes=10, positional=False):
        super(SwinT, self).__init__()
        self.model = torchvision.models.swin_t(weights=None)

        # adapt patchify conv (features[0][0]) to accept 1 or 5 channels
        conv = self.model.features[0][0]
        self.model.features[0][0] = nn.Conv2d(
            5 if positional else 1,
            conv.out_channels, kernel_size=conv.kernel_size, stride=conv.stride,
        )

        self.model.head = nn.Linear(self.model.head.in_features, num_classes)

    def forward(self, x):
        return self.model(x)

if __name__ == "__main__":
    SAMPLE_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"
    fcgr = torch.from_numpy(np.load(SAMPLE_DIR / "fcgr.npy"))
    pfcgr = torch.from_numpy(np.load(SAMPLE_DIR / "pfcgr.npy"))

    m_fcgr = SwinT(num_classes=10, positional=False)
    m_pfcgr = SwinT(num_classes=10, positional=True)

    print(f"trainable parameters: {sum(p.numel() for p in m_fcgr.parameters() if p.requires_grad)}")
    print(f"trainable parameters: {sum(p.numel() for p in m_pfcgr.parameters() if p.requires_grad)}")
    with torch.no_grad():
        out_fcgr = m_fcgr(fcgr)
        out_pfcgr = m_pfcgr(pfcgr)

    print("FCGR in:", tuple(fcgr.shape), ", out:", tuple(out_fcgr.shape))
    print("PFCGR in:", tuple(pfcgr.shape), ", out:", tuple(out_pfcgr.shape))
