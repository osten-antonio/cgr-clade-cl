import torch
import torch.nn as nn

def conv_block(in_ch, out_ch):
    """Two rounds of Conv3x3 -> BatchNorm -> ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class ToyCNN(nn.Module):
    """Small reference CNN for CB-loss tuning (not one of the RQ2 architectures).

    in_ch (1 or 5) -> [Conv3x3-BN-ReLU] x2 @ 32  -> MaxPool   (64 -> 32)
                   -> [Conv3x3-BN-ReLU] x2 @ 64  -> MaxPool   (32 -> 16)
                   -> [Conv3x3-BN-ReLU] x2 @ 128 -> MaxPool   (16 -> 8)
                   -> [Conv3x3-BN-ReLU] x2 @ 256 -> GAP -> Linear(num_clades)
    """

    def __init__(self, num_clades, positional=False, in_ch=None):
        super().__init__()
        if in_ch is None:
            in_ch = 5 if positional else 1
        self.features = nn.Sequential(
            conv_block(in_ch, 32),
            nn.MaxPool2d(2),
            conv_block(32, 64),
            nn.MaxPool2d(2),
            conv_block(64, 128),
            nn.MaxPool2d(2),
            conv_block(128, 256),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, num_clades),
        )

    def forward(self, x):
        return self.head(self.features(x))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data.demo_data import demo_batch

    fcgr, pfcgr = demo_batch()
    for positional, x in ((False, fcgr), (True, pfcgr)):
        m = ToyCNN(num_clades=10, positional=positional)
        with torch.no_grad():
            out = m(x)
        params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"positional={positional}: in {tuple(x.shape)} -> out {tuple(out.shape)}, {params:,} params")
