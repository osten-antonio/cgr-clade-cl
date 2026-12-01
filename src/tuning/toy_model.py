import torch
from torch import nn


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


class ToyViT(nn.Module):
    """Small reference attention model for tuning (ViT inductive bias, no conv/pooling)."""

    def __init__(
        self,
        num_clades,
        positional=False,
        in_ch=None,
        image_size=64,
        patch_size=8,
        dim=128,
        depth=4,
        heads=4,
        mlp_dim=512,
    ):
        super().__init__()
        if in_ch is None:
            in_ch = 5 if positional else 1
        if image_size % patch_size != 0:
            raise ValueError(f"image_size ({image_size}) must be divisible by patch_size ({patch_size})")
        num_patches = (image_size // patch_size) ** 2
        self.patch_size = patch_size
        self.patch_embed = nn.Linear(in_ch * patch_size * patch_size, dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_clades)

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.patch_size
        tokens = x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * p * p)
        tokens = self.patch_embed(tokens) + self.pos_embed
        tokens = self.norm(self.encoder(tokens)).mean(dim=1)
        return self.head(tokens)


TOY_MODELS = {"cnn": ToyCNN, "vit": ToyViT}


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from data import demo_batch

    fcgr, pfcgr = demo_batch()
    for name, cls in TOY_MODELS.items():
        for positional, x in ((False, fcgr), (True, pfcgr)):
            m = cls(num_clades=10, positional=positional)
            with torch.no_grad():
                out = m(x)
            params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            print(f"{name} positional={positional}: in {tuple(x.shape)} -> out {tuple(out.shape)}, {params:,} params")
