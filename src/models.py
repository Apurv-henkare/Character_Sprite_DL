"""CollaGAN / MDIGAN replica in PyTorch (Phase 1).

Copied layer by layer from the authors' code (fegemo/mdigan-characters, networks.py, MIT licence):
    collagan_affluent_generator(number_of_domains=4, image_size=64, output_channels=4, capacity=4)
    collagan_original_discriminator(number_of_domains=4, image_size=64, output_channels=4)
Their published model summary says: generator 104,887,616 params, discriminator 44,726,272 params.
src/checks/check_model.py checks that our counts are exactly the same.

Shapes (PyTorch is channels-first):
    views   (B, 4 views, 4 channels RGBA, 64, 64) in [-1, 1], the missing view is all zeros
    target  (B,) long, which view to generate: 0 back, 1 left, 2 front, 3 right
    output  (B, 4, 64, 64) in [-1, 1]

How the "4 encoders with separate weights" are built:
    The 4 encoder branches do the same steps, each with its own weights. Instead of 4 separate
    Conv2d layers we use ONE Conv2d with groups=4: group d only sees view d's channels and has its
    own weights. That is mathematically identical to 4 separate convolutions (same parameter count),
    but runs as one GPU call, so it is faster. A nice side effect: the output channels are already
    "branch 0, branch 1, branch 2, branch 3" side by side, which is exactly the concatenation the
    authors do for fusion and for the skip connections.

Small details copied from Keras so the replica behaves the same:
    - InstanceNorm with learnable scale/shift and eps=1e-3 (tensorflow_addons default)
    - LeakyReLU slope 0.3 (Keras default) in the discriminator
    - Glorot-uniform weights, zero biases (Keras default initialisation)
    - The authors put an L2 "kernel_regularizer" on the generator convs, but their custom training
      loop never adds model.losses to the loss, so it has no effect. We leave it out.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_VIEWS = 4
IMAGE_SIZE = 64
CHANNELS = 4          # RGBA

EXPECTED_PARAMS = {"generator": 104_887_616, "discriminator": 44_726_272}


# --------------------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------------------
class ConvBlock(nn.Module):
    """Authors' conv_block: Conv 3x3 (with bias) -> InstanceNorm -> ReLU."""

    def __init__(self, cin, cout, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1, groups=groups)
        self.norm = nn.InstanceNorm2d(cout, affine=True, eps=1e-3)

    def forward(self, x):
        return F.relu(self.norm(self.conv(x)))


def down(cin, cout, groups=1):
    """Authors' downsample: Conv 2x2 stride 2, no bias, no norm, no activation (64->32->16->8->4)."""
    return nn.Conv2d(cin, cout, 2, stride=2, bias=False, groups=groups)


def up(cin, cout):
    """Authors' upsample__: ConvTranspose 2x2 stride 2 with bias (4->8->16->32->64)."""
    return nn.ConvTranspose2d(cin, cout, 2, stride=2)


def make_target_planes(target, size=IMAGE_SIZE, n=N_VIEWS):
    """Target label as 4 image planes: (B,) -> (B, 4, size, size), plane `target` is all 1, others 0.
    Example: target 2 (front) -> planes [0, 0, 1, 0] at every pixel."""
    onehot = F.one_hot(target.long(), n).to(torch.float32)
    return onehot[:, :, None, None].expand(-1, -1, size, size)


# --------------------------------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------------------------------
class Encoder(nn.Module):
    """The 4 encoder branches (separate weights, run together with groups=4).

    Each branch gets one view (4 RGBA channels) + the 4 target planes = 8 channels, and goes
    64 px (64 ch) -> 32 px (128) -> 16 px (256) -> 8 px (512) -> 4 px (1024 ch per branch).
    Returns the skip features at 64/32/16/8 px and the 4 px bottom, each already "concatenated"
    over the 4 branches (channels = 4 x per-branch channels)."""

    def __init__(self, capacity=4, n=N_VIEWS):
        super().__init__()
        f = 64 * capacity // n                 # filters per branch: 64 for capacity 4
        g = n
        self.n = n
        self.level0 = nn.Sequential(ConvBlock(n * (CHANNELS + n), n * f, g), ConvBlock(n * f, n * f, g))
        self.down1 = down(n * f, n * 2 * f, g)
        self.level1 = nn.Sequential(ConvBlock(n * 2 * f, n * 2 * f, g), ConvBlock(n * 2 * f, n * 2 * f, g))
        self.down2 = down(n * 2 * f, n * 4 * f, g)
        self.level2 = nn.Sequential(ConvBlock(n * 4 * f, n * 4 * f, g), ConvBlock(n * 4 * f, n * 4 * f, g))
        self.down3 = down(n * 4 * f, n * 8 * f, g)
        self.level3 = nn.Sequential(ConvBlock(n * 8 * f, n * 8 * f, g), ConvBlock(n * 8 * f, n * 8 * f, g))
        self.down4 = down(n * 8 * f, n * 16 * f, g)
        self.memory_format = torch.contiguous_format     # set by use_channels_last()

    def forward(self, views, target):
        b = views.shape[0]
        planes = make_target_planes(target, views.shape[-1], self.n).to(views.dtype)
        # per view: [RGBA of view d, 4 target planes]  -> channels grouped by view: (B, 4 * 8, 64, 64)
        x = torch.cat([views, planes[:, None].expand(-1, self.n, -1, -1, -1)], dim=2)
        x = x.reshape(b, -1, *views.shape[-2:]).contiguous(memory_format=self.memory_format)
        s0 = self.level0(x)                    # (B, 4*64,  64, 64)
        s1 = self.level1(self.down1(s0))       # (B, 4*128, 32, 32)
        s2 = self.level2(self.down2(s1))       # (B, 4*256, 16, 16)
        s3 = self.level3(self.down3(s2))       # (B, 4*512,  8,  8)
        bottom = self.down4(s3)                # (B, 4*1024, 4,  4)
        return [s0, s1, s2, s3], bottom


class Decoder(nn.Module):
    """Fused bottom (4 px) -> 64 px image. At every size it concatenates [skips of all 4 branches,
    upsampled features] (same order as the authors), then two ConvBlocks. Ends with Conv 1x1 + tanh."""

    def __init__(self, capacity=4, n=N_VIEWS):
        super().__init__()
        f = 64 * capacity // n
        self.fuse = nn.Sequential(ConvBlock(n * 16 * f, 16 * f), ConvBlock(16 * f, 16 * f))   # 4096 -> 1024
        self.up3 = up(16 * f, 8 * f)
        self.dec3 = nn.Sequential(ConvBlock(n * 8 * f + 8 * f, 8 * f), ConvBlock(8 * f, 8 * f))
        self.up2 = up(8 * f, 4 * f)
        self.dec2 = nn.Sequential(ConvBlock(n * 4 * f + 4 * f, 4 * f), ConvBlock(4 * f, 4 * f))
        self.up1 = up(4 * f, 2 * f)
        self.dec1 = nn.Sequential(ConvBlock(n * 2 * f + 2 * f, 2 * f), ConvBlock(2 * f, 2 * f))
        self.up0 = up(2 * f, f)
        self.dec0 = nn.Sequential(ConvBlock(n * f + f, f), ConvBlock(f, f))
        self.out = nn.Conv2d(f, CHANNELS, 1, bias=False)

    def forward(self, skips, bottom):
        s0, s1, s2, s3 = skips
        x = self.fuse(bottom)                                      # (B, 1024, 4, 4)
        x = self.dec3(torch.cat([s3, self.up3(x)], dim=1))         # (B, 512,  8,  8)
        x = self.dec2(torch.cat([s2, self.up2(x)], dim=1))         # (B, 256, 16, 16)
        x = self.dec1(torch.cat([s1, self.up1(x)], dim=1))         # (B, 128, 32, 32)
        x = self.dec0(torch.cat([s0, self.up0(x)], dim=1))         # (B, 64,  64, 64)
        return torch.tanh(self.out(x))                             # (B, 4,   64, 64)


class Generator(nn.Module):
    """CollaGAN "affluent" generator: 4 encoders -> fusion (concatenate) -> decoder with skips.
    Phase 2 adds the switchable upgrades (cross-view attention between encoders and decoder)."""

    def __init__(self, capacity=4):
        super().__init__()
        self.encoder = Encoder(capacity)
        self.decoder = Decoder(capacity)
        keras_init(self)

    def forward(self, views, target):
        skips, bottom = self.encoder(views, target)
        return self.decoder(skips, bottom)


# --------------------------------------------------------------------------------------------------
# Discriminator (critic)
# --------------------------------------------------------------------------------------------------
class Discriminator(nn.Module):
    """CollaGAN critic. Looks at ONE image (B, 4, 64, 64) and answers two questions:
        patches (B, 1, 1, 1): real or fake?   (LSGAN target 1 = real, 0 = fake)
        domain  (B, 4):       which direction is this? (logits for back/left/front/right)
    6 x [Conv 4x4 stride 2, no bias, LeakyReLU 0.3]: 64 px -> 1 px, channels 64 ... 2048."""

    def __init__(self, n=N_VIEWS, base=64):
        super().__init__()
        layers, cin = [], CHANNELS
        for i in range(6):
            cout = base * 2 ** i
            layers += [nn.Conv2d(cin, cout, 4, stride=2, padding=1, bias=False), nn.LeakyReLU(0.3)]
            cin = cout
        self.body = nn.Sequential(*layers)
        self.dropout = nn.Dropout(0.5)
        self.patches = nn.Conv2d(cin, 1, 3, padding=1, bias=False)
        self.domain = nn.Conv2d(cin, n, 1, bias=False)   # kernel = 64 / 2**6 = 1
        self.memory_format = torch.contiguous_format     # set by use_channels_last()
        keras_init(self)

    def forward(self, image):
        x = self.dropout(self.body(image.contiguous(memory_format=self.memory_format)))
        return self.patches(x), self.domain(x).flatten(1)


# --------------------------------------------------------------------------------------------------
# Initialisation like Keras
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def keras_init(module):
    """Glorot-uniform weights computed PER GROUP (so each of the 4 branches is initialised like a
    separate Keras Conv2D), zero biases, InstanceNorm scale 1 / shift 0."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            k = m.kernel_size[0] * m.kernel_size[1]
            cin_g = m.in_channels // m.groups
            cout_g = m.out_channels // m.groups
            bound = math.sqrt(6.0 / (k * (cin_g + cout_g)))
            m.weight.uniform_(-bound, bound)
            if m.bias is not None:
                m.bias.zero_()
        elif isinstance(m, nn.InstanceNorm2d) and m.affine:
            m.weight.fill_(1.0)
            m.bias.zero_()


def use_channels_last(model):
    """Speed option, same maths: store images as (B, H, W, C) in GPU memory instead of (B, C, H, W).
    GPU tensor cores (used by bf16/TF32) prefer this layout, so convolutions usually run faster."""
    model.to(memory_format=torch.channels_last)
    for m in model.modules():
        if hasattr(m, "memory_format"):
            m.memory_format = torch.channels_last
    return model


def count_params(module):
    return sum(p.numel() for p in module.parameters())
