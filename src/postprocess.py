"""Phase 2 ★ pixel-art cleanup, applied AFTER the generator (no training needed).

Images are (..., 4 channels RGBA, H, W) in [-1, 1]; alpha is channel 3.

1. alpha_cleanup : every pixel becomes fully opaque or fully transparent (alpha >= 0 -> opaque).
                   Transparent pixels become all -1, like the transparent pixels of the real sprites.
2. palette_snap  : the colours of a character come from its GIVEN views. Every opaque pixel of the
                   drawing is moved to the nearest of those colours, so no new in-between colours remain.
"""
import torch


def alpha_cleanup(img):
    """img (..., 4, H, W) in [-1, 1] -> same shape, alpha only -1 or 1, transparent pixels all -1."""
    opaque = img[..., 3:4, :, :] >= 0
    rgb = torch.where(opaque, img[..., :3, :, :], torch.full_like(img[..., :3, :, :], -1.0))
    alpha = torch.where(opaque, torch.ones_like(opaque, dtype=img.dtype), torch.full_like(opaque, -1.0, dtype=img.dtype))
    return torch.cat([rgb, alpha], dim=-3)


def palette_of(views):
    """views (k, 4, H, W) -> unique RGB colours of their opaque pixels, (P, 3)."""
    rgb = views[:, :3].permute(0, 2, 3, 1).reshape(-1, 3)
    opaque = views[:, 3].reshape(-1) >= 0
    return torch.unique(rgb[opaque], dim=0)


@torch.no_grad()
def palette_snap(fakes, views, keep, device="cuda"):
    """fakes (N, T, 4, H, W): drawing of target t for character i.
    views (N, V, 4, H, W): the real views.  keep (N, T, V): 1 = view v was given when drawing target t.
    Returns alpha-cleaned + palette-snapped fakes (on the CPU)."""
    out = alpha_cleanup(fakes.to(device))
    views, keep = views.to(device), keep.to(device).bool()
    n, n_t = out.shape[:2]
    for i in range(n):
        for t in range(n_t):
            pal = palette_of(views[i][keep[i, t]])
            if len(pal) == 0:
                continue
            img = out[i, t]                                     # (4, H, W)
            m = img[3] >= 0                                     # opaque pixels (H, W)
            if not m.any():
                continue
            rgb = img[:3].permute(1, 2, 0)                      # (H, W, 3) view into out
            px = rgb[m]                                         # (P, 3)
            # exact distances: the fast matrix-multiply mode of cdist has rounding errors (job 19702)
            d = torch.cdist(px, pal, compute_mode="donot_use_mm_for_euclid_dist")
            rgb[m] = pal[d.argmin(dim=1)]
    return out.cpu()
