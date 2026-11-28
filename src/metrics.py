"""Scores used to compare models (lower = better for both).

L1  : mean absolute difference between generated and real images, over all pixels and
      all 4 channels (RGBA), on the [-1, 1] scale used by the model and the repo's loss.
FID : Fréchet Inception Distance between a set of generated images and a set of real images.
      - transparent pixels are composited onto WHITE (alpha blending), giving RGB in [0, 1]
      - images are resized 64x64 -> 299x299 inside the standard FID Inception network
        (pytorch-fid, 2048-dim pool features)
      - computed separately for each target direction, then averaged (as in the paper's tables)
"""
import numpy as np
import torch
from pytorch_fid.inception import InceptionV3


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2):
    """Fréchet distance between two Gaussians N(mu1, sigma1), N(mu2, sigma2):
        |mu1 - mu2|^2 + Tr(sigma1) + Tr(sigma2) - 2 * Tr( sqrt(sigma1 @ sigma2) )
    Same formula as pytorch-fid, written here because pytorch-fid 0.3.0 calls
    scipy.linalg.sqrtm(..., disp=False), which SciPy >= 1.16 no longer accepts.
    Tr(sqrt(s1 @ s2)) is computed in a numerically stable way:
        = sum of sqrt(eigenvalues of  A @ s2 @ A),  where A = sqrt(s1)  (both symmetric)."""
    mu1, mu2 = np.atleast_1d(mu1), np.atleast_1d(mu2)
    sigma1, sigma2 = np.atleast_2d(sigma1), np.atleast_2d(sigma2)
    diff = mu1 - mu2
    w, v = np.linalg.eigh(sigma1)
    sqrt_s1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = sqrt_s1 @ sigma2 @ sqrt_s1
    m = (m + m.T) / 2
    tr_covmean = np.sqrt(np.clip(np.linalg.eigvalsh(m), 0, None)).sum()
    return float(diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def l1(generated, real):
    """Both (..., 4, 64, 64) in [-1, 1]. Returns a Python float."""
    return (generated.float() - real.float()).abs().mean().item()


def rgba_to_rgb_on_white(x):
    """(N, 4, H, W) in [-1, 1] -> (N, 3, H, W) RGB in [0, 1], transparent areas white."""
    rgb = (x[:, :3] + 1) / 2
    a = (x[:, 3:4] + 1) / 2
    return (rgb * a + (1 - a)).clamp(0, 1)


class FID:
    """Usage:
        fid = FID(device="cuda")
        score = fid.distance(images_a, images_b)        # tensors (N, 4, 64, 64) in [-1, 1]
    or, to reuse the statistics of the real images:
        real_stats = fid.stats(real_images)
        score = fid.distance_to_stats(generated_images, real_stats)
    """

    def __init__(self, device="cuda", dims=2048, batch_size=250):
        block = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
        # resize_input=True: 64 -> 299;  normalize_input=True: expects [0, 1]
        self.model = InceptionV3([block], resize_input=True, normalize_input=True).to(device).eval()
        self.device = device
        self.batch_size = batch_size

    @torch.no_grad()
    def activations(self, images):
        out = []
        for i in range(0, len(images), self.batch_size):
            batch = rgba_to_rgb_on_white(images[i:i + self.batch_size].to(self.device).float())
            feat = self.model(batch)[0]                     # (B, 2048, 1, 1)
            out.append(feat.squeeze(-1).squeeze(-1).double().cpu())
        return torch.cat(out).numpy()

    def stats(self, images):
        act = self.activations(images)
        return np.mean(act, axis=0), np.cov(act, rowvar=False)

    def distance_to_stats(self, images, stats):
        mu, sigma = self.stats(images)
        return float(calculate_frechet_distance(mu, sigma, *stats))

    def distance(self, images_a, images_b):
        return float(calculate_frechet_distance(*self.stats(images_a), *self.stats(images_b)))
