"""Losses of the replica (Phase 1): copied term by term from the authors' training code.

Source (MIT licence): fegemo/mdigan-characters, model.py -> MDIGANModel.generator_loss /
discriminator_loss. That is the code that trained the published model we calibrated against in
Phase 0. The weights (lambdas) are the README's values for the paper:
    --lambda-l1 100   --lambda-l1-backward 10   --lambda-ssim 10   --lambda-domain 10

Words used below (d = 4 directions, B = batch size):
    forward  : the generator draws the missing view (the "fake") from the other views.   B images
    backward : the "cycle". The fake is put back in its seat, and every view (all d of them) is
               drawn again from the other three. These are the "cycled" images.        B * d images
    source   : the real views of the batch.                                             B * d images
    keep     : (B, d) 1 = this view was given to the generator, 0 = it was the target or was
               dropped by input dropout. Only kept views are compared in the cycle losses,
               because a view the generator never saw is not "reconstructed".

Kept exactly as the authors wrote it, even where it looks odd (so our replica is a fair copy):
    - the cycle L1 is SUMMED over the d views of a character (then averaged over the batch)
    - the cycle SSIM loss is SUMMED over all B * d cycled images; views that are not kept get
      ssim 0, i.e. a constant -log(0.5) that gives no gradient
    - only the cycle SSIM is in the total (the forward SSIM is computed but only logged)
    - adversarial and direction losses are weighted (forward + d * backward) / (d + 1)
"""
import torch
import torch.nn.functional as F

LAMBDAS = dict(l1=100.0, l1_backward=10.0, ssim=10.0, domain=10.0, adversarial=1.0)


# --------------------------------------------------------------------------------------------------
# SSIM, the same numbers as tf.image.ssim(x + 1, y + 1, max_val=2)
# --------------------------------------------------------------------------------------------------
_window_cache = {}


def _gaussian_window(channels, device, size=11, sigma=1.5):
    """TF's _fspecial_gauss: 11 x 11 Gaussian (sigma 1.5) that sums to 1, one copy per channel."""
    key = (channels, device, size, sigma)
    if key not in _window_cache:
        coords = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
        g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
        g = g / g.sum()
        w = (g[:, None] * g[None, :])[None, None].repeat(channels, 1, 1, 1)     # (C, 1, 11, 11)
        _window_cache[key] = w
    return _window_cache[key]


def ssim(x, y, max_val=2.0, k1=0.01, k2=0.03):
    """x, y: (N, C, H, W), float. Returns (N,) SSIM per image, like tf.image.ssim:
    Gaussian-weighted local means/variances ('valid' window, no padding, 64 px -> 54 px map),
    SSIM map averaged over the pixels, then over the channels."""
    x, y = x.float(), y.float()
    c = x.shape[1]
    w = _gaussian_window(c, x.device)
    blur = lambda t: F.conv2d(t, w, groups=c)
    c1, c2 = (k1 * max_val) ** 2, (k2 * max_val) ** 2
    mx, my = blur(x), blur(y)
    num0 = 2 * mx * my
    den0 = mx ** 2 + my ** 2
    luminance = (num0 + c1) / (den0 + c1)
    num1 = 2 * blur(x * y)
    den1 = blur(x * x + y * y)
    cs = (num1 - num0 + c2) / (den1 - den0 + c2)
    return (luminance * cs).mean(dim=(2, 3)).mean(dim=1)


# --------------------------------------------------------------------------------------------------
# Generator loss
# --------------------------------------------------------------------------------------------------
def generator_loss(fake_patches, cycled_patches, fake, real, cycled, source, fake_domain, cycled_domain,
                   target, keep, lambdas=LAMBDAS):
    """
    fake_patches   (B, 1, 1, 1)   critic's real/fake score for the forward fakes
    cycled_patches (B*d, 1, 1, 1) critic's score for the cycled images
    fake           (B, C, H, W)   forward fakes;      real (B, C, H, W) the true missing views
    cycled         (B*d, C, H, W) cycled images, order: character 0 views 0..d-1, character 1 ...
    source         (B, d, C, H, W) the real views (not dropped)
    fake_domain    (B, d)   critic's direction logits for the fakes
    cycled_domain  (B*d, d) critic's direction logits for the cycled images
    target         (B,) long  which view was missing
    keep           (B, d) float  1 = view was given to the generator, 0 = target or dropped
    Returns a dict of scalar tensors; "total" is what the generator minimises.
    """
    b, d = source.shape[:2]
    fake, real, cycled, source = fake.float(), real.float(), cycled.float(), source.float()
    cycled_5d = cycled.reshape(source.shape)
    source_4d = source.reshape(cycled.shape)
    keep_1d = keep.reshape(b * d)

    # adversarial (LSGAN): the generator wants the critic to say 1 ("real")
    adv_fw = ((fake_patches.float() - 1) ** 2).mean()
    adv_bw = ((cycled_patches.float() - 1) ** 2).mean() * d
    adversarial = (adv_fw + adv_bw) / (d + 1)

    # L1: forward (fake vs real) and backward (cycled vs source, only kept views, summed over views)
    l1_forward = (real - fake).abs().mean()
    per_image = (source - cycled_5d).abs().mean(dim=(2, 3, 4))                 # (B, d)
    l1_backward = (per_image * keep).sum(dim=1).mean()

    # SSIM: -log((1 + ssim) / 2), 0 when the images are identical
    ssim_fw = ssim(fake + 1, real + 1)
    ssim_bw = ssim(cycled + 1, source_4d + 1) * keep_1d
    ssim_forward = (-torch.log((1 + ssim_fw) / 2)).mean()
    ssim_backward = (-torch.log((1 + ssim_bw) / 2)).sum()
    ssim_logged = (ssim_forward + ssim_backward * d) / (d + 1)

    # direction classification: the critic should recognise the direction that was asked for
    cycled_target = torch.arange(d, device=target.device).repeat(b)
    cls_fw = F.cross_entropy(fake_domain.float(), target)
    cls_bw = F.cross_entropy(cycled_domain.float(), cycled_target) * d
    domain = (cls_fw + cls_bw) / (d + 1)

    total = lambdas["adversarial"] * adversarial \
        + lambdas["l1"] * l1_forward + lambdas["l1_backward"] * l1_backward \
        + lambdas["ssim"] * ssim_backward \
        + lambdas["domain"] * domain
    return dict(total=total, adversarial=adversarial, l1_forward=l1_forward, l1_backward=l1_backward,
                ssim=ssim_logged, domain=domain)


# --------------------------------------------------------------------------------------------------
# Critic (discriminator) loss
# --------------------------------------------------------------------------------------------------
def discriminator_loss(real_patches, fake_patches, source_patches, cycled_patches, source_domain, d,
                       lambdas=LAMBDAS):
    """
    real_patches (B,...)  fake_patches (B,...)  source_patches (B*d,...)  cycled_patches (B*d,...)
    source_domain (B*d, d) direction logits for the real source views (order: views 0..d-1 per character)
    The critic wants: real / source -> 1, fake / cycled -> 0, and to recognise each real view's direction.
    """
    real_l = ((real_patches.float() - 1) ** 2).mean()
    fake_l = (fake_patches.float() ** 2).mean()
    adv_bw = (((source_patches.float() - 1) ** 2).mean() + (cycled_patches.float() ** 2).mean()) * d
    adversarial = (real_l + fake_l + adv_bw) / (d + 1)
    b = source_domain.shape[0] // d
    source_target = torch.arange(d, device=source_domain.device).repeat(b)
    domain = F.cross_entropy(source_domain.float(), source_target)
    total = adversarial + lambdas["domain"] * domain
    return dict(total=total, real=real_l, fake=fake_l, domain=domain)
