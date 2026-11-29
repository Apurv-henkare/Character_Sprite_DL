"""Paper-style FID: the SAME computation as the paper's authors, so our numbers are on their scale.

Copied from the authors' code (MIT licence):
    https://github.com/fegemo/multi-domain/blob/main/utility/frechet_inception_distance.py
called from models/side2side_model.py -> report_fid() with images in the model's range [-1, 1].

What it does (kept exactly, on purpose, even where it looks odd):
  - images (N, 64, 64, 4) RGBA in [-1, 1] are cast to float32
  - skimage.transform.resize(image, (299, 299, 3), order=0)  -> also resizes the channel axis 4 -> 3
  - keras inception_v3.preprocess_input (expects 0..255, computes x/127.5 - 1)
    -> values end up in about [-1.008, -0.992]: nearly flat images
  - Keras InceptionV3 (ImageNet weights, include_top=False, avg pooling, 2048 features)
  - Fréchet distance between the two feature sets
This is why the paper's FID numbers are small (1.5 - 8). It is still a consistent ruler, so we use
it ONLY to compare with the paper's tables. Our standard FID (src/metrics.py) is reported as well.

Runs in the separate "tfcalib" environment (TensorFlow). Does not import torch.

Command line (inputs: .npy files of shape (N, 64, 64, 4), float, range [-1, 1]):
    python -m src.paper_fid --real real.npy --fake fake.npy
"""
import argparse
import gc

import numpy as np
from numpy import cov, trace, iscomplexobj, asarray
from scipy.linalg import sqrtm
from skimage.transform import resize

_model = None


def get_model():
    """Keras InceptionV3 exactly as in the authors' code (weights download on first use)."""
    global _model
    if _model is None:
        from tensorflow.keras.applications import InceptionV3
        _model = InceptionV3(include_top=False, pooling="avg", input_shape=(299, 299, 3))
    return _model


def _scale_images(images, new_shape):
    """Verbatim from the authors: resize every image with nearest-neighbour (order 0)."""
    images_list = list()
    for image in images:
        new_image = resize(image, new_shape, 0)
        images_list.append(new_image)
    return asarray(images_list)


def _activations(images, batch_size=136):
    """Authors' preprocessing + Inception features. images: (N, 64, 64, 4) in [-1, 1]."""
    from tensorflow.keras.applications.inception_v3 import preprocess_input
    model = get_model()
    images = np.asarray(images).astype("float32")
    act = np.empty((len(images), 2048))
    for start in range(0, len(images), batch_size):
        end = min(start + batch_size, len(images))
        batch = _scale_images(images[start:end], (299, 299, 3))   # resized per batch to save RAM
        batch = preprocess_input(batch)
        act[start:end] = model.predict(batch, verbose=0)
    gc.collect()
    return act


def _fid_from_activations(act1, act2):
    """Verbatim formula from the authors."""
    mu1, sigma1 = act1.mean(axis=0), cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), cov(act2, rowvar=False)
    ssdiff = np.sum((mu1 - mu2) ** 2.0)
    covmean = sqrtm(sigma1.dot(sigma2))
    if isinstance(covmean, tuple):          # older SciPy may return (matrix, error)
        covmean = covmean[0]
    if iscomplexobj(covmean):
        covmean = covmean.real
    return float(ssdiff + trace(sigma1 + sigma2 - 2.0 * covmean))


def compare(images1, images2):
    """Paper-style FID between two image sets (N, 64, 64, 4) in [-1, 1].
    Same result as the authors' compare(); activations are computed per set, so the two sets
    may have different sizes (the authors' loop assumed equal sizes)."""
    return _fid_from_activations(_activations(images1), _activations(images2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real", required=True)
    p.add_argument("--fake", required=True)
    a = p.parse_args()
    print(f"paper-style FID: {compare(np.load(a.real), np.load(a.fake)):.4f}")


if __name__ == "__main__":
    main()
