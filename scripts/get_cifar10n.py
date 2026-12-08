"""Download CIFAR-10 and the CIFAR-10N human labels once (CPU), so the GPU job needs no network."""
import sys

from laser import cifar_lt

x, noisy, clean, *_ = cifar_lt.load_cifar10n(sys.argv[1], "worse")
print("CIFAR10N_OK", len(noisy), f"training images, {(noisy != clean).mean() * 100:.1f}% wrong labels (worse)")
