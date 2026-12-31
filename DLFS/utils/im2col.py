from ..core.engine import Tensor
import numpy as np
from numpy.lib.stride_tricks import as_strided


def im2col(X: Tensor, kernel_size: int, stride: int = 1, padding: int = 0) -> Tensor:
    """Unrolls every 3d sliding-window patch of input image to a flattened column of a 2D matrix. This operation is done for every image in the batch, resulting in a 3D output."""
    # extract data from input tensor as numpy array
    X_data = X.data

    # pad image
    if padding > 0:
        X_padded = np.pad(
            X_data,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )
    else:
        X_padded = X_data

    # get output spatial dimensions
    batch_size, channels_in, H_pad, W_pad = X_padded.shape
    H_out = (H_pad - kernel_size) // stride + 1
    W_out = (W_pad - kernel_size) // stride + 1

    # get sliding windows using numpy strides
    stride_b, stride_c, stride_h, stride_w = X_padded.strides
    windows = as_strided(
        X_padded,
        shape=(batch_size, channels_in, H_out, W_out, kernel_size, kernel_size),
        strides=(
            stride_b,
            stride_c,
            stride * stride_h,
            stride * stride_w,
            stride_h,
            stride_w,
        ),
        writeable=False,
    )

    # re-arrange and flatten
    cols = windows.transpose(0, 1, 4, 5, 2, 3).reshape(
        batch_size, channels_in * kernel_size * kernel_size, H_out * W_out
    )
    return Tensor(cols)
