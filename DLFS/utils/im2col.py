from ..core.engine import Tensor
import numpy as np
from numpy.lib.stride_tricks import as_strided


def im2col(X: Tensor, kernel_size: int, stride: int = 1, padding: int = 0) -> Tensor:
    """Unroll BCHW image patches to (B, C * kernel_size**2, H_out * W_out)."""

    # grab underlying data and validate shape
    X_data = X.data
    if X_data.ndim != 4:
        raise ValueError(f"Expected a 4D NCHW input, got shape {X_data.shape}")

    # pad input data
    if padding:
        X_padded = np.pad(
            X_data,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
        )
    else:
        X_padded = X_data

    # get shapes of data and validate
    batch_size, channels_in, H_pad, W_pad = X_padded.shape
    H_out = (H_pad - kernel_size) // stride + 1
    W_out = (W_pad - kernel_size) // stride + 1
    if H_out <= 0 or W_out <= 0:
        raise ValueError("kernel_size does not fit the padded input")

    # get windows using numpy strides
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

    # convert to columns and save as tensor
    cols = windows.transpose(0, 1, 4, 5, 2, 3).reshape(
        batch_size, channels_in * kernel_size * kernel_size, H_out * W_out
    )
    out = Tensor(cols, (X,))

    # define backwards pass function
    def _backward():
        grad_windows = out.grad.reshape(
            batch_size, channels_in, kernel_size, kernel_size, H_out, W_out
        )
        grad_padded = np.zeros_like(X_padded)

        for kernel_row in range(kernel_size):
            for kernel_col in range(kernel_size):
                grad_padded[
                    :,
                    :,
                    kernel_row : kernel_row + stride * H_out : stride,
                    kernel_col : kernel_col + stride * W_out : stride,
                ] += grad_windows[:, :, kernel_row, kernel_col, :, :]

        if padding:
            X.grad += grad_padded[:, :, padding:-padding, padding:-padding]
        else:
            X.grad += grad_padded

    out._backward = _backward
    return out
