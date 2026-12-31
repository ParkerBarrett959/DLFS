import numpy as np
from ..engine import Tensor
from .module import Module
from ...utils.im2col import im2col


class Conv2d(Module):
    """Representation of a 2D convolutional neural net layer. The implementation uses generalized matrix multiplication operations for efficiency."""

    def __init__(
        self,
        channels_in: int,
        channels_out: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        # random initial weights and zero bias
        # weight matrix is output channels x input channels x kernel size x kernel size
        # bias is a scalar per output channel
        self.W = Tensor(
            np.random.randn(channels_out, channels_in, kernel_size, kernel_size)
            * np.sqrt(2.0 / (channels_in * kernel_size * kernel_size))
        )
        self.b = Tensor(np.zeros((1, channels_out)))

        # set convolution parameters
        self.channels_in = channels_in
        self.channels_out = channels_out
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, X: Tensor) -> Tensor:
        # unfold input
        X_unfolded = im2col(
            X, kernel_size=self.kernel_size, padding=self.padding, stride=self.stride
        )
        batch_size, _, locations = X_unfolded.data.shape
        H_out = (
            X.data.shape[2] + 2 * self.padding - self.kernel_size
        ) // self.stride + 1
        W_out = (
            X.data.shape[3] + 2 * self.padding - self.kernel_size
        ) // self.stride + 1

        # flatten kernels where each row in matrix is a kernel
        weights = self.W.data.reshape(self.channels_out, -1)
        X_unfolded_data = X_unfolded.data

        # matrix multiplication and add bias
        output_data = (
            np.einsum("oc,ncl->nol", weights, X_unfolded_data)
            + self.b.data.T[:, :, None]
        )
        output = Tensor(
            output_data.reshape(batch_size, self.channels_out, H_out, W_out),
            (X_unfolded, self.W, self.b),
        )

        # backward pass function
        def _backward():
            grad = output.grad.reshape(batch_size, self.channels_out, locations)

            patches.grad += np.einsum("oc,nol->ncl", weights, grad)
            self.W.grad += np.einsum("nol,ncl->oc", grad, X_unfolded_data).reshape(
                self.W.shape
            )
            self.b.grad += grad.sum(axis=(0, 2), keepdims=False).reshape(1, -1)

        output._backward = _backward
        return output

    def parameters(self):
        return [self.W, self.b]
