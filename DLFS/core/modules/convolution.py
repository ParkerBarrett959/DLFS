import numpy as np
from ..engine import Tensor
from .module import Module
from ..utils.im2col import im2col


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

        # flatten kernels where each row in matrix is a kernel

        # matrix multiplication and add bias

        # reshape output
        return X  # TODO...

    def parameters(self):
        return [self.W, self.b]
