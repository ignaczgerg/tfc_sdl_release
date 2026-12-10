"""Tanimoto kernel for binary molecular fingerprints (GPy)."""
import numpy as np
from GPy.core.parameterization import Param
from GPy.kern import Kern


class TanimotoKernel(Kern):
    """k(x, x') = variance * <x, x'> / (|x| + |x'| - <x, x'>).

    The variance is kept fixed (its gradient is set to zero), so the kernel
    acts as a fixed-scale similarity measure on the fingerprint dimensions.
    """

    def __init__(self, input_dim, variance=1.0, active_dims=None, name="tanimoto"):
        super().__init__(input_dim, active_dims, name)
        self.variance = Param("variance", variance)
        self.link_parameters(self.variance)

    def K(self, X, X2=None):
        if X2 is None:
            X2 = X
        numerator = np.dot(X, X2.T)
        denom = np.sum(X, axis=1)[:, None] + np.sum(X2, axis=1)[None, :] - numerator
        denom = np.where(denom == 0, 1e-10, denom)
        return self.variance * (numerator / denom)

    def Kdiag(self, X):
        return np.full(X.shape[0], self.variance)

    def update_gradients_full(self, dL_dK, X, X2=None):
        self.variance.gradient = 0.0

    def gradients_X(self, dL_dK, X, X2=None):
        return np.zeros_like(X)

    def to_dict(self):
        input_dict = super()._save_to_input_dict()
        input_dict["class"] = "TanimotoKernel"
        input_dict["variance"] = float(self.variance)
        return input_dict

    @staticmethod
    def from_dict(d):
        return TanimotoKernel(input_dim=d["input_dim"], variance=d["variance"], name=d["name"])
