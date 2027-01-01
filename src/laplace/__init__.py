"""laplace: unbiased marginal-likelihood estimators for latent Gaussian models.

Layering: sparse_cholesky (linear algebra) -> laplace (proposals and
estimators) -> frontends (mixedjax, GMRF / spatial models).
"""

from .estimators import Marginal, rqmc_u_step, uniforms_to_normals
from .model import LatentGaussianModel
from .proposal import Proposal, build, mode, newton

__all__ = ["LatentGaussianModel", "Marginal", "Proposal", "build", "mode", "newton",
           "rqmc_u_step", "uniforms_to_normals"]
__version__ = "0.1.0"
