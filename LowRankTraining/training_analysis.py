from TrainingDynamics.TrainingDynamicsAnalyzer import DynamicsAnalyzer
from LowRankTraining.helpers import *
import numpy as np # type: ignore

def Basis(analyzer: DynamicsAnalyzer, keep_mean=False):
    """
    reimplementation of the function from helpers, but
    fit to analyzers
    """
    M = analyzer.M[-1]
    I = analyzer.W_in_scale * analyzer.W_in[-1]
    return np.concatenate([
        M,
        I.T,
        *([np.ones((M.shape[0 ], 1), dtype=M.dtype)] if not keep_mean else [])
        ], axis=1)

def N_orth(analyzer: DynamicsAnalyzer):
    return np.stack([residual(n[2:].T, analyzer["Basis"]).T
                     for n in analyzer.N])

def N_par(analyzer: DynamicsAnalyzer):
    try:
        n_orth = analyzer["N_orth"]

    except Exception as e:
        print(e)

    return analyzer.N[:,2:,:] - n_orth


def N3_norms(analyzer: DynamicsAnalyzer):
    
    try:
        n3_orth = analyzer["N3_orth"]
        n_par = analyzer["N3_par"]
    except Exception as e:
        print(e)

    num_neurons = analyzer.N.shape[2]
    raw_norm = norms(analyzer.N) / np.sqrt(num_neurons)
    orth_norm = norms(analyzer["N3_orth"]) / np.sqrt(num_neurons)
    par_norm = norms(analyzer["N3_par"]) / np.sqrt(num_neurons)

    return dict(
        raw=raw_norm,
        orth=orth_norm,
        par=par_norm
    ) 
    
def SCI(analyzer: DynamicsAnalyzer):
    I = analyzer.W_in_scale * analyzer.W_in[-1]
    return sci(I)

def Groups(analyzer: DynamicsAnalyzer, num_groups=5):
    """
    group neurons by SCI, splits into quantiles
    """
    return np.array_split(
                np.argsort(
                    analyzer["SCI"].ravel()
                ), num_groups
                )

def Fit(analyzer: DynamicsAnalyzer):

    """
    fits the orthogonal direction against LC * SCI, i.e.:
    n3_orth = (a * m_1 + b * m_2) * [I_1 - I_2]

    NOTE: for rank > 3 n3_orth is a direction that lies in the span
    of the orthogonal components of the extra directions, e.g.
    n*_orth = c1 n3_orth + c2 n4_orth ...

    In that case we first need to find that direction
    """
    

    regression_features = (
        analyzer.M[:, :2] * analyzer["SCI"][:, None]
    )
    basis = analyzer["Basis"]

    regression_features -= basis @ np.linalg.lstsq(
        basis, regression_features, rcond=None
    )[0]

    
    # Span of the two new orthogonal directions
    residuals = np.column_stack([
        analyzer["N3_orth"][-1],
        analyzer["N4_orth"][-1]
    ])

    # Orthonormalize both spaces
    Qn, _ = np.linalg.qr(residuals)
    Qx, _ = np.linalg.qr(regression_features)

    # Find their maximally aligned directions
    U, s, Vh = np.linalg.svd(
        Qn.T @ Qx, full_matrices=False
    )

    # Extract the coefficients c3, c4
    cs = np.linalg.lstsq(
        residuals, Qn @ U[:, 0], rcond=None
    )[0]
    cs /= np.linalg.norm(cs)

    n_orth = residuals @ cs

    # Proceed exactly as in rank 3
    ks = np.linalg.lstsq(
        regression_features, n_orth, rcond=None
    )[0]
    ks /= np.linalg.norm(ks)

    fit = analyzer.M[:, :2] @ ks
    alignment = n_orth * fit

    return fit, alignment, cs

def Fit(analyzer: DynamicsAnalyzer):

    """
    fits the orthogonal direction against LC * SCI, i.e.:
    n3_orth = (a * m_1 + b * m_2) * [I_1 - I_2]
    """

    regression_features = analyzer.M[:,:2] * analyzer["SCI"][:, None]
    basis = analyzer["Basis"]
    regression_features -= basis @ np.linalg.lstsq( 
                                        basis,
                                        regression_features,
                                        rcond=None
                                        )[0]
    
    ks = np.linalg.lstsq(regression_features, 
                         analyzer["N3_orth"][-1],
                         rcond=None
                         )[0]
    ks /= np.linalg.norm(ks)
    fit = analyzer.M[:, :2] @ ks
    alignment = analyzer["N3_orth"][-1] * fit

    return fit, alignment