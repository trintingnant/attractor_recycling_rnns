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

def N3(analyzer: DynamicsAnalyzer):
    return analyzer.N[:,2,:]

def N3_orth(analyzer: DynamicsAnalyzer):
    # orthogonalize n_3 with against basis
    return np.stack([residual(n[2], analyzer["Basis"])
                     for n in analyzer.N])

def N3_par(analyzer: DynamicsAnalyzer):
    try:
        n_orth = analyzer["N3_orth"]
    except Exception as e:
        print(e)

    return analyzer.N[:,2,:] - n_orth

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
    return np.array_splot(
                np.argsort(
                    analyzer["SCI"]
                ), num_groups
                )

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