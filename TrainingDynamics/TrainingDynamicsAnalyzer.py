from functools import cached_property
from typing import Callable, Dict, Any
from train import TrainingLogger
from utils import to_numpy
import torch, numpy as np
import importlib
import inspect

class DynamicsAnalyzer: 

    """
    Lazy container for carrying out analyses post training:

        -- Common quantities are cached properties, computed once at outset
        and pushed to the cache (lazy evaluation)
        -- Can add and handle arbitrary callables and execute on the stuff in logger
        Advantages:
            1. cached_properties are compute ONCE upon first access and then cached,
            which is vital for long training runs or with many cached properties
            2. We can define the properties agnostically. For instance, we can define
            both a cached_property for n, m, w_rec at the same time. Unless we try 
            and access the wrong parameters for a given model, we never compute and
            never cache them. SWEET!

        --Allows registry directly from module functions, i.e. define functions in 
        a separate python module. You can register a subset manually, or register ALL
        OF THEM via inspect. PRETTY COOL!

    """

    def __init__(self, logger):

        self.logger = logger
        self._callables: Dict[str, Callable] = {}
        self._results: Dict[str, Any] = {}

    @staticmethod 
    def to_numpy(x):
        return to_numpy(x)
    
    # We start by caching some properties we usually need. These can be removed
    # in favour of dynamical property calls via 'add' for performance. 
    # but it's just nicer not to have to manually define everything every time you 
    # create an Analyzer object. Another top(!) advantage is that we can define
    # properties agnostically (i.e.)

    @cached_property
    def epochs(self):
        
        return np.asarray(
            self.logger.epochs
        )

    @cached_property
    def params(self):
        return self.logger["params"]
    
    @cached_property
    def gradients(self):
        return self.logger["grads"]

    @cached_property
    def W_in(self):
        return np.stack([
            self.to_numpy(
                param["w_in"]
            )
            for param in self.params
        ])
    
    @cached_property
    def W_rec(self):
        return np.stack([
            self.to_numpy(
                param["w_rec"]
            )
            for param in self.params
        ])
    
    # low-rank 
    @cached_property
    def M(self):
        return np.stack([
            self.to_numpy(
                param["m"]
            )
            for param in self.params
        ])
    @cached_property
    def N(self):
        return np.stack([
            self.to_numpy(
                param["n"]
            )
            for param in self.params
        ])
        
    @cached_property
    def W_out(self):
        return np.stack([
            self.to_numpy(
                param["w_out"]
            )
            for param in self.params
        ])
    
    @cached_property 
    def W_in_scale(self):
        return self.to_numpy(
            self.params[0]["w_in_scale"]
        )
    
    @cached_property
    def dW_in(self):
        return self.W_in - self.W_in[0]
    
    @cached_property
    def dW_rec(self):
        return self.W_rec - self.W_rec[0]

    @cached_property
    def dW_out(self):
        return self.W_out - self.W_out[0]

    @cached_property
    def rec_svd(self):

        Us = []
        Ss = []
        Vs = []

        for dW in self.dW_rec:
             
            U, S, Vt = np.linalg.svd(
                dW,
                full_matrices=False
            )

            Us.append(U)
            Ss.append(S)
            Vs.append(Vt.T)

        return {
            "U": np.stack(Us),
            "S": np.stack(Ss),
            "V": np.stack(Vs)
        }
        
    @cached_property
    def rec_singular_values(self):
        return self.rec_svd["S"]
    
    @cached_property 
    def rec_U(self):
        return self.rec_svd["U"]
    
    @cached_property
    def rec_V(self):
        return self.rec_svd["V"]
    
    def __getitem__(self, name):
        if name not in self._results:
            try:
                self.execute(name)
            except Exception as e:
                print(e)
        return self._results[name]

    #self registry: allow adding arbitrary functions to _calllables
    def add(
            self,
            name: str,
            fn: Callable,
            overwrite: bool = False
        ):

        if name in self._callables and not overwrite:
            raise KeyError(
                f"{name} already registered and can't be overwritten"
                )
        
        self._callables[name] = fn
        #In case of overwrite, flush old results from _results
        self._results.pop(name, None)
        return self
    

    def remove(self, name):

        self._callables.pop(name, None)
        self._results.pop(name, None)

        return self
    
    def execute(self, name, force=False):

        """
        runs a given callable, overwriting previous results only if force is True
        """

        if name in self._results and not force:
            return self._results[name]
        
        if name not in self._callables:
            raise KeyError(
                f"{name} not a registered function"
            )
        
        result =  self._callables[name](self)
        self._results[name] = result

        return result
    
    def register_module(self, module_name):
      module = importlib.import_module(module_name)
      for name, fn in inspect.getmembers(module, inspect.isfunction):
          # shadow private functions
          if fn.__module__ == module.__name__ and not name.startswith("_"):
              self.add(name, fn, overwrite=True)

    def remove_module(self, module_name):
        module = importlib.import_module(module_name)
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            if fn.__module__ == module.__name__ and not name.startswith("_"):
                self.remove(name)
    

        
    


             
    




