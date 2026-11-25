"""Small NumPy/Torch abstraction. Never changes the global torch dtype/device."""
import numpy as np
from contextlib import nullcontext


class Arrays:
    def __init__(self, name):
        if name not in ('numpy','torch'): raise ValueError('backend must be numpy or torch')
        self.name=name;self.torch=None
        if name=='torch':
            try: import torch
            except ImportError as exc: raise ImportError('Install the optional CPU torch dependency') from exc
            self.torch=torch
        self.xp=self.torch if self.torch else np

    def array(self,x):
        if self.torch:
            if isinstance(x,self.torch.Tensor):
                if x.device.type!='cpu' or x.dtype!=self.torch.float64:
                    raise ValueError('Torch inputs must be CPU float64 tensors')
                return x
            return self.torch.tensor(x,dtype=self.torch.float64,device='cpu')
        if hasattr(x,'requires_grad'): raise TypeError('Torch tensors require backend=torch')
        return np.asarray(x,dtype=np.float64)

    def sum(self,x,axis=-1,keep=False):
        return x.sum(dim=axis,keepdim=keep) if self.torch else x.sum(axis=axis,keepdims=keep)

    def stack(self,x,axis=-1):
        return self.torch.stack(x,dim=axis) if self.torch else np.stack(x,axis=axis)

    def clip(self,x,lo,hi):
        return self.torch.clamp(x,min=lo,max=hi) if self.torch else np.clip(x,lo,hi)

    def unit(self,x): return x/self.xp.sqrt(self.sum(x*x,keep=True))
    def detach(self,x): return x.detach() if self.torch else x.copy()
    def no_grad(self): return self.torch.no_grad() if self.torch else nullcontext()
    def numpy(self,x): return x.detach().numpy() if self.torch else np.asarray(x)
