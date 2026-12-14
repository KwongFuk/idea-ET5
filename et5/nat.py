"""Dense neighborhood attention (NAT) in plain PyTorch.

Only noncausal dilation1, odd square windows, no relative position bias.
Boundary windows shift inward as in the official v0.17.5 CUDA definition:
https://github.com/SHI-Labs/NATTEN/blob/v0.17.5/csrc/include/natten/cuda/naive/natten_commons.cuh
"""
import torch


def neighbors(height,width,kernel_size,device):
    if kernel_size<1 or kernel_size%2!=1 or min(height,width)<kernel_size:
        raise ValueError('Unsupported NAT geometry')
    row=torch.arange(height,device=device);col=torch.arange(width,device=device)
    start_row=(row-kernel_size//2).clamp(0,height-kernel_size)
    start_col=(col-kernel_size//2).clamp(0,width-kernel_size)
    offsets=torch.arange(kernel_size,device=device)
    rr=start_row[:,None]+offsets[None,:]
    cc=start_col[:,None]+offsets[None,:]
    return (rr[:,None,:,None]*width+cc[None,:,None,:]).reshape(height*width,kernel_size**2)


def dense_qk(query,key,kernel_size,dilation=1):
    if dilation!=1 or query.shape!=key.shape:raise ValueError('Reference supports matching q/k and dilation1')
    batch,heads,height,width,dim=query.shape
    index=neighbors(height,width,kernel_size,query.device)
    local_keys=key.reshape(batch,heads,height*width,dim)[:,:,index,:]
    return (query.reshape(batch,heads,height*width,1,dim)*local_keys).sum(-1).reshape(batch,heads,height,width,-1)


def dense_av(attention,value,kernel_size,dilation=1):
    if dilation!=1:raise ValueError('Reference supports dilation1 only')
    batch,heads,height,width,dim=value.shape
    if attention.shape!=(batch,heads,height,width,kernel_size**2):raise ValueError('Attention shape mismatch')
    index=neighbors(height,width,kernel_size,value.device)
    local_values=value.reshape(batch,heads,height*width,dim)[:,:,index,:]
    return (attention.reshape(batch,heads,height*width,kernel_size**2,1)*local_values).sum(-2).reshape_as(value)
