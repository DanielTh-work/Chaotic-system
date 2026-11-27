"""Basic image-encryption evaluation metrics (not a security proof)."""
import numpy as np
def entropy(image):
    a=np.asarray(image,dtype=np.uint8).reshape(-1)
    counts=np.bincount(a,minlength=256).astype(float)
    p=counts[counts>0]/a.size
    return float(-(p*np.log2(p)).sum())
def correlation_adjacent(image, axis=1):
    a=np.asarray(image,dtype=np.float64)
    if a.ndim==3: a=a.mean(axis=2)
    if axis==1: x,y=a[:,:-1].ravel(),a[:,1:].ravel()
    else: x,y=a[:-1,:].ravel(),a[1:,:].ravel()
    if x.size<2 or x.std()==0 or y.std()==0: return float("nan")
    return float(np.corrcoef(x,y)[0,1])
def npcr_uaci(a,b):
    a=np.asarray(a,dtype=np.uint8); b=np.asarray(b,dtype=np.uint8)
    if a.shape!=b.shape: raise ValueError("Images must have same shape")
    return float(np.mean(a!=b)*100), float(np.mean(np.abs(a.astype(float)-b.astype(float))/255)*100)
