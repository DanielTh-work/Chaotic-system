import numpy as np
import matplotlib.pyplot as plt
a=np.load("chen10_trajectory.npy")
t=np.arange(len(a))*0.001
fig,ax=plt.subplots(5,2,figsize=(14,12),sharex=True)
for i,axis in enumerate(ax.flat):
    axis.plot(t,a[:,i],lw=0.6)
    axis.set_title(f"x{i+1}")
    axis.grid(True,alpha=.25)
fig.tight_layout()
fig.savefig("chen10_states.png",dpi=160)
print("Saved chen10_states.png")
