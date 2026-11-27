import argparse
import numpy as np
from chaos_image_encryption.fractional import solve_gl, DivergenceError
from chaos_image_encryption.systems import chen10_rhs, CHEN10_X0, CHEN10_ORDER

p=argparse.ArgumentParser()
p.add_argument("--duration",type=float,default=5.0)
p.add_argument("--h",type=float,default=0.001)
p.add_argument("--max-abs",type=float,default=1e12)
args=p.parse_args()
steps=round(args.duration/args.h)
try:
    states=solve_gl(chen10_rhs,CHEN10_X0,CHEN10_ORDER,h=args.h,
                    n_steps=steps,max_abs=args.max_abs,progress_every=max(1,steps//20))
    print("Completed duration:",args.duration)
    print("Maximum absolute state:",np.max(np.abs(states)))
    print("Final state:",states[-1])
    np.save("chen10_trajectory.npy",states)
except DivergenceError as exc:
    print("DIVERGENCE:",exc)
    raise SystemExit(2)
