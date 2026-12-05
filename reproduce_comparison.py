"""Run the primary blockwise structure comparison without shell-specific loops."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
BASE=Path(__file__).resolve().parent
SCRIPTS=BASE/"scripts"
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    if a.smoke:
        import numpy as np
        import torch
        sys.path.insert(0,str(SCRIPTS))
        from c14lib import C14Forward, load_layer, load_inc, make_folds
        from survlib import Grid, INIT, family_weights
        bulk,inc=load_layer(),load_inc()
        assert (len(bulk),len(inc))==(8430,1638)
        fw=C14Forward(); G=fw.G("NH14C",2015)
        assert G.shape==(240,) and np.isfinite(G).all()
        grid=Grid(fw.logk,torch.device("cpu"))
        for fam,start in INIT.items():
            pi,phi=family_weights(torch.tensor([start],dtype=torch.float32),fam,grid)
            assert torch.allclose(pi.sum(),torch.tensor(1.0),atol=1e-5)
            assert torch.allclose(phi.sum(),torch.tensor(1.0),atol=1e-5)
        folds=make_folds(bulk.block2,5,0)
        assert len(set(folds))==5 and bulk.assign(fold=folds).groupby("block2").fold.nunique().max()==1
        print("8430 bulk layers, 1638 incubation records, 7 normalized distributions, 5 disjoint spatial folds.")
    else:
        env=dict(os.environ,NJ="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONUTF8="1")
        script=str(SCRIPTS/"11_equifinality_5fold.py")
        for fold in range(5):
            subprocess.run([sys.executable,script,"--fold",str(fold)],cwd=BASE,env=env,check=True)
        subprocess.run([sys.executable,script,"--merge","1"],cwd=BASE,env=env,check=True)
        subprocess.run([sys.executable,str(SCRIPTS/"structure_sensitivity.py")],cwd=BASE,env=env,check=True)
