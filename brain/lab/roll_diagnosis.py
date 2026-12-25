"""Conditional outcomes of Changsha training branches, excluding the last 8000 walls."""
from pathlib import Path
import json
import sys
import numpy as np
from train_regional import digest,save

def report(folder,out):
    plan=json.loads((folder/'samples.json').read_text())
    blocks=[]
    for name,h in sorted(plan['hashes'].items())[:-16]:
        path=folder/name
        if digest(path)!=h:raise ValueError(name)
        blocks.append(np.fromfile(path,'f').reshape(-1,168))
    a=np.vstack(blocks)
    y=a[:,-8:]
    result={'rows':len(a),'metrics':['net_without_birds','win','high','deal_in','cost_without_birds','self','large_self','other_self']}
    for key,mask in [('all',a[:,0]>-1e10),('close',a[:,0]<.1),('costly',a[:,4]>.02),('safer',a[:,4]<-.02),('chow',a[:,88]!=0),('pung',a[:,89]!=0),('high_up',a[:,74]>.025),('high_down',a[:,74]<-.025)]:
        result[key]={'n':int(mask.sum()),'delta':y[mask].mean(0,dtype='d').tolist()}
    save(out,result)
if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
