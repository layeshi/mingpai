"""Regress the unbatched scorer against the earlier local binary before testing prefix reuse."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import numpy as np
from train_regional import digest, parse, save
from tune_b15 import CS0, SC0, Sweep

def check(folder, current, previous):
    runner=Sweep(current,folder,1)
    runner.test()
    def run(job):
        rule,first,version,w=job
        def rows(binary):
            data=subprocess.check_output([binary,rule,str(first),'12',version,'base'],input=' '.join(map(str,w)).encode(),timeout=180)
            return np.asarray(parse(data,first,12))[:,:-2]
        a=rows(current)
        b=rows(previous)
        if not np.array_equal(a,b):raise ValueError((job,np.argwhere(a!=b)[0].tolist()))
        return [rule,version,first,len(a)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        result=list(pool.map(run,[(rule,first,policy,w if policy=='balance' else []) for rule,first,w in
        [('cs',181120100,CS0),('sc',180220100,SC0)] for policy in ('B13','B14','balance')]))
    save(folder/'regression.json',dict(binary=digest(current),previous=digest(previous),results=result))
if __name__=='__main__':
    check(Path('build/b15/regress'),Path('build/b15/regional_score'),Path('build/b15v3/regional_score'))
