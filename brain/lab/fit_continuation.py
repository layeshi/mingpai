"""Fit a small estimator for evaluating the discard after a hypothetical call or draw."""
import sys
from train_balance import Path, np, fit, save, export, time, digest
import json

FEATURES=[*range(48),114,115,116,117,118,119,120,121,143,144,145,150,151,152,164,165]
def run(folder,out,stage):
    start=time.monotonic()
    out.mkdir(exist_ok=False,parents=True)
    hashes=json.loads((folder/'samples.json').read_text())['hashes']
    files=sorted(hashes)
    def read(names):
        parts=[]
        for name in names:
            path=folder/name
            if digest(path)!=hashes[name]:raise ValueError(name)
            data=np.fromfile(path,'f').reshape(-1,272)
            a=data[data[:,266]==0]
            parts.append(np.column_stack((a[:,FEATURES],a[:,[256,257,263,264,258,259,260]],a[:,265]/6)))
        return np.concatenate(parts)
    train,dev=read(files[:-8]),read(files[-8:])
    model=fit(train,dev,64,8,171,out,start,20)
    name=stage+'Fast'
    save(out/(name+'.json'),model)
    export(name,model,out/(name+'.inc'))
    save(out/'done.json',dict(seconds=time.monotonic()-start,inputs=FEATURES,source=digest(folder/'samples.json')))
if __name__=='__main__':
    for stage in ('b13','b14'):
        run(Path(sys.argv[1])/stage,Path(sys.argv[2])/stage,stage)
