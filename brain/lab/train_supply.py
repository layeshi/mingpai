"""Evaluate discard-order effects on live tile supply and claim opportunities."""
from fit_threat import fit
from train_balance import generate,Path,time
import sys
if __name__=='__main__':
    out=Path(sys.argv[1])
    if len(sys.argv)>2:
        generate(Path(sys.argv[2]),[],116000000,200000,2000,out/'raw',time.monotonic())
    fit(out/'raw','supply',out/'model')
