"""Check the boundary of each metric without reading any independent wall."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lab"))
from verify_balance import TARGETS,gates,groups_for

class GateTest(unittest.TestCase):
    def test_rates_exact(self):
        n=200000
        for rule,limits in TARGETS.items():
            metrics=["net","win","deal_in","high"]
            total={k:int(n*Fraction(str(t))) for k,t in zip(metrics,limits)}
            total["cost"]=100000
            group={"B13":{"totals":{"deal_in":total["deal_in"]+3,"cost":100001}},
                   "B14":{"totals":{"net":100000}},
                   "balance":{"totals":total,"games":n}}
            self.assertTrue(all(gates(rule,group).values()))
            for k in metrics:
                delta=1 if k=="deal_in" else -1
                total[k]+=delta
                self.assertFalse(gates(rule,group)[k])
                total[k]-=delta
            total["net"]=345000
            group["B14"]["totals"]["net"]=300000
            self.assertTrue(gates(rule,group)["relative"])
            total["net"]-=1
            self.assertFalse(gates(rule,group)["relative"])
            total["cost"]+=1
            self.assertFalse(gates(rule,group)["defense"])
    def test_groups(self):
        with self.assertRaises(ValueError):groups_for(199999999,50000)
        with self.assertRaises(ValueError):groups_for(200000000,49999)
        groups=groups_for(200000000,50000)
        for k in (0,1):self.assertEqual(groups[k][1]+groups[k][2],groups[k+1][1])
if __name__=='__main__':unittest.main()
