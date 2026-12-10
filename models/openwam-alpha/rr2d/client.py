"""Measure the synchronous client wall time outside trace writes."""
import json,os,runpy,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'benchmarks/libero'))
from openwam2libero_interface import OpenWAMLiberoPolicy
original=OpenWAMLiberoPolicy.act
with open(os.environ['RR_CLIENT_LOG'],'x') as stream:
    def act(self,*a,**kw):
        start=time.perf_counter()
        result=original(self,*a,**kw)
        print(json.dumps(dict(episode=self._episode,step=self._step-1,ms=1000*(time.perf_counter()-start))),file=stream)
        return result
    OpenWAMLiberoPolicy.act=act
    runpy.run_path(str(root/'benchmarks/libero/single_eval.py'),run_name='__main__')
