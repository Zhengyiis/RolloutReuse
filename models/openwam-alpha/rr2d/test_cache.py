import copy,json,unittest
from pathlib import Path
import torch
from .controller import Controller,fingerprint

# Sigma decrements of a ten-step schedule with shift 5.
WEIGHTS=[.022,.026,.031,.039,.049,.064,.087,.126,.198,.357]
SIGMAS=[1-sum(WEIGHTS[:k]) for k in range(10)]


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads(Path(__file__).with_name('settings.json').read_text())
        self.z=torch.ones(1,2,2,2,2)
        self.p=torch.ones(10)
        self.x=torch.ones(1,4,3)

    def chunk(self,c,x=None,weights=WEIGHTS):
        """Run one plan and return its pattern, e.g. CCCCCCCCFF."""
        x=self.x if x is None else x
        c.begin('layout',self.z,self.p,'test',weights=weights)
        pattern=''
        self.reasons=[]
        for k in range(10):
            fp=fingerprint((x,),32)
            e,axis,info=c.choose(k,(SIGMAS[k],),fp,10)
            self.reasons.append(info['reason'])
            if e is None:
                self.assertEqual(axis,'full')
                c.store(k,(SIGMAS[k],),fp,(x,),(x*3,))
            else:
                self.assertTrue(torch.equal(e.residual[0],self.x*2))
            pattern+=axis[0].upper()
        return pattern

    def test_cross_chunk(self):
        c=Controller(self.cfg,'cross_chunk')
        self.assertEqual(self.chunk(c),'F'*10)
        for _ in range(7):self.assertEqual(self.chunk(c),'CCCCCCCCFF')
        self.assertEqual(self.chunk(c),'F'*10)
        self.assertEqual(c.refresh,'age')
        self.assertEqual(self.chunk(c),'CCCCCCCCFF')

    def test_cross_step(self):
        c=Controller(self.cfg,'cross_step')
        self.assertEqual(self.chunk(c),'F'*10)
        self.assertEqual(self.chunk(c),'FSSFSSFFFF')
        self.cfg['max_sigma_gap']=1e-4
        c=Controller(self.cfg,'cross_step')
        self.chunk(c)
        self.assertEqual(self.chunk(c),'F'*10)
        self.assertIn('no_valid_source',self.reasons)

    def test_refresh_keeps_step_reuse(self):
        self.cfg['max_age']['chunk']=2
        c=Controller(self.cfg,'fixed_2d')
        self.assertEqual(self.chunk(c),'F'*10)
        self.assertEqual(self.chunk(c),'CCCCCCCCFF')
        self.assertEqual(self.chunk(c),'FSSFSSFFFF')
        # Step hits were written to the bank, so the next plan can serve them across chunks.
        self.assertEqual(self.chunk(c),'CCCCCCCCFF')

    def test_budget_follows_risk(self):
        counts=[]
        for risk in (0,.5,.9,1):
            self.cfg['fixed_risk']=risk
            c=Controller(copy.deepcopy(self.cfg),'cross_chunk')
            self.chunk(c)
            counts.append(self.chunk(c).count('C'))
        # Maximum risk leaves a refresh interval of one chunk, i.e. no cross-chunk reuse.
        self.assertEqual(counts,[8,7,5,0])
        self.cfg['fixed_risk']=0
        c=Controller(self.cfg,'cross_chunk')
        self.chunk(c,weights=None)
        # Without schedule weights every step costs the same share.
        self.assertEqual(self.chunk(c,weights=None),'CCCCCFFFFF')

    def test_adaptive_events(self):
        c=Controller(self.cfg,'adaptive_2d')
        self.chunk(c)
        calm,calm_risk=self.chunk(c),c.risk
        self.assertEqual(calm.count('C'),8)
        self.p=self.p.clone();self.p[-1]+=1
        self.assertEqual(self.chunk(c),'F'*10)
        self.assertEqual((c.refresh,c.dense),('event',True))
        self.assertIn('C',self.chunk(c))
        # The chunks after a gripper transition stay in the manipulation phase.
        self.assertGreater(c.meta['D'],self.cfg['default_prior'])
        self.assertGreater(c.risk,calm_risk)
        c.clear()
        self.assertEqual((c.c,c.bank),(-1,{}))

    def test_drift_refresh(self):
        self.cfg['scale']['translation']=1
        self.cfg['drift_limit']=2.5
        c=Controller(self.cfg,'adaptive_2d')
        seen=[]
        for _ in range(5):
            self.chunk(c)
            seen.append(c.refresh)
            self.p=self.p.clone();self.p[:3]+=1
        self.assertEqual(seen,['warmup',None,None,'drift',None])

    def test_gate_and_signature(self):
        c=Controller(self.cfg,'cross_chunk')
        self.chunk(c)
        self.assertEqual(self.chunk(c,x=-self.x),'F'*10)
        self.assertEqual(self.reasons[0],'gate')
        self.cfg['gate']=None
        c=Controller(self.cfg,'cross_chunk')
        self.chunk(c)
        self.assertEqual(self.chunk(c,x=-self.x),'CCCCCCCCFF')
        c.begin('other layout',self.z,self.p,'test',weights=WEIGHTS)
        self.assertEqual((c.c,c.refresh),(0,'warmup'))

    def test_trace_is_dense(self):
        c=Controller(self.cfg,'trace')
        for _ in range(3):self.assertEqual(self.chunk(c),'F'*10)
