import json,unittest
from pathlib import Path
import torch
from .controller import Controller


class CacheTests(unittest.TestCase):
    def init(self,mode):
        cfg=json.loads(Path(__file__).with_name('settings.json').read_text())
        c=Controller(cfg,mode)
        self.z=torch.ones(1,2,2,2,2)
        self.p=torch.ones(10)
        self.fp=(torch.ones(3),)
        self.sig=(.5,.5)
        self.chunk(c)
        for k in range(10):
            self.assertIsNone(c.choose(k,self.sig,self.fp,10)[0])
            c.store(k,self.sig,self.fp,self.fp,(self.fp[0]*3,))
        self.chunk(c)
        return c

    def chunk(self,c):c.begin('layout',self.z,self.p,'test')

    def test_cross_chunk(self):
        c=self.init('cross_chunk')
        e,axis,_=c.choose(3,self.sig,self.fp,10)
        self.assertEqual((axis,e.c,e.k),('chunk',0,3))
        self.assertTrue(torch.equal(e.residual[0],self.fp[0]*2))
        for _ in range(7):self.chunk(c)
        self.assertIsNone(c.choose(3,self.sig,self.fp,10)[0])

    def test_cross_step(self):
        c=self.init('cross_step')
        c.store(1,self.sig,self.fp,self.fp,self.fp)
        self.assertEqual(c.choose(2,self.sig,self.fp,10)[1],'step')
        self.assertIsNone(c.choose(5,self.sig,self.fp,10)[0])
        self.assertIsNone(c.choose(2,(.1,.1),self.fp,10)[0])

    def test_protection(self):
        c=self.init('adaptive_2d')
        for k in (0,8,9):self.assertIsNone(c.choose(k,self.sig,self.fp,10)[0])
        self.p=self.p.clone();self.p[-1]+=1
        self.chunk(c)
        self.assertTrue(c.force)
        self.assertFalse(c.bank)
        c.clear()
        self.assertEqual(c.c,-1)

    def test_rank(self):
        c=self.init('fixed_2d')
        c.store(2,self.sig,self.fp,self.fp,self.fp)
        e,axis,_=c.choose(3,self.sig,self.fp,10)
        self.assertEqual(axis,'chunk')
        self.assertIs(e,c.bank[3])
