"""Run: python -m unittest -v test_unified_sleep_model.py"""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from unified_sleep_model import SleepAlertnessPredictor, UnifiedSleepNet
from train_unified_sleep_model import episode_indices, split_data

ROOT=Path(__file__).resolve().parent

class TestJointModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=SleepAlertnessPredictor(ROOT/'unified_sleep.pt')

    def test_zero_history_uses_neural_cold_start(self):
        sleep=np.array([0.4,1.2,-0.25],dtype=np.float32)
        got=self.p.predict(sleep)
        x=(sleep-self.p.x_mean)/self.p.x_scale
        with torch.inference_mode():
            raw=self.p.model.sleep_path(torch.tensor(x[None])).item()
        self.assertAlmostEqual(got,float(np.clip(raw*self.p.y_scale+self.p.y_mean,0,100)),places=4)

    def test_history_changes_same_model_prediction(self):
        sleep=[0,0,0]
        low=self.p.predict(sleep,[([0,0,0],20)])
        high=self.p.predict(sleep,[([0,0,0],90)])
        self.assertGreater(high,low+10)

    def test_history_order_independent_for_five_or_fewer(self):
        hist=[([j*.1,j*.4,0],50+j*5) for j in range(3)]
        a=self.p.predict([0.2,0,-0.4],hist)
        b=self.p.predict([0.2,0,-0.4],hist[::-1])
        self.assertAlmostEqual(a,b,places=4)

    def test_bad_values_rejected(self):
        with self.assertRaises(ValueError): self.p.predict([1,2])
        with self.assertRaises(ValueError): self.p.predict([1,float('nan'),3])
        with self.assertRaises(ValueError): self.p.predict([0,0,0],[([0,0,0],101)])

    def test_family_holdout(self):
        df=pd.read_csv(ROOT/'sleep_training_data.csv')
        train,val,test=split_data(df)
        families=df.family_id.to_numpy();people=df.participant_id.to_numpy()
        for a,b in ((train,val),(train,test),(val,test)):
            self.assertFalse(set(families[a])&set(families[b]))
            self.assertFalse(set(people[a])&set(people[b]))

    def test_episode_target_never_in_context(self):
        df=pd.read_csv(ROOT/'sleep_training_data.csv')
        train,_,_=split_data(df)
        episodes=episode_indices(train[:250],df.participant_id.astype(str).to_numpy(),np.random.default_rng(7))
        for t,ctx,k,*_ in episodes:
            self.assertNotIn(t,ctx)
            self.assertEqual(k,len(ctx))

    def test_no_feedback_gate_is_zero(self):
        net=UnifiedSleepNet()
        xx=torch.randn(4,3)
        hh=torch.randn(4,5,3)
        hy=torch.rand(4,5)
        mask=torch.zeros(4,5)
        with torch.inference_mode():
            expected=net.sleep_path(xx).flatten()
            actual=net(xx,hh,hy,mask)
        self.assertTrue(torch.allclose(actual,expected))

if __name__=='__main__': unittest.main()
