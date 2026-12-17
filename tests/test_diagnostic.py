"""Small regression checks for matched, fixed-exposure L3 comparisons."""
import unittest
from collections import Counter
import numpy as np
from tools.diagnostic_protocol import plan, BUDGETS, C1, C2, GUN
from tools.diagnostic_fit import ARMS,select
from tools.diagnostic_data import infer
from tools.diagnostic_summary import compare, summarize
from types import SimpleNamespace


class ProtocolTest(unittest.TestCase):
    def test_acquisitions_and_hysteresis(self):
        rows=plan()
        self.assertEqual(len(set(r['label'] for r in rows)),64)
        self.assertEqual(Counter(r['group'] for r in rows),
                         dict(sweep=10,gun=8,isolated=24,bragg=14,coupled=8))
        for n,b in zip(BUDGETS,(7,8,14)):
            self.assertEqual(sum(r['specimen'] for r in rows[:n]),b)
        for r in rows:
            self.assertEqual(r['exposure_s'],.0002 if r['specimen'] else .0001)
            self.assertEqual((r['ht_offset_V'],r['binning']),(0,4))
            if r['group'] in ('isolated','bragg','coupled'):
                self.assertEqual([r['lens'][k] for k in (C1,C2)],[1.,1.])
            if r['group']=='gun':
                self.assertEqual(set(r['deflector']),{GUN})
        m={r['label']:r for r in rows[:32]}
        for i in range(6):
            up,down=(m[f'i{i}{d}'] for d in ('u','d'))
            self.assertEqual(up['lens'],down['lens'])
            self.assertEqual(up['deflector'],down['deflector'])
            self.assertFalse(up['down'])
            self.assertEqual(len(down['down']),1)

    def test_matched_caps_and_starts(self):
        self.assertEqual(ARMS['random8'][0][0],'nominal')
        self.assertEqual(ARMS['hybrid4'][0],ARMS['hybrid8'][0][:4])
        self.assertEqual(ARMS['hybrid1'][0][0],ARMS['hybrid8'][0][0])
        self.assertEqual([ARMS[m][1] for m in ['nominal','hybrid1','hybrid4','hybrid8','random8']],
                         [35,35,30,28,28])

    def test_lowest_finite_cost(self):
        candidates={'a-28':dict(name='a',cost=4.),'b-28':dict(name='b',error='nonfinite'),
                    'c-28':dict(name='c',cost=2.,status=0)}
        self.assertEqual(select(candidates,('a','b','c'),28)['name'],'c')
        self.assertIsNone(select(candidates,('b',),28))

    def test_posterior_median_and_distinct_draws(self):
        class Fake:
            def infer(self,log,**opts):
                rng=np.random.default_rng(opts['seed'])
                x=rng.normal(size=(opts['n_samples'],52))
                x[1]=x[0]
                self.data=x
                self.options=opts
                return SimpleNamespace(samples=x,z_mean=x.mean(0),z_sd=x.std(0),
                    metadata=dict(checkpoint='round1b.pt',importance_ess=1.,
                                  reweight_oracle_prior=True,importance_fallback=True))
        fake=Fake()
        r=infer(fake,None,801)
        self.assertEqual(fake.options,dict(n_samples=256,n_steps=32,reweight_oracle_prior=True,seed=801))
        self.assertFalse(r['reweight_applied'])
        self.assertEqual(np.unique(r['starts'],axis=0).shape,(8,52))
        np.testing.assert_array_equal(r['starts'][0],np.median(fake.data,axis=0))
        np.testing.assert_array_equal(r['starts'][2],fake.data[2])

    def test_all_exported_medians_against_individual_seeds(self):
        import csv
        import statistics
        from tools.diagnostic_summary import DEV, OUT
        with (OUT / "diagnostic_scores.csv").open() as stream:
            data = list(csv.DictReader(stream))
        scores = {(r["frames"], r["method"], int(r["seed"])): float(r["total"]) for r in data}
        self.assertEqual(len(scores), len(data))
        with (OUT / "diagnostic_paired.csv").open() as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 60)
        keys = set()
        for r in pairs:
            key = r["frames"], r["method"], r["base_frames"], r["base"]
            self.assertNotIn(key, keys)
            keys.add(key)
            delta = [scores[key[0],key[1],seed] - scores[key[2],key[3],seed] for seed in DEV]
            with self.subTest(key=key):
                self.assertNotIn("e", r["median"].lower())
                value = float(r["median"])
                self.assertTrue(-1 <= min(delta) <= value <= max(delta) <= 1)
                self.assertEqual(float(r["min_delta"]), min(delta))
                self.assertEqual(float(r["max_delta"]), max(delta))
                self.assertEqual(value, statistics.median(delta))
                self.assertAlmostEqual(float(r["delta"]), statistics.mean(delta), places=14)

    def test_pairing_and_sensitivity(self):
        a,b=([dict(total=x) for x in arr] for arr in ([.6,.6,.6],[.9,.5,.60001]))
        c=compare(a,b,[801,802,803])
        self.assertEqual(c['largest_gain_seed'],801)
        self.assertEqual((c['above_1e_4'],c['within_1e_4'],c['below_minus_1e_4']),(1,1,1))
        self.assertLess(c['without_largest_gain'],0)
        self.assertGreater(c['delta'],0)
        with self.assertRaises(ValueError):
            summarize([])


class ShortScanTest(unittest.TestCase):
    def test_budget_is_a_physical_stop(self):
        from tools.diagnostic_protocol import sequence
        for n in BUDGETS:
            self.assertEqual(len(sequence(n)),n)
            self.assertEqual(sequence(n),plan()[:n])
        for bad in (0,-1,31,33,65):
            with self.assertRaises(ValueError):
                sequence(bad)

    def test_replay_never_opens_later_images(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tools.short_scan import replay
        with TemporaryDirectory() as work:
            folder=Path(work)/'src/capture/801'
            folder.mkdir(parents=True)
            events=[dict(file=f'{i:02}.npz',seconds=1.) for i in range(64)]
            (folder/'manifest.json').write_text(json.dumps(dict(level='L3',seed=801,frames=events)))
            for event in events[:32]:
                (folder/event['file']).write_bytes(b'test')
            out=Path(work)/'scan'
            replay(Path(work)/'src',801,32,out)
            subset=out/'capture/801'
            self.assertEqual(len(list(subset.glob('*.npz'))),32)
            m=json.loads((subset/'manifest.json').read_text())
            self.assertEqual(m['frames'],events[:32])
            self.assertEqual(m['wall_s'],32.)
            self.assertFalse((subset/'32.npz').exists())

    def test_altered_model_rejected(self):
        from experimental.neural_start import checkpoint_path
        with self.assertRaisesRegex(ValueError,'pinned'):
            checkpoint_path(__file__)
