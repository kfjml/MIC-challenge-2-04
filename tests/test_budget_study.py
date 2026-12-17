"""Small synthetic checks for fixed acquisition budgets and seed-level comparisons."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.benchmark_summary import interval, paired, scores
from tools.frame_budget import prefix


class BudgetStudyTest(unittest.TestCase):
    def test_prefix_stops_before_later_frames_and_anchors(self):
        rows = [dict(kind="s0_current" if i<20 else "s1_gun", blank=None,
                     frame_id=f"frame_{i:06}") for i in range(66)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"801/submission.replay/recording"
            folder.mkdir(parents=True)
            events = [dict(event="frame",frame_id=r["frame_id"]) for r in rows]
            events += [dict(event="observations",stage="stage0_search",search=dict(
                           current_gate_passed=True,upstream_columns=[0],selected={"z_sub":[0.12]})),
                       dict(event="observations",stage="stage1_fit",rows=rows,anchor=[999]*52)]
            path = folder/"events.jsonl"
            path.write_text("".join(json.dumps(e)+"\n" for e in events))
            actual, start, frames, _ = prefix(root,801,32)
            self.assertEqual(actual,rows[:32])
            self.assertEqual(len(frames),32)
            self.assertEqual(start.tolist(),[.12]+[0]*51)
            with self.assertRaises(ValueError):
                prefix(root,801,84)
            with self.assertRaises(ValueError):
                prefix(root,865,32)

    def test_previous_policy_counts_omitted_cases_as_zero(self):
        base=dict(status="completed",images=32,total=.8,coverage_2sigma=.9)
        group=[dict(base, seed=801, fallback=""),dict(base,seed=802,fallback="bounds")]
        old=scores(group,(801,802),withhold=True)
        self.assertEqual(old["submitted"],1)
        self.assertEqual(old["score"],.4)
        self.assertIsNone(old["coverage"])
        self.assertEqual(scores(group,(801,802))["score"],.8)
        with self.assertRaises(ValueError):
            scores(group*2,(801,802))

    def test_resample_paired_seeds(self):
        self.assertEqual(interval([0,0,0]),[0.,0.])
        p=paired([.75,.50,.25],[.5,.5,.5])
        self.assertEqual((p["wins"],p["ties"],p["losses"]),(1,1,1))
        self.assertEqual(p["delta"],0.)
        with self.assertRaises(ValueError):
            paired([.2],[.1,.3])


class RestartTest(unittest.TestCase):
    def test_equal_cost_prefers_first_candidate_without_reading_scores(self):
        from tools.start_comparison import select
        fits = {f'random_{i}':dict(cost=10-i) for i in range(8)}
        fits.update({f'flow_{i}':dict(cost=2 if i in (0,1) else 1) for i in range(4)})
        fits['nominal'] = dict(cost=2)
        fits['direct'] = {}
        selected = select(fits, 'multi')
        self.assertEqual(selected['random8'], 'random_7')
        self.assertEqual(selected['hybrid1'], 'flow_0')
        self.assertEqual(selected['hybrid4'], 'flow_2')
        self.assertEqual(selected['nominal_or_hybrid'], 'nominal')
        self.assertNotIn('random8', select(fits, 'single'))

    def test_direct_moments_rescale_and_keep_frame_count(self):
        from tools.start_comparison import raw_network
        from types import SimpleNamespace
        spec = [('objective_lens','gain',1.,.04),('c3_lens','z_mm',600.,2.)]
        belief = SimpleNamespace(z_mean=[-.5,.2], z_sd=[.75,.25])
        sub = raw_network(spec, belief, 808, 40)
        self.assertEqual(sub['acquisitions'], 40)
        self.assertEqual(sub['estimates']['objective_lens']['gain'], [.98,.03])
        self.assertEqual(sub['estimates']['c3_lens']['z_mm'], [600.4,.5])
        self.assertEqual(sub['identifiability']['objective_lens.gain'], 'not')
