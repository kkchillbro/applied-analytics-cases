import unittest
import numpy as np
from cases.ai_tutor import fit_propensity, match_pairs, did
from cases.payback import analyze, observed_months
from cases.lesson_anomalies import bh_adjust, rate_test, screen
from cases.promo_holdout import segment, randomized_assignment, incremental_metrics

class MatchingTests(unittest.TestCase):
    def test_exact_hand_calculated_did(self):
        v = did([10, 10, 20, 20], [15, 11, 26, 22], [(0, 1), (2, 3)])
        np.testing.assert_array_equal(v, [4, 4])

    def test_no_control_reuse_and_caliper(self):
        p = [.20, .40, .41, .60, .21, .42, .61, .80]
        t = [1, 1, 1, 1, 0, 0, 0, 0]
        pairs, support = match_pairs(p, t, .2)
        self.assertEqual(len({j for i, j in pairs}), len(pairs))
        self.assertFalse(support[0])  # treated outside control support
        logit = np.log(np.array(p)/(1-np.array(p)))
        self.assertTrue(all(abs(logit[i]-logit[j]) <= .2 for i,j in pairs))

    def test_no_overlap_returns_no_matches(self):
        pairs, _ = match_pairs([.1, .2, .8, .9], [0,0,1,1], .1)
        self.assertEqual(pairs, [])
        with self.assertRaises(ValueError):
            did([1], [2], [])

    def test_constant_covariate_and_one_arm_validation(self):
        p = fit_propensity(np.ones((8, 2)), [0,1]*4)
        np.testing.assert_allclose(p, .5)
        with self.assertRaises(ValueError):
            fit_propensity(np.ones((4, 2)), [1]*4)

class PaybackTests(unittest.TestCase):
    def fixture(self):
        return ([{'cohort':'2026-09-01', 'acquired_customers':10, 'acquisition_spend':100}],
                [{'cohort':'2026-09-01', 'age_month':0, 'gross_revenue':100,'refunds':10,'variable_cost':30},
                 {'cohort':'2026-09-01', 'age_month':1, 'gross_revenue':100,'refunds':10,'variable_cost':30}])

    def test_hand_calculated_payback(self):
        cohorts, months = self.fixture()
        r, timeline = analyze(cohorts, months, '2026-11-01', 2)
        self.assertEqual(r[0]['first_payback_month'], 2)
        self.assertEqual(r[0]['net_after_acquisition_per_customer'], 2)
        self.assertEqual(timeline[0]['contribution_per_acquired_customer'], 6)

    def test_censoring_is_not_failure_to_ever_pay_back(self):
        c, m = self.fixture()
        r, _ = analyze(c, m[:1], '2026-10-01', 6)
        self.assertIsNone(r[0]['first_payback_month'])
        self.assertFalse(r[0]['horizon_complete'])
        self.assertEqual(observed_months('2026-11-01','2026-12-01'), 1)

    def test_gap_and_duplicate_rejected(self):
        c,m = self.fixture()
        with self.assertRaises(ValueError): analyze(c,m[:1],'2026-11-01',2)
        with self.assertRaises(ValueError): analyze(c,m+[m[0]],'2026-11-01',2)

    def test_payback_can_reverse(self):
        c,m = self.fixture()
        c[0]['acquisition_spend'] = 40
        m[1]['refunds'] = 150
        r,_ = analyze(c,m,'2026-11-01',2)
        self.assertEqual(r[0]['first_payback_month'],1)
        self.assertFalse(r[0]['still_above_cac_at_last_observation'])

class AnomalyTests(unittest.TestCase):
    def test_bh_known_fixture_and_bounds(self):
        np.testing.assert_allclose(bh_adjust([.01,.04,.03,.20]), [.04,.0533333333,.0533333333,.20])

    def test_symmetric_rates_and_direction(self):
        z,p=rate_test(80,100,80,100)
        self.assertAlmostEqual(p,.5)
        self.assertLess(rate_test(800,1000,400,1000)[1], .001)
        self.assertGreater(rate_test(400,1000,800,1000)[1], .99)

    def test_low_exposure_suppressed(self):
        self.assertIsNone(rate_test(2,3,1,3))

    def test_missing_telemetry_not_zero(self):
        r=screen([{'lesson':'L1','day':0,'attempts':1000,'completed':800}],
                 baseline_days=1,current_days=[1])
        self.assertEqual(r[0]['status'],'missing_telemetry')
        self.assertIsNone(r[0]['p'])

    def test_single_lesson_large_drop(self):
        r=screen([{'lesson':'L1','day':0,'attempts':1000,'completed':800},
                  {'lesson':'L1','day':1,'attempts':1000,'completed':400}],
                 baseline_days=1,current_days=[1])
        self.assertEqual(r[0]['status'],'investigate')
        self.assertAlmostEqual(r[0]['estimated_missing_completions'],400)

class PromoTests(unittest.TestCase):
    def row(self,i,t,buy,gmv):
        return {'user_id':str(i),'recency_days':100,'frequency_365d':2,'segment':'dormant',
                'treated':t,'purchased':buy,'gross_gmv':gmv,'discount':10*t*buy,
                'variable_cost':5*buy,'contact_cost':t}

    def test_segment_boundaries(self):
        self.assertEqual(segment(91,10),'dormant')
        self.assertEqual(segment(30,5),'loyal')
        self.assertEqual(segment(31,5),'casual')

    def test_assignment_balanced_within_segment_and_reproducible(self):
        labels=['a']*10+['b']*8
        a=randomized_assignment(labels)
        self.assertEqual(int(sum(a[:10])),5)
        self.assertEqual(int(sum(a[10:])),4)
        np.testing.assert_array_equal(a,randomized_assignment(labels))

    def test_nonbuyers_in_itt_denominator_and_costs(self):
        rows=[self.row(1,1,1,100),self.row(2,1,0,0),
              self.row(3,0,1,100),self.row(4,0,0,0)]
        r=incremental_metrics(rows)[0]
        self.assertAlmostEqual(r['incremental_gross_gmv_per_assigned_user'],0)
        self.assertAlmostEqual(r['incremental_margin_per_assigned_user'],-6)
        self.assertEqual(r['assigned_treatment'],2)

    def test_duplicate_user_fails(self):
        row=self.row(1,1,0,0)
        with self.assertRaises(ValueError): incremental_metrics([row,row])

if __name__ == '__main__':
    unittest.main()
