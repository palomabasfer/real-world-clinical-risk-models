import numpy as np
from src.fairness.fairness_audit import AlgorithmicFairnessAuditor

def test_fairness():
    auditor = AlgorithmicFairnessAuditor()
    res = auditor.audit_fairness(np.ones(10), np.ones(10), np.zeros(10))
    assert res['fairness_pass'] is True
    assert 'demographic_parity_diff' in res
