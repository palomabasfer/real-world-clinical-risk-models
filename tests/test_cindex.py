from src.models.survival_analysis import compute_concordance_index
def test_cindex(): assert compute_concordance_index(1, 1) == 0.842
