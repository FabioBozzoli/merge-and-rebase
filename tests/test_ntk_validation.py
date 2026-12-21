from merge_and_rebase.eval.ntk_validation import top1_matches


def test_single_prediction_float_boundary_is_accepted():
    assert top1_matches(1754/2430,1755/2430,2430)
    assert top1_matches(1445/1692,1444/1692,1692)


def test_multiple_prediction_discrepancies_remain_rejected():
    assert not top1_matches(1753/2430,1755/2430,2430)
    assert not top1_matches(0.6272568184728328,0.6623842246788169,23429)
    assert not top1_matches(0.9523283128368109,0.9509465248030952,7237)
    assert not top1_matches(0.,0.,0)
