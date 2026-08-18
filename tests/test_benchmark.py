"""一致率ベンチマークの集計ロジックの回帰テスト"""

import pytest

from benchmark_agreement import AgreementReport, phase_of


def test_phase_boundaries():
    assert phase_of(1.0) == "序盤"
    assert phase_of(0.9) == "序盤"
    assert phase_of(0.5) == "中盤"
    assert phase_of(0.34) == "中盤"
    assert phase_of(0.2) == "終盤"
    assert phase_of(0.0) == "終盤"


def test_report_accumulates_rates_correctly():
    report = AgreementReport()
    report.add("打牌", True, True, 0.5)
    report.add("打牌", False, True, 2.0)
    report.add("打牌", False, False, 3.5)
    report.add("立直", True, True, 0.1)

    rows = {key: (n, t1, t3, nll) for key, n, t1, t3, nll in report.rows()}
    n, t1, t3, nll = rows["打牌"]
    assert n == 3
    assert t1 == pytest.approx(1 / 3)
    assert t3 == pytest.approx(2 / 3)
    assert nll == pytest.approx(2.0)

    n, t1, t3, nll = rows["立直"]
    assert (n, t1, t3) == (1, 1.0, 1.0)
    assert nll == pytest.approx(0.1)


def test_top3_is_never_below_top1():
    report = AgreementReport()
    for hit1, hit3 in ((True, True), (False, True), (False, False)):
        report.add("x", hit1, hit3, 1.0)
    _key, _n, top1, top3, _nll = next(iter(report.rows()))
    assert top3 >= top1
