import pytest

from src.practice_s01 import fraud_rate, recall


def test_fraud_rate():
    assert fraud_rate([0, 0, 0, 1]) == pytest.approx(0.25)


def test_recall_half_caught():
    # 2 ta fraud, 1 ta dhora poreche; bhul sondeho (3rd) recall-e gona hoy na
    assert recall([1, 1, 0, 0], [1, 0, 1, 0]) == pytest.approx(0.5)


def test_recall_no_fraud():
    assert recall([0, 0], [0, 1]) == 0.0
