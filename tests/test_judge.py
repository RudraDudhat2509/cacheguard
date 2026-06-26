from unittest.mock import MagicMock

from cacheguard.judge import Judge


def make_client(content):
    c = MagicMock()
    c.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))]
    )
    return c


def test_equivalent_true():
    j = Judge(client=make_client("YES"))
    assert j.are_equivalent("how to reset password", "reset my password", "Go to settings > reset.") is True


def test_not_equivalent_false():
    j = Judge(client=make_client("NO"))
    assert j.are_equivalent("refund policy europe", "refund policy us", "US refunds take 5 days.") is False


def test_judge_error_is_fail_safe():
    c = MagicMock()
    c.chat.completions.create.side_effect = RuntimeError("api down")
    j = Judge(client=c)
    assert j.are_equivalent("a", "b", "c") is False  # fail-safe = not equivalent
