import pytest

from docextract.llm_budget import BudgetExceeded, TrackedLLM


def counting_call():
    calls = []

    def call(**request):
        calls.append(request)
        return f"reply {len(calls)}", 1_000_000, 500_000
    return call, calls


def test_cache_makes_reruns_free_and_identical(tmp_path):
    call, calls = counting_call()
    llm = TrackedLLM(call, usd_per_1m_in=4.0, usd_per_1m_out=20.0, budget_usd=100, cache_file=str(tmp_path / "c"))
    first = llm(model="m", prompt="p")
    assert first["cost_usd"] == pytest.approx(4.0 + 10.0)
    again = TrackedLLM(call, 4.0, 20.0, 100, str(tmp_path / "c"))(prompt="p", model="m")  # new process, key order differs
    assert again == first and len(calls) == 1


def test_budget_stops_new_calls_but_not_cached_ones(tmp_path):
    call, calls = counting_call()
    llm = TrackedLLM(call, 4.0, 20.0, budget_usd=10.0, cache_file=str(tmp_path / "c"))
    llm(prompt="a")  # $14: over budget after this call
    with pytest.raises(BudgetExceeded):
        llm(prompt="b")
    assert llm(prompt="a")["text"] == "reply 1"
    assert len(calls) == 1


def test_no_cache_calls_every_time():
    call, calls = counting_call()
    llm = TrackedLLM(call, 0.0, 0.0, budget_usd=1.0, cache_file=None)
    llm(prompt="a")
    llm(prompt="a")
    assert len(calls) == 2 and llm.spent == 0.0
