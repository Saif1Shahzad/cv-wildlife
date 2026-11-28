import pytest

from src.common.io import done_ids, read_jsonl, run_resumable


def test_resume_no_dupes_no_recompute(tmp_path):
    out = tmp_path / "r.jsonl"
    items = [{"clip_id": f"c{i}"} for i in range(5)]
    calls = []

    def fn(it):
        calls.append(it["clip_id"])
        if it["clip_id"] == "c3" and len(calls) == 4:
            raise KeyboardInterrupt  # simulated kill after 3 finished
        return {"v": 1}

    with pytest.raises(KeyboardInterrupt):
        run_resumable(items, fn, out)
    assert done_ids(out) == {"c0", "c1", "c2"}
    calls.clear()
    run_resumable(items, fn, out)
    assert calls == ["c3", "c4"]                      # nothing recomputed
    ids = [r["clip_id"] for r in read_jsonl(out)]
    assert sorted(ids) == [f"c{i}" for i in range(5)] and len(ids) == len(set(ids))


def test_errors_are_logged_and_retried(tmp_path):
    out = tmp_path / "r.jsonl"
    items = [{"clip_id": "a"}, {"clip_id": "b"}]
    state = {"fail": True}

    def fn(it):
        if it["clip_id"] == "b" and state["fail"]:
            raise ValueError("boom")
        return {}

    s = run_resumable(items, fn, out)
    assert s["errors"] == 1 and "error" in read_jsonl(out)[1]
    state["fail"] = False
    run_resumable(items, fn, out)
    assert done_ids(out) == {"a", "b"}
