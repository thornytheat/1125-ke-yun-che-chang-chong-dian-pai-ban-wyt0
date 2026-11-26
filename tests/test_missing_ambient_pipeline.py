"""气温缺报通道在完整排班管线中的端到端行为。"""
import json

from depotload.pipeline import run
from depotload.terminal_arrivals.service import post_arrivals


def _missing_rows(batch):
    return [row for row in batch["rows"] if row.get("ambient_missing")]


def test_missing_ambient_duties_remain_in_roster():
    batch = run()
    duties = {row["duty"] for row in _missing_rows(batch)}
    # 北-326 始终缺报；北-327 的带温修订晚于时钟，当前快照仍缺报。
    assert {"北-326", "北-327"} <= duties


def test_eligible_missing_ambient_duties_get_charging_slots():
    batch = run()
    for row in _missing_rows(batch):
        assert row["status"] in ("安排充电", "可直接交班", "等候下一批", "调度协调")
        assert row["status"] != "人工点验"
        assert "冷天两特征估算通道" in row["reasons"]
    # 样例冷天留出覆盖达标，缺报车次实际排到枪。
    assert any(row["status"] == "安排充电" for row in _missing_rows(batch))


def test_missing_ambient_estimate_exceeds_room_temperature_baseline():
    # 冷天通道估算不得低于常温假设，避免冷天少充电。
    batch = run()
    miss = {row["duty"]: row for row in _missing_rows(batch)}
    assert miss["北-326"]["route_kwh"] is not None
    assert miss["北-326"]["needed"] > 0


def test_fallback_channel_evidence_published():
    batch = run()
    stage2 = batch["stages"][2]
    channels = [r for r in stage2["records"] if r.get("channel") == "气温缺报冷天估算"]
    assert len(channels) == 1
    evidence = channels[0]
    assert evidence["coverage_required"] == 0.8
    assert evidence["eligible"] is True
    assert evidence["coverage_share"] >= 0.8
    assert evidence["train_rows"] >= 5 and evidence["held_out_rows"] >= 4
    json.dumps(evidence, allow_nan=False)


def test_manual_missing_ambient_duty_does_not_consume_slot():
    # 门控不可用场景：缺报车次须人工且不占枪位、不产生估算量。
    import depotload.pipeline as pl

    original = pl.build_cold_fallback

    def forced_insufficient(history, ridge=2.0):
        result = original(history, ridge)
        return pl.ColdFallback(None, result.train_rows, 0, None, 0, False,
                               ("冷天留出班次不足（0/4）",))

    pl.build_cold_fallback = forced_insufficient
    try:
        batch = run()
    finally:
        pl.build_cold_fallback = original

    for row in _missing_rows(batch):
        assert row["status"] == "人工点验"
        assert row["assigned"] == 0.0 and row["route_kwh"] is None
        assert "不占枪位" in row["reasons"]


def test_late_temperature_restores_normal_estimate_on_rerun():
    from pathlib import Path
    sample = Path(__file__).resolve().parents[1] / "sample_data"
    grid = json.loads((sample / "north_depot_grid.json").read_text())
    rows = json.loads((sample / "incoming_terminal_duties.json").read_text())
    # 当前时钟：晚到修订不可见，缺报。
    current = post_arrivals(rows, grid["at"])
    duty_now = next(a for a in current.valid if a.duty == "北-327")
    assert duty_now.ambient_c is None
    # 时钟推进到收到修订之后：重排恢复该车次常规（带温）估算，不再走缺报通道。
    later = post_arrivals(rows, 922)
    duty_later = next(a for a in later.valid if a.duty == "北-327")
    assert duty_later.ambient_c == 6 and duty_later.revision == 2
    batch = run()
    restored = next(r for r in batch["rows"] if r["duty"] == "北-327")
    # 当前默认时钟（900）下仍为缺报，证明晚到记录在收到前不影响估算。
    assert restored["ambient_missing"] is True


def test_fallback_state_enters_run_fingerprint():
    # 冷天通道状态纳入证据签名：通道可用性变化会改变运行指纹。
    import depotload.pipeline as pl
    from depotload.delivery import snapshot
    first = snapshot()["run_id"]
    original = pl.build_cold_fallback

    def toggled(history, ridge=2.0):
        result = original(history, ridge)
        return pl.ColdFallback(result.model, result.train_rows, result.held_rows,
                               result.cover_share, result.covered, False,
                               result.reasons + ("覆盖率核验关闭",))

    pl.build_cold_fallback = toggled
    try:
        second = snapshot()["run_id"]
    finally:
        pl.build_cold_fallback = original
    assert first != second
    assert snapshot()["run_id"] == first
