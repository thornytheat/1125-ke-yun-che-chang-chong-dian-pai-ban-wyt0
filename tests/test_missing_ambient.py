"""气温缺报车次的归集、冷天估算通道与排班处置。

覆盖规格：
- 缺气温的最新修订仍参加排班，旧温度修订不能顶替；
- 缺报通道训练与推理使用一致的两特征列；
- 用未参与定上界的冷天留出班次核对实耗，覆盖率达标才排枪，否则人工不占枪位；
- 晚到气温收到前不影响估算，收到后重排只恢复该车次的常规估算。
"""
from dataclasses import replace

from depotload.terminal_arrivals.normalization import decode, consolidate
from depotload.terminal_arrivals.contracts import Arrival, ArrivalFault
from depotload.traction_history.contracts import HistoricalMatrix, Scale, TractionLog
from depotload.traction_history.chronology import fit_scale
from depotload.range_regression.cold_fallback import (
    COVERAGE_REQUIRED, MIN_COLD_HELD, MIN_COLD_TRAIN,
    ColdFallback, build_cold_fallback, cold_features, estimate_missing_ambient,
)


def entry(**updates):
    row = dict(duty=" n5 ", coach=" fd-331 ", depot="归车场", observed=975, received=978,
               departure=1060, revision=1, odometer_km=123040.2, state_pct=37,
               battery_kwh=294, route_km=81, ambient_c=4, lift_required=True)
    row.update(updates)
    return row


def tlog(trip, temp, distance, uphill, gross=66.0, recovered=6.0):
    return TractionLog(trip, 10, 60, 75, distance, uphill, temp, 60, gross, recovered)


# 冷天班次：里程与爬升有方差，使两特征缩放非退化；响应近似随里程线性。
COLD_DISTANCES = [28, 34, 41, 47, 53, 59]
COLD_UPHILLS = [80, 105, 130, 155, 180, 205]


def _cold_rows(prefix, temps, distances, uphills, grosses):
    return tuple(tlog(f"{prefix}{i}", temp, dist, up, gross)
                 for i, (temp, dist, up, gross) in enumerate(zip(temps, distances, uphills, grosses, strict=True)))


def _history(early_temps, held_temps, held_grosses=None):
    early = _cold_rows("E", early_temps, COLD_DISTANCES, COLD_UPHILLS,
                       [40 + d * 0.65 for d in COLD_DISTANCES])
    n_held = len(held_temps)
    held_dist = [30 + 4 * i for i in range(n_held)]
    held_up = [90 + 25 * i for i in range(n_held)]
    if held_grosses is None:
        held_grosses = [40 + d * 0.65 for d in held_dist]
    held = _cold_rows("H", held_temps, held_dist, held_up, held_grosses)
    scale = fit_scale((row.features for row in early))
    return HistoricalMatrix(early, held, (), (), scale)


def _empty_history():
    return HistoricalMatrix((), (), (), (), Scale((1, 1, 1), (1, 1, 1), 0))


# ---------- 车次归集 ----------

def test_missing_ambient_is_accepted_not_rejected():
    parsed = decode(entry(ambient_c=None))
    assert isinstance(parsed, Arrival)
    assert parsed.ambient_c is None and parsed.ambient_missing


def test_missing_ambient_key_also_accepted():
    row = entry()
    del row["ambient_c"]
    assert decode(row).ambient_c is None


def test_non_numeric_ambient_still_rejected():
    parsed = decode(entry(ambient_c="冷"))
    assert parsed.reason == ArrivalFault.BAD_BATTERY_RATING


def test_latest_revision_with_missing_ambient_still_scheduled():
    # 旧修订带温度，最新修订缺报：最新修订参加排班，旧温度不能顶替。
    rows = [entry(revision=1, ambient_c=6),
            entry(revision=2, received=980, ambient_c=None)]
    outcome = consolidate(rows, 1000)
    assert len(outcome.valid) == 1
    assert outcome.valid[0].revision == 2
    assert outcome.valid[0].ambient_c is None
    assert any(r.reason == ArrivalFault.STALE_PACKET and r.revision == 1 for r in outcome.rejects)


def test_late_temperature_revision_is_clock_isolated():
    # 晚到修订（received 晚于时钟）在当前快照不可见，缺报修订照常排班。
    rows = [entry(revision=1, ambient_c=None),
            entry(revision=2, received=1010, ambient_c=6)]
    current = consolidate(rows, 1000)
    assert current.valid[0].ambient_c is None
    later = consolidate(rows, 1010)
    assert later.valid[0].ambient_c == 6
    assert later.valid[0].revision == 2


# ---------- 冷天估算通道 ----------

def test_cold_features_drop_only_degree_hour_column():
    log = tlog("X", 3, 40, 120)
    assert len(log.features) == 3
    assert cold_features(log) == (log.distance_km, log.uphill_m / 100)
    assert len(cold_features(log)) == 2


def test_insufficient_cold_samples_routes_to_manual_without_estimate():
    history = _history([3, 4, 2, 4, 3, 2], [3])  # 留出不足 MIN_COLD_HELD
    fallback = build_cold_fallback(history)
    assert not fallback.eligible and fallback.model is None
    prediction, notes = estimate_missing_ambient(fallback, 40, 120)
    assert prediction is None
    assert any("不占枪位" in note for note in notes)
    assert any("冷天留出班次不足" in note for note in notes)


def test_insufficient_training_samples_routes_to_manual():
    base = _history([3, 4, 2, 4, 3, 2], [3, 4, 2, 3])
    short = replace(base, earlier=base.earlier[:2])
    fallback = build_cold_fallback(short)
    assert not fallback.eligible and fallback.model is None
    prediction, _ = estimate_missing_ambient(fallback, 40, 120)
    assert prediction is None


def test_coverage_gate_uses_current_requirement():
    # 共形有限样本秩 ceil((n+1)*0.8)：校准集能给出上界时，覆盖率门槛即现行 0.8；
    # 校准集过小（rank>n）时 finite_sample_band 返回 None，通道判不可用、转人工。
    from depotload.range_regression.fitting import finite_sample_band
    # n=4、rank=4 可取上界；n=3、rank=4>n 取不到，对应样本不足人工路径。
    assert finite_sample_band((1, 2, 3, 4), COVERAGE_REQUIRED) == 4
    assert finite_sample_band((1, 2, 3), COVERAGE_REQUIRED) is None
    history = _history([3, 4, 2, 4, 3, 2], [3, 4, 2])  # 留出 3 < MIN_COLD_HELD
    fallback = build_cold_fallback(history)
    assert not fallback.eligible and fallback.model is None
    prediction, notes = estimate_missing_ambient(fallback, 40, 120)
    assert prediction is None
    assert any("不占枪位" in note for note in notes)


def test_eligible_fallback_estimates_and_allows_scheduling():
    history = _history([3, 4, 2, 4, 3, 2], [3, 4, 2, 3, 4])
    fallback = build_cold_fallback(history)
    assert fallback.eligible
    assert fallback.train_rows >= MIN_COLD_TRAIN and fallback.held_rows >= MIN_COLD_HELD
    assert fallback.cover_share is not None and fallback.cover_share >= COVERAGE_REQUIRED
    prediction, notes = estimate_missing_ambient(fallback, 40, 120)
    assert prediction is not None and not prediction.flags
    assert prediction.route_kwh >= prediction.center_kwh
    assert any("按估算排枪" in note for note in notes)


def test_out_of_domain_missing_ambient_goes_manual():
    history = _history([3, 4, 2, 4, 3, 2], [3, 4, 2, 3, 4])
    fallback = build_cold_fallback(history)
    prediction, notes = estimate_missing_ambient(fallback, 490, 700)
    assert prediction is None
    assert any("工况超出标定范围" in note for note in notes)
    assert any("不占枪位" in note for note in notes)


def test_fallback_model_uses_two_feature_scale_consistently():
    history = _history([3, 4, 2, 4, 3, 2], [3, 4, 2, 3, 4])
    fallback = build_cold_fallback(history)
    assert len(fallback.model.scale.mean) == 2
    assert len(fallback.model.slope) == 2
    # 推理向量列数与训练缩放一致，否则 project 会抛错。
    prediction, _ = estimate_missing_ambient(fallback, 40, 120)
    assert prediction is not None


def test_gate_failure_with_fitted_model_still_routes_manual():
    # 模型可拟合但覆盖率核验未过：不得排枪，估算通道返回 None 并说明原因。
    history = _history([3, 4, 2, 4, 3, 2], [3, 4, 2, 3, 4])
    fitted = build_cold_fallback(history).model
    blocked = ColdFallback(fitted, 6, 5, 0.5, 2, False,
                           ("冷天留出实耗覆盖率 0.5 低于现行要求 0.8",))
    prediction, notes = estimate_missing_ambient(blocked, 40, 120)
    assert prediction is None
    assert any("覆盖率" in note for note in notes)
    assert any("不占枪位" in note for note in notes)
