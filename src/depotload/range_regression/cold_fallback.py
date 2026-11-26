"""气温缺报车次的冷天估算通道。

缺报车次没有气温，无法构造低温辅助负载度小时特征。为保持训练与推理的
可用特征一致，这里只用两列始终可得的特征（里程、百米爬升）在冷天历史
班次上单独拟合一个模型，并用同样不参与定上界的冷天留出班次核对实耗。
覆盖率达到现行要求（0.8）才允许按估算排枪；样本不足、覆盖率不达标或工况
落在标定域外时一律转人工，不占用枪位。
"""
from dataclasses import dataclass, replace

from ..traction_history.contracts import TractionLog
from ..traction_history.chronology import fit_scale
from .contracts import EnergyModel, Forecast
from .fitting import finite_sample_band, forecast, train

COLD_THRESHOLD_C = 5.0
COVERAGE_REQUIRED = 0.8
MIN_COLD_TRAIN = 5
# 0.8 覆盖率的有限样本秩 ceil((n+1)*0.8) 要求 n>=4 才能取得上界。
MIN_COLD_HELD = 4


def cold_features(log: TractionLog) -> tuple[float, float]:
    # 与主模型的前两列完全一致，只剔除缺报时不可得的度小时列。
    return log.distance_km, log.uphill_m / 100


def duty_cold_features(route_km: float, estimated_climb: float) -> tuple[float, float]:
    return route_km, estimated_climb / 100


@dataclass(frozen=True, slots=True)
class ColdFallback:
    model: EnergyModel | None
    train_rows: int
    held_rows: int
    cover_share: float | None
    covered: int
    eligible: bool
    reasons: tuple[str, ...]

    @property
    def reasons_text(self) -> str:
        return "；".join(self.reasons)


def _cold_split(history) -> tuple[tuple[TractionLog, ...], tuple[TractionLog, ...]]:
    early = tuple(row for row in history.earlier if row.outside_c < COLD_THRESHOLD_C)
    held = tuple(row for row in history.held_out if row.outside_c < COLD_THRESHOLD_C)
    return early, held


def build_cold_fallback(history, ridge: float = 2.0) -> ColdFallback:
    early, held = _cold_split(history)
    reasons = []
    if len(early) < MIN_COLD_TRAIN:
        reasons.append(f"冷天拟合班次不足（{len(early)}/{MIN_COLD_TRAIN}）")
    if len(held) < MIN_COLD_HELD:
        reasons.append(f"冷天留出班次不足（{len(held)}/{MIN_COLD_HELD}）")
    if reasons:
        return ColdFallback(None, len(early), len(held), None, 0, False, tuple(reasons))
    scale = fit_scale((cold_features(row) for row in early))
    cold_history = replace(history, earlier=early, held_out=held, scale=scale)
    model = train(cold_history, ridge, feature_fn=cold_features)
    band = finite_sample_band(model.calibration, COVERAGE_REQUIRED)
    if band is None:
        return ColdFallback(model, len(early), len(held), None, 0, False,
                            ("冷天留出校准样本不足，无法确认覆盖率",))
    errors = [abs(row.response - model.predict_center(cold_features(row))) for row in held]
    covered = sum(error <= band for error in errors)
    share = covered / len(held)
    if share < COVERAGE_REQUIRED:
        return ColdFallback(model, len(early), len(held), round(share, 5), covered, False,
                            (f"冷天留出实耗覆盖率 {round(share, 4)} 低于现行要求 {COVERAGE_REQUIRED}",))
    return ColdFallback(model, len(early), len(held), round(share, 5), covered, True, ())


def estimate_missing_ambient(fallback: ColdFallback, route_km: float,
                             estimated_climb: float) -> tuple[Forecast | None, tuple[str, ...]]:
    """返回缺报车次的估算与处置标记。不可用时给出人工原因且不产生估算。"""
    notes = ["气温缺报，采用冷天两特征估算通道"]
    if fallback.model is None or not fallback.eligible:
        notes.extend(fallback.reasons)
        notes.append("转人工点验，不占枪位")
        return None, tuple(notes)
    prediction = forecast(fallback.model, duty_cold_features(route_km, estimated_climb),
                          COVERAGE_REQUIRED)
    if prediction.flags:
        notes.extend(prediction.flags)
        notes.append("转人工点验，不占枪位")
        return None, tuple(notes)
    notes.append(f"冷天留出覆盖率 {fallback.cover_share} 达标，按估算排枪")
    return prediction, tuple(notes)


def fallback_evidence(fallback: ColdFallback) -> dict:
    return {
        "channel": "气温缺报冷天估算",
        "cold_threshold_c": COLD_THRESHOLD_C,
        "train_rows": fallback.train_rows,
        "held_out_rows": fallback.held_rows,
        "coverage_required": COVERAGE_REQUIRED,
        "coverage_share": fallback.cover_share,
        "covered_rows": fallback.covered,
        "eligible": fallback.eligible,
        "reasons": fallback.reasons_text,
    }
