"""封袋量尺仲裁领域逻辑的单元测试。

数值用例均手工核算，覆盖：
* 短尺删失缝的误差下界与无界上界；
* 匈牙利配对的最小/最大两端与下限可行性；
* 交接 / 退回 / 留质检 / 查袋 四类判定；
* 并发领袋只交一方、同请求键重试幂等、夜班拆封被拒；
* 原封留样给质检、拆封完整性校验、拆封后重判。
"""
import math

import pytest

from src.domain.sealed_bag import (
    Custody,
    CustodyConflict,
    IntegrityError,
    Joint,
    MatchingError,
    Outcome,
    Party,
    Reading,
    RoleViolation,
    SealedBag,
    evaluate_batch,
    rejudge,
)


def readings(values):
    return [Reading(value=v) for v in values]


# --------------------------------------------------------------------------- #
# 1. 纯封袋缝：两端都有限，验证匈牙利最小/最大配对与下限可行性
# --------------------------------------------------------------------------- #
def test_bagged_hungarian_min_max_extremes():
    # 两缝下限均为 0，读数 {10, 14}，预测 p0=10, p1=12，任何配对都可行。
    joints = [
        Joint("J0", lower=0.0, predicted=10.0),
        Joint("J1", lower=0.0, predicted=12.0),
    ]
    bagged = {"J0", "J1"}
    report = evaluate_batch(joints, bagged, readings([10.0, 14.0]))

    # 最小总误差：10->J0(0), 14->J1(2) => 总 2，MAE 1
    assert report["min_assignment"] == {"J0": 10.0, "J1": 14.0}
    assert report["mae_min"] == 1.0
    # 最大总误差：14->J0(4), 10->J1(2) => 总 6，MAE 3
    assert report["max_assignment"] == {"J0": 14.0, "J1": 10.0}
    assert report["mae_max"] == 3.0
    assert report["censored_count"] == 0


def test_lower_bound_blocks_assignment_check_bag():
    # J0 下限 12：读数 10 配不进任何缝（10 < 12 且 10 < 12），凑不齐完美匹配。
    joints = [
        Joint("J0", lower=12.0, predicted=13.0),
        Joint("J1", lower=12.0, predicted=15.0),
    ]
    with pytest.raises(MatchingError):
        evaluate_batch(joints, {"J0", "J1"}, readings([10.0, 16.0]))


def test_lower_bound_steers_feasible_matching():
    # J0 下限 11，迫使 10 只能给 J1、14 给 J0，唯一可行配对。
    joints = [
        Joint("J0", lower=11.0, predicted=10.0),
        Joint("J1", lower=0.0, predicted=12.0),
    ]
    report = evaluate_batch(joints, {"J0", "J1"}, readings([10.0, 14.0]))
    expected = {"J0": 14.0, "J1": 10.0}
    assert report["min_assignment"] == expected
    assert report["max_assignment"] == expected
    # 成本：|14-10| + |10-12| = 6，MAE 3
    assert report["mae_min"] == 3.0
    assert report["mae_max"] == 3.0


# --------------------------------------------------------------------------- #
# 2. 四类判定
# --------------------------------------------------------------------------- #
def test_handoff_when_worst_meets_threshold():
    # J0 下限 11 迫使 14->J0、10->J1（唯一配对）；预测使两条误差都为 1，MAE=1。
    joints = [
        Joint("J0", lower=11.0, predicted=13.0),  # 14 -> J0，误差 1
        Joint("J1", lower=0.0, predicted=11.0),   # 10 -> J1，误差 1
    ]
    report = evaluate_batch(joints, {"J0", "J1"}, readings([10.0, 14.0]))
    assert report["mae_min"] == 1.0
    assert report["mae_max"] == 1.0
    assert report["outcome"] == Outcome.HANDOFF


def test_return_when_best_exceeds_threshold():
    # 读数 {10,14}，预测都在 0 附近：最小总误差 24（10+14），MAE=12 > 2.5。
    joints = [
        Joint("J0", lower=0.0, predicted=0.0),
        Joint("J1", lower=0.0, predicted=0.0),
    ]
    report = evaluate_batch(joints, {"J0", "J1"}, readings([10.0, 14.0]))
    assert report["mae_min"] == 12.0
    assert report["outcome"] == Outcome.RETURN


def test_retain_when_bounds_straddle_threshold():
    # 第一个用例：mae_min=1 <= 2.5 < mae_max=3 -> 留质检
    joints = [
        Joint("J0", lower=0.0, predicted=10.0),
        Joint("J1", lower=0.0, predicted=12.0),
    ]
    report = evaluate_batch(joints, {"J0", "J1"}, readings([10.0, 14.0]))
    assert report["outcome"] == Outcome.RETAIN
    assert report["mae_min"] <= report["threshold"] < report["mae_max"]


def test_retain_when_censored_makes_max_unbounded():
    # 一精确缝（误差 0）+ 一删失缝（pred=lower=5，下界 max(0,5-5)=0）：
    # mae_min=0，mae_max=+inf -> 留质检
    joints = [
        Joint("J0", lower=0.0, predicted=5.0, measured=5.0),
        Joint("J1", lower=5.0, predicted=5.0),  # 删失，下界 0
    ]
    report = evaluate_batch(joints, bagged_ids=set(), readings=[])
    assert report["mae_min"] == 0.0
    assert report["mae_max"] == math.inf
    assert report["censored_count"] == 1
    assert report["outcome"] == Outcome.RETAIN


def test_censored_lower_bound_uses_predicted_minus_lower():
    # 删失缝 predicted=8, lower=5：误差下界 = max(0, 8-5)=3；精确缝误差 1。
    joints = [
        Joint("J0", lower=0.0, predicted=10.0, measured=11.0),  # 精确误差 1
        Joint("J1", lower=5.0, predicted=8.0),                  # 删失下界 3
    ]
    report = evaluate_batch(joints, set(), [])
    assert report["mae_min"] == 2.0  # (1+3)/2
    assert report["mae_max"] == math.inf


def test_exact_only_batch_is_fully_determined():
    joints = [
        Joint("J0", lower=0.0, predicted=5.0, measured=6.0),  # 误差 1
        Joint("J1", lower=0.0, predicted=5.0, measured=8.0),  # 误差 3
    ]
    report = evaluate_batch(joints, set(), [])
    assert report["mae_min"] == report["mae_max"] == 2.0
    assert report["outcome"] == Outcome.HANDOFF


def test_mixed_exact_bagged_censored_weighting():
    # 精确 J0：measured=6, pred=5 -> 误差 1
    # 封袋 J1(pred=10)、J2(pred=12)，读数 {10,14}，下限 0：最小总 2，最大总 6
    # 删失 J3：pred=5, lower=5 -> 下界 0，且使最大端无界
    joints = [
        Joint("J0", lower=0.0, predicted=5.0, measured=6.0),
        Joint("J1", lower=0.0, predicted=10.0),
        Joint("J2", lower=0.0, predicted=12.0),
        Joint("J3", lower=5.0, predicted=5.0),
    ]
    report = evaluate_batch(joints, {"J1", "J2"}, readings([10.0, 14.0]))
    assert report["mae_min"] == (1 + 0 + 2) / 4     # 精确1 + 封袋最小2 + 删失0
    assert report["mae_max"] == math.inf
    assert report["outcome"] == Outcome.RETAIN


def test_reading_count_mismatch_is_check_bag():
    joints = [Joint("J0", lower=0.0, predicted=1.0)]
    with pytest.raises(MatchingError):
        evaluate_batch(joints, {"J0"}, readings([1.0, 2.0]))


def test_empty_batch_rejected():
    with pytest.raises(ValueError):
        evaluate_batch([], set(), [])


def test_snapshot_maps_matching_failure_to_check_bag():
    bag = SealedBag(
        "B1",
        [Joint("J0", lower=12.0, predicted=13.0), Joint("J1", lower=12.0, predicted=15.0)],
        {"J0", "J1"},
        readings([10.0, 16.0]),
    )
    report = bag.snapshot()
    assert report["outcome"] == Outcome.CHECK_BAG


# --------------------------------------------------------------------------- #
# 3. 并发领袋：只交一方、重试幂等、不改去向
# --------------------------------------------------------------------------- #
def _bag():
    return SealedBag(
        "B1",
        [Joint("J0", lower=0.0, predicted=10.0), Joint("J1", lower=0.0, predicted=12.0)],
        {"J0", "J1"},
        readings([10.0, 14.0]),
    )


def test_concurrent_claim_goes_to_single_party():
    custody = Custody()
    custody.register(_bag())
    first = custody.claim("B1", Party.NIGHT_SHIFT, "req-1")
    assert first.claimed_by == Party.NIGHT_SHIFT
    # 另一方并发来领被拒，去向不改
    with pytest.raises(CustodyConflict):
        custody.claim("B1", Party.QA, "req-2")
    assert custody.get("B1").claimed_by == Party.NIGHT_SHIFT


def test_claim_retry_same_key_is_idempotent():
    custody = Custody()
    custody.register(_bag())
    custody.claim("B1", Party.NIGHT_SHIFT, "req-1")
    again = custody.claim("B1", Party.NIGHT_SHIFT, "req-1")  # 同键重试
    assert again.claim_key == "req-1"
    assert again.claimed_by == Party.NIGHT_SHIFT


def test_claim_retry_new_key_does_not_reroute():
    custody = Custody()
    custody.register(_bag())
    custody.claim("B1", Party.NIGHT_SHIFT, "req-1")
    with pytest.raises(CustodyConflict):
        custody.claim("B1", Party.NIGHT_SHIFT, "req-other")  # 同方换键也冲突
    assert custody.get("B1").claim_key == "req-1"


# --------------------------------------------------------------------------- #
# 4. 原封留样、夜班拆封被拒、质检拆封仲裁
# --------------------------------------------------------------------------- #
def test_night_shift_cannot_open_sealed_bag():
    custody = Custody()
    custody.register(_bag())
    custody.claim("B1", Party.NIGHT_SHIFT, "req-1")
    with pytest.raises(RoleViolation):
        custody.open_for_arbitration("B1", Party.NIGHT_SHIFT, {"J0": 10.0, "J1": 14.0})
    assert custody.get("B1").sealed is True  # 封条仍在


def test_release_to_qa_keeps_sample_intact_and_waits():
    custody = Custody()
    custody.register(_bag())
    bag = custody.release_to_qa("B1", Party.QA)
    assert bag.claimed_by == Party.QA
    assert bag.sealed is True  # 留给质检，原封不动等再测
    # 夜班此时也不能抽走
    with pytest.raises(RoleViolation):
        custody.release_to_qa("B1", Party.NIGHT_SHIFT)


def test_night_shift_cannot_release_to_qa():
    custody = Custody()
    custody.register(_bag())
    with pytest.raises(RoleViolation):
        custody.release_to_qa("B1", Party.NIGHT_SHIFT)


def test_open_for_arbitration_rejudges_handoff():
    custody = Custody()
    custody.register(_bag())
    custody.release_to_qa("B1", Party.QA)
    # 认回配对：10->J0(误差0), 14->J1(误差2) => MAE 1，达标交接
    report = custody.open_for_arbitration("B1", Party.QA, {"J0": 10.0, "J1": 14.0})
    assert report["outcome"] == Outcome.HANDOFF
    assert report["mae_min"] == report["mae_max"] == 1.0
    assert custody.get("B1").sealed is False
    assert custody.get("B1").opened_by == Party.QA


def test_open_for_arbitration_rejudges_return():
    bag = SealedBag(
        "B2",
        [Joint("J0", lower=0.0, predicted=0.0), Joint("J1", lower=0.0, predicted=0.0)],
        {"J0", "J1"},
        readings([10.0, 14.0]),
    )
    custody = Custody()
    custody.register(bag)
    custody.release_to_qa("B2", Party.QA)
    report = custody.open_for_arbitration("B2", Party.QA, {"J0": 10.0, "J1": 14.0})
    assert report["outcome"] == Outcome.RETURN
    assert report["mae_min"] == 12.0


def test_open_rejects_tampered_readings():
    custody = Custody()
    custody.register(_bag())
    custody.release_to_qa("B1", Party.QA)
    # 读数多重集合与留样不符（掉包）
    with pytest.raises(IntegrityError):
        custody.open_for_arbitration("B1", Party.QA, {"J0": 10.0, "J1": 99.0})
    assert custody.get("B1").sealed is True


def test_open_rejects_wrong_joint_coverage():
    custody = Custody()
    custody.register(_bag())
    custody.release_to_qa("B1", Party.QA)
    with pytest.raises(IntegrityError):
        custody.open_for_arbitration("B1", Party.QA, {"J0": 10.0, "JX": 14.0})


def test_cannot_reopen_bag():
    custody = Custody()
    custody.register(_bag())
    custody.release_to_qa("B1", Party.QA)
    custody.open_for_arbitration("B1", Party.QA, {"J0": 10.0, "J1": 14.0})
    with pytest.raises(RoleViolation):
        custody.open_for_arbitration("B1", Party.QA, {"J0": 10.0, "J1": 14.0})


# --------------------------------------------------------------------------- #
# 5. 拆封后仍有未再测删失缝 -> 继续留质检；全部再测后定论
# --------------------------------------------------------------------------- #
def test_rejudge_retains_when_censored_not_remeasured():
    joints = [
        Joint("J0", lower=0.0, predicted=10.0),  # 封袋
        Joint("J1", lower=5.0, predicted=8.0),   # 删失，质检尚未再测
    ]
    # 仅认回封袋缝，删失缝未再测
    report = rejudge(joints, {"J0"}, {"J0": 10.0})
    assert report["outcome"] == Outcome.RETAIN
    assert report["mae_max"] == math.inf
    assert report["censored_count"] == 1


def test_rejudge_conclusive_after_qa_remeasures_all():
    joints = [
        Joint("J0", lower=0.0, predicted=10.0),  # 封袋 -> 认回 10，误差 0
        Joint("J1", lower=5.0, predicted=8.0),   # 删失 -> 再测 9，误差 1
    ]
    report = rejudge(joints, {"J0"}, confirmed={"J0": 10.0}, measured={"J1": 9.0})
    assert report["outcome"] == Outcome.HANDOFF
    assert report["mae_min"] == report["mae_max"] == 0.5
    assert report["censored_count"] == 0
