"""封袋量尺仲裁 (sealed-bag manual ruler arbitration).

业务背景
========
部分伸缩缝无法用短尺直接量到磨耗：短尺“到顶”，只能登记一个磨耗下限
``lower``，真实磨耗 ``w >= lower`` 是右删失 (right-censored) 的。

缝分三类
--------
1. 精确缝：已拿到精确磨耗 ``measured``，误差固定为 ``|measured-predicted|``。
2. 封袋缝：短尺到顶后用长尺复测，读数不写缝号、连同缝号封进同一袋；读数
   是精确值，只是与缝的配对未知。读数 ``r`` 只能配给满足 ``r >= lower`` 的缝。
3. 删失缝：短尺到顶、又没有长尺复测（不在任何袋里），误差只有下界
   ``max(0, predicted-lower)``，上界为 +inf。

本模块只做纯领域计算与封袋保管状态机，不触碰数据库或 HTTP，便于单测。

口径
====
* 预测磨耗记为 ``predicted``，平均绝对误差 MAE = mean(|measured - predicted|)。
* 封袋缝：在所有可行配对（``r >= lower`` 的二分图完美匹配）下，用匈牙利算法
  求总绝对误差能取到的最小/最大两端；成本 ``|r - predicted|``，``lower`` 只
  用于判定配对是否可行。
* 删失缝：固定下界并入最小端；只要还存在删失缝，整批最大端即为 +inf。
* 整批 MAE 两端 = (精确缝固定误差 + 删失缝下界 + 封袋配对端) / 缝总数。

判定（threshold 默认沿用交接门槛 2.5）
=====================================
* 最坏端 (mae_max) 也达标        -> ``handoff`` 交接
* 最好端 (mae_min) 也超标        -> ``return`` 退回
* 两端跨过门槛 / 最大端无界       -> ``retain`` 留质检等再测
* 袋内读数凑不齐可行配对         -> ``check_bag`` 查袋
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment


DEFAULT_THRESHOLD = 2.5
# 远大于任何可行成本的有限罚值，仅用于把不可行边踢出匈牙利分配。
_INFEASIBLE = 1e15


class Outcome(StrEnum):
    HANDOFF = "handoff"      # 最坏也达标，交接
    RETURN = "return"        # 最好也超标，退回
    RETAIN = "retain"        # 跨门槛/无界，原封留质检等再测
    CHECK_BAG = "check_bag"  # 配不齐，查袋


class Party(StrEnum):
    NIGHT_SHIFT = "night_shift"  # 夜班（想拆封认号赶交接的一方）
    QA = "qa"                    # 质检（原封留样、负责仲裁的一方）


class SealedBagError(Exception):
    """封袋流程的领域错误基类。"""


class MatchingError(SealedBagError):
    """袋内读数与桥缝凑不齐满足下限约束的一一配对。"""


class CustodyConflict(SealedBagError):
    """封袋已被另一方领取，并发起领袋存在冲突。"""


class RoleViolation(SealedBagError):
    """当前角色无权执行该操作（如夜班拆封留样袋）。"""


class IntegrityError(SealedBagError):
    """拆封认回的读数与留样袋内读数不一致，留样完整性被破坏。"""


@dataclass(frozen=True)
class Joint:
    """一条伸缩缝。

    ``lower`` 是短尺到顶登记的磨耗下限；``measured`` 为空表示没有精确磨耗，
    需进入长尺封袋（封袋缝）或保持右删失（删失缝）。
    """

    id: str
    lower: float
    predicted: float
    measured: Optional[float] = None

    @property
    def is_exact(self) -> bool:
        return self.measured is not None


@dataclass(frozen=True)
class Reading:
    """封在袋里的一支长尺读数（封袋时不带缝号）。"""

    value: float
    label: Optional[str] = None


def _round(value: float) -> float:
    return value if not math.isfinite(value) else round(value, 6)


def _hungarian(bagged: list[Joint], readings: list[Reading], maximize: bool) -> tuple[float, dict[str, float]]:
    """在可行二分图上求总绝对误差的最小/最大完美匹配。

    行=封袋缝，列=袋内读数；边可行当且仅当 ``reading.value >= joint.lower``，
    成本为 ``|reading.value - joint.predicted|``。linear_sum_assignment 始终做
    最小化，最大化用 ``M - cost`` 转换。凑不齐完美匹配抛 :class:`MatchingError`。
    返回 (总成本, {缝号: 配到的读数})。
    """
    n = len(bagged)
    feasible = [[reading.value >= joint.lower for reading in readings] for joint in bagged]
    cost = [[abs(reading.value - joint.predicted) for reading in readings] for joint in bagged]
    ceiling = max((cost[r][c] for r in range(n) for c in range(n) if feasible[r][c]), default=0.0)

    matrix = np.empty((n, n), dtype=float)
    for r in range(n):
        for c in range(n):
            if not feasible[r][c]:
                matrix[r, c] = _INFEASIBLE  # 不可行边统一重罚，最小化时不会被选中
            elif maximize:
                matrix[r, c] = ceiling - cost[r][c]
            else:
                matrix[r, c] = cost[r][c]

    row_ind, col_ind = linear_sum_assignment(matrix)
    pairs = list(zip(row_ind.tolist(), col_ind.tolist()))
    if any(not feasible[r][c] for r, c in pairs):
        raise MatchingError("袋内读数与桥缝无法按读数不低于下限的约束一一配对。")

    total = sum(cost[r][c] for r, c in pairs)
    assignment = {bagged[r].id: readings[c].value for r, c in pairs}
    return total, assignment


def evaluate_batch(
    joints: list[Joint],
    bagged_ids: set[str],
    readings: list[Reading],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """未拆封整批 MAE 能取到的两端，并给出交接判定。

    ``bagged_ids`` 标明哪些缝有长尺读数封在袋里（这些缝必须没有精确
    ``measured``）；其余无精确值的缝即为右删失缝。``readings`` 数量须与
    封袋缝数相等，否则按配不齐处理。
    """
    if not joints:
        raise ValueError("整批至少要包含一条伸缩缝。")

    exact = [joint for joint in joints if joint.is_exact]
    bagged = [joint for joint in joints if (not joint.is_exact) and joint.id in bagged_ids]
    censored = [joint for joint in joints if (not joint.is_exact) and joint.id not in bagged_ids]

    if len(bagged) != len(bagged_ids):
        raise MatchingError("封袋缝编号与批次对不上，存在未知缝号。")
    if len(readings) != len(bagged):
        raise MatchingError(
            f"封袋读数 {len(readings)} 支与封袋缝 {len(bagged)} 条数量不一致，无法一一配对。"
        )

    n = len(joints)
    exact_error = sum(abs(joint.measured - joint.predicted) for joint in exact)  # type: ignore[arg-type]
    censored_lower = sum(max(0.0, joint.predicted - joint.lower) for joint in censored)

    min_map: dict[str, float] = {}
    max_map: dict[str, float] = {}
    if bagged:
        min_assign, min_map = _hungarian(bagged, readings, maximize=False)
        max_assign, max_map = _hungarian(bagged, readings, maximize=True)
    else:
        min_assign = max_assign = 0.0

    mae_min = (exact_error + censored_lower + min_assign) / n
    # 仍有右删失缝时其误差上界无界，整批最大端为 +inf；否则封袋配对端有限。
    mae_max = math.inf if censored else (exact_error + max_assign) / n

    return {
        "outcome": _decide(mae_min, mae_max, threshold),
        "threshold": threshold,
        "joint_count": n,
        "exact_count": len(exact),
        "bagged_count": len(bagged),
        "censored_count": len(censored),
        "mae_min": _round(mae_min),
        "mae_max": _round(mae_max),
        "min_assignment": min_map,
        "max_assignment": max_map,
    }


def _decide(mae_min: float, mae_max: float, threshold: float) -> Outcome:
    if mae_max <= threshold:
        return Outcome.HANDOFF  # 最坏也达标
    if mae_min > threshold:
        return Outcome.RETURN  # 最好也超标
    return Outcome.RETAIN      # 两端跨门槛，或最大端无界 -> 留质检再测


def rejudge(
    joints: list[Joint],
    bagged_ids: set[str],
    confirmed: dict[str, float],
    measured: Optional[dict[str, float]] = None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """拆封认号（及质检再测）后按确认配对重判，结论确定、不再保留无界端。

    ``confirmed``：拆封后认回的 {封袋缝号: 长尺读数}，须覆盖全部封袋缝。
    ``measured``：质检对原删失缝再测得到的 {缝号: 精确磨耗}；未再测的删失缝
    仍无精确值，结论只能是 ``retain``（无法证明最坏端达标）。
    """
    measured = measured or {}
    if set(confirmed) != bagged_ids:
        raise IntegrityError("认回配对必须覆盖且仅覆盖袋内全部封袋缝。")

    resolved: list[Joint] = []
    for joint in joints:
        if joint.is_exact:
            resolved.append(joint)
        elif joint.id in confirmed:
            resolved.append(Joint(joint.id, joint.lower, joint.predicted, confirmed[joint.id]))
        elif joint.id in measured:
            resolved.append(Joint(joint.id, joint.lower, joint.predicted, measured[joint.id]))
        else:
            resolved.append(joint)  # 仍右删失

    n = len(resolved)
    if any(not joint.is_exact for joint in resolved):
        lower = sum(
            abs(joint.measured - joint.predicted) if joint.is_exact
            else max(0.0, joint.predicted - joint.lower)
            for joint in resolved
        ) / n
        return {
            "outcome": Outcome.RETAIN,
            "threshold": threshold,
            "joint_count": n,
            "exact_count": sum(joint.is_exact for joint in resolved),
            "bagged_count": 0,
            "censored_count": sum(not joint.is_exact for joint in resolved),
            "mae_min": _round(lower),
            "mae_max": math.inf,
            "min_assignment": {},
            "max_assignment": {},
        }

    exact_mae = sum(abs(joint.measured - joint.predicted) for joint in resolved) / n  # type: ignore[arg-type]
    outcome = Outcome.HANDOFF if exact_mae <= threshold else Outcome.RETURN
    return {
        "outcome": outcome,
        "threshold": threshold,
        "joint_count": n,
        "exact_count": n,
        "bagged_count": 0,
        "censored_count": 0,
        "mae_min": _round(exact_mae),
        "mae_max": _round(exact_mae),
        "min_assignment": {},
        "max_assignment": {},
    }


@dataclass
class SealedBag:
    """一袋原封留样的长尺读数及其配对缝，带并发领取与拆封仲裁状态。"""

    bag_id: str
    joints: list[Joint]
    bagged_ids: set[str]
    readings: list[Reading]
    threshold: float = DEFAULT_THRESHOLD
    sealed: bool = True
    claimed_by: Optional[Party] = None
    claim_key: Optional[str] = None
    opened_by: Optional[Party] = None
    last_report: Optional[dict] = None
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def snapshot(self) -> dict:
        """未拆封时按封袋口径算一次两端判定（不改变封条状态）。"""
        with self._lock:
            if not self.sealed:
                raise RoleViolation("袋已拆封，应使用拆封后的重判结果而非封袋快照。")
            try:
                report = evaluate_batch(self.joints, self.bagged_ids, self.readings, self.threshold)
            except MatchingError:
                report = {"outcome": Outcome.CHECK_BAG, "bag_id": self.bag_id,
                          "threshold": self.threshold, "joint_count": len(self.joints)}
            self.last_report = report
            return report


class Custody:
    """封袋保管处：处理双方并发领袋、留样仲裁与拆封重判（线程安全）。"""

    def __init__(self) -> None:
        self._bags: dict[str, SealedBag] = {}
        self._global = threading.RLock()

    def register(self, bag: SealedBag) -> SealedBag:
        with self._global:
            if bag.bag_id in self._bags:
                raise ValueError(f"封袋 {bag.bag_id} 已登记。")
            self._bags[bag.bag_id] = bag
            return bag

    def get(self, bag_id: str) -> SealedBag:
        with self._global:
            try:
                return self._bags[bag_id]
            except KeyError:
                raise KeyError(f"找不到封袋 {bag_id}。") from None

    def claim(self, bag_id: str, party: Party, request_key: str) -> SealedBag:
        """并发领袋只交一方；同一 ``request_key`` 重试幂等、不改换去向。

        * 空袋：领取成功，记下方与请求键。
        * 同方同请求键重试：原样返回（幂等），去向不变。
        * 同方不同请求键 / 另一方来领：冲突拒绝，绝不改换已决定的去向。
        """
        bag = self.get(bag_id)
        with bag._lock:
            if bag.claimed_by is None:
                bag.claimed_by = party
                bag.claim_key = request_key
                return bag
            if bag.claimed_by == party and bag.claim_key == request_key:
                return bag  # 幂等重试
            raise CustodyConflict(
                f"封袋已归 {bag.claimed_by.value} 领取，{party.value} 的并发/重复领取被拒绝。"
            )

    def release_to_qa(self, bag_id: str, actor: Party) -> SealedBag:
        """留样给质检：仅质检可接收；夜班无权把留样袋从质检流程中抽走。"""
        bag = self.get(bag_id)
        with bag._lock:
            if actor != Party.QA:
                raise RoleViolation("原封留样仅供质检仲裁，夜班不得领取或拆封。")
            # 交给质检即确定去向：质检持袋等待再测，任何重试都不改换。
            bag.claimed_by = Party.QA
            bag.claim_key = bag.claim_key or "qa-arbitration"
            return bag

    def open_for_arbitration(
        self,
        bag_id: str,
        actor: Party,
        confirmed: dict[str, float],
        measured: Optional[dict[str, float]] = None,
    ) -> dict:
        """拆封认号并按确认配对重判。只有质检能拆；夜班拆封一律拒绝。

        拆封前校验认回读数与留样袋读数的多重集合一致，防止掉包；并要求认回
        配对覆盖全部封袋缝。通过后才解封并调用 :func:`rejudge` 给出确定结论。
        """
        bag = self.get(bag_id)
        with bag._lock:
            if actor != Party.QA:
                raise RoleViolation("夜班想拆封认号赶交接被拒绝：留样须原封留给质检仲裁。")
            if not bag.sealed:
                raise RoleViolation("封袋已拆封，不能重复拆封。")

            if sorted(confirmed.values()) != sorted(reading.value for reading in bag.readings):
                raise IntegrityError("认回读数与留样袋内读数不一致，留样完整性校验失败。")
            if set(confirmed) != bag.bagged_ids:
                raise IntegrityError("认回配对必须覆盖且仅覆盖袋内全部封袋缝。")

            bag.sealed = False
            bag.opened_by = Party.QA
            report = rejudge(bag.joints, bag.bagged_ids, confirmed, measured, bag.threshold)
            report = {"bag_id": bag.bag_id, **report}
            bag.last_report = report
            return report
