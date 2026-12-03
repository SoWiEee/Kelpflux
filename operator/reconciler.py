"""Per-pool reconcile — the core decision loop.

_process_pool runs once per pool key per reconcile event. It pulls cluster
state, evaluates the policy, and dispatches the decision to one of
ScaleActionsMixin's actuators (_do_scale_up / _do_scale_down / _do_keep).

Mixin pattern: reads ``self.client``, ``self.cfg``, ``self.policy``,
``self.collector``, ``self._provisioning``, ``self._checkpoint_missing_since``,
``self.last_scale_action_at``, ``self.logger``.
Split out of operator/app.py in v5 review C2.
"""
from __future__ import annotations

import time
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collector import ClusterStateCollector
    from policy import CheckpointAwareQueuePolicy

import otel as _otel

from metrics import (
    _CURRENT_REPLICAS,
    _GHOST_DETECTED_TOTAL,
    _GHOST_JOBS_PRESENT,
    _PODS_READY,
    _PROVISIONING_LATENCY,
    _PROVISIONING_TIMEOUT_TOTAL,
)
from models import PartitionConfig
from scale_actions import (
    ScaleActionsMixin,
    _LAST_SCALE_ACTION_ANNOTATION,
    _PROVISIONING_ANNOTATION,
    _PROVISIONING_RETRY_ANNOTATION,
)


class ReconcilerMixin(ScaleActionsMixin):
    """Per-pool reconcile entry point."""

    collector: ClusterStateCollector
    policy: CheckpointAwareQueuePolicy
    _checkpoint_missing_since: dict[str, float]

    def _set_annotation(self, key: str, name: str, value: str) -> None:
        try:
            self.client.set_annotation("statefulset", key, name, value)
        except Exception:  # noqa: BLE001
            pass

    def _process_pool(self, partition_cfg: PartitionConfig, all_states: dict) -> None:
        key = partition_cfg.worker_statefulset
        try:
            state = all_states[key]
            _CURRENT_REPLICAS.labels(pool=key).set(state.current_replicas)

            # Pods-ready gauge + provisioning latency tracking
            ready = self.client.get_ready_replicas(key)
            _PODS_READY.labels(pool=key).set(ready)
            if key in self._provisioning:
                prov_start, prov_from, prov_target, prov_ctx = self._provisioning[key]
                if ready >= prov_target:
                    latency = time.time() - prov_start
                    if _otel.enabled():
                        with _otel.start_span(
                            "k8s_provisioning",
                            parent_context=prov_ctx,
                            attributes={
                                "pool": key,
                                "target_replicas": prov_target,
                                "latency_seconds": latency,
                            },
                            start_time_ns=int(prov_start * 1e9),
                        ):
                            tid = _otel.current_trace_id()
                        _PROVISIONING_LATENCY.labels(pool=key).observe(
                            latency,
                            exemplar={"traceID": tid} if tid else None,
                        )
                    else:
                        _PROVISIONING_LATENCY.labels(pool=key).observe(latency)
                    self._provisioning.pop(key, None)
                    self._provisioning_retry_at.pop(key, None)
                    self._set_annotation(key, _PROVISIONING_ANNOTATION, "")
                    self._set_annotation(key, _PROVISIONING_RETRY_ANNOTATION, "")
                    # NodeAddr is a stable per-worker ClusterIP. Resume only
                    # new ordinals; a global reconfigure can reset other nodes.
                    try:
                        for i in range(prov_from, prov_target):
                            self.client.resume_slurm_node(
                                f"{partition_cfg.worker_statefulset}-{i}"
                            )
                    except Exception:  # noqa: BLE001
                        pass
                elif (
                    self.cfg.provisioning_timeout_seconds > 0
                    and time.time() - prov_start >= self.cfg.provisioning_timeout_seconds
                ):
                    for i in range(prov_from, prov_target):
                        try:
                            self.client.future_slurm_node(
                                f"{partition_cfg.worker_statefulset}-{i}",
                                reason="provisioning-timeout",
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    self.client.patch_replicas(key, prov_from)
                    now = time.time()
                    retry_at = now + self.cfg.provisioning_retry_seconds
                    self.last_scale_action_at[key] = now
                    self._provisioning_retry_at[key] = retry_at
                    self._provisioning.pop(key, None)
                    self._set_annotation(key, _PROVISIONING_ANNOTATION, "")
                    self._set_annotation(key, _LAST_SCALE_ACTION_ANNOTATION, str(now))
                    self._set_annotation(key, _PROVISIONING_RETRY_ANNOTATION, str(retry_at))
                    _PROVISIONING_TIMEOUT_TOTAL.labels(pool=key).inc()
                    self.logger.emit(
                        "provisioning_timeout",
                        level="WARN",
                        statefulset=key,
                        from_replicas=prov_from,
                        target_replicas=prov_target,
                        ready_replicas=ready,
                        timeout_seconds=self.cfg.provisioning_timeout_seconds,
                        retry_after_seconds=self.cfg.provisioning_retry_seconds,
                        remediation="check pod scheduling events and node capacity",
                    )

            # E7 hardening — ghost-job detector. If slurmrestd reports
            # running jobs but the StatefulSet has scaled to zero AND no
            # pod is Ready, those "running" jobs are orphaned: their
            # worker pod died without slurmd reporting the epilog, so
            # the controller's job table is wedged. Left untreated this
            # blocks every future scale-up (no pending → scheduler hands
            # off → no pod → loop). We surface it via metric + log so
            # alerting can page; we deliberately don't auto-recover
            # because the safe recovery (scontrol DOWN/RESUME on each
            # node, or ``kubectl delete pod slurm-controller-0``) has a
            # non-trivial blast radius if mis-fired during a real burst.
            ghost = (state.current_replicas == 0 and ready == 0
                     and state.running_jobs > 0)
            _GHOST_JOBS_PRESENT.labels(pool=key).set(1 if ghost else 0)
            if ghost:
                _GHOST_DETECTED_TOTAL.labels(pool=key).inc()
                self.logger.emit(
                    "ghost_jobs_detected",
                    policy=self.cfg.policy_name,
                    partition=partition_cfg.partition,
                    statefulset=key,
                    running_jobs=state.running_jobs,
                    current_replicas=state.current_replicas,
                    ready_replicas=ready,
                    severity="warning",
                    remediation=(
                        "scontrol update NodeName=<pool>-[0-N] State=DOWN; "
                        "sleep 2; State=RESUME — or kubectl delete pod "
                        "slurm-controller-0 to force slurmctld state rebuild. "
                        "See docs/note.md #16."
                    ),
                )

            checkpoint_age = self.collector.get_checkpoint_age_seconds(partition_cfg.checkpoint_path)

            # Track when the checkpoint file was first seen as missing so the
            # grace period in evaluate() can allow early scale-downs.
            if partition_cfg.checkpoint_path and checkpoint_age is None:
                self._checkpoint_missing_since.setdefault(key, time.time())
            else:
                self._checkpoint_missing_since.pop(key, None)
            _missing_first = self._checkpoint_missing_since.get(key)
            _missing_since = (time.time() - _missing_first) if _missing_first is not None else None

            decision = self.policy.evaluate(partition_cfg, state, checkpoint_age, _missing_since)

            now = time.time()
            cooldown_elapsed = now - self.last_scale_action_at[key]
            cooldown_remaining = max(partition_cfg.scale_down_cooldown - int(cooldown_elapsed), 0)

            self.logger.emit(
                "loop_observation",
                policy=self.cfg.policy_name,
                partition=partition_cfg.partition,
                state=asdict(state),
                decision=asdict(decision),
                checkpoint_age_seconds=checkpoint_age,
                cooldown_remaining_seconds=cooldown_remaining,
            )

            # In-flight provisioning gate: if a previous scale-up's pods are not
            # yet Ready (key still in self._provisioning), do NOT issue another
            # scale-up. Without this the operator scales 0→1→2 in consecutive
            # ~1s loops because the pending job hasn't started yet (slurmd on the
            # first node is still registering). The second pod's StatefulSet
            # churn + node registration then disrupts the node where the job
            # just landed and NODE_FAILs it. Serializing scale-ups (one node,
            # wait for Ready, then re-evaluate) removes the cold-start race.
            # See docs/note.md #17.
            retry_at = self._provisioning_retry_at.get(key, 0.0)
            if decision.action == "scale_up" and retry_at > now:
                self._do_keep(
                    partition_cfg, state,
                    replace(
                        decision,
                        target_replicas=state.current_replicas,
                        action="keep",
                        reason="provisioning_retry_backoff",
                    ),
                    key, checkpoint_age,
                )
            elif decision.action == "scale_up" and key in self._provisioning:
                self.logger.emit(
                    "scale_deferred",
                    policy=self.cfg.policy_name,
                    partition=partition_cfg.partition,
                    statefulset=key,
                    reason="provisioning_in_flight",
                    pending_jobs=state.pending_jobs,
                )
                self._do_keep(
                    partition_cfg,
                    state,
                    replace(
                        decision,
                        target_replicas=state.current_replicas,
                        action="keep",
                        reason="provisioning_in_flight",
                    ),
                    key,
                    checkpoint_age,
                )
            elif decision.action == "scale_up":
                if retry_at:
                    self._provisioning_retry_at.pop(key, None)
                    self._set_annotation(key, _PROVISIONING_RETRY_ANNOTATION, "")
                self._do_scale_up(partition_cfg, state, decision, key, now)
            elif decision.action == "scale_down":
                self._do_scale_down(partition_cfg, state, decision, key, cooldown_elapsed, cooldown_remaining)
            else:
                self._do_keep(partition_cfg, state, decision, key, checkpoint_age)
        except Exception as exc:  # noqa: BLE001
            self.logger.emit("error", level="ERROR", partition=partition_cfg.partition, statefulset=key, message=str(exc))
