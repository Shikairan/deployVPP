"""VppForward：硬件 → VPP 推理 → 可执行 action 闭环（chunk 重规划）。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from deployv3.EncodeAndDecode.codec import VppEncodeDecode
from deployv3.vppforward.types import ForwardConfig, ForwardResult

if TYPE_CHECKING:
    from deployv3.conf.loader import DeployV3Config
    from deployv3.vppmodel.policy import VppPolicy


class VppForward:
    def __init__(
        self,
        config: Optional["DeployV3Config"] = None,
        forward_cfg: Optional[ForwardConfig] = None,
        *,
        policy: Optional[Any] = None,
        codec: Optional[VppEncodeDecode] = None,
    ) -> None:
        if config is None:
            from deployv3.conf.loader import load_config

            config = load_config()
        self._cfg = config
        self._forward_cfg = forward_cfg or ForwardConfig()
        self._codec = codec or VppEncodeDecode(config=config)
        self._policy = policy

    @property
    def policy(self) -> "VppPolicy":
        if self._policy is None:
            from deployv3.vppmodel.policy import VppPolicy

            self._policy = VppPolicy(config=self._cfg)
        return self._policy

    @property
    def codec(self) -> VppEncodeDecode:
        return self._codec

    @property
    def forward_cfg(self) -> ForwardConfig:
        return self._forward_cfg

    def connect(self) -> None:
        self._codec.connect()

    def disconnect(self) -> None:
        self._codec.disconnect()

    def forward_replan(self, lang_text: str) -> ForwardResult:
        ctx = self._codec.begin_replan_cycle(lang_text)
        vin = ctx.vpp_input
        pred = self.policy.forward_chunk(
            vin.rgb_static,
            vin.rgb_gripper,
            vin.state_norm,
            vin.lang_text,
        )
        chunk = self._codec.decode_chunk(pred, anchor_pose6=ctx.anchor_pose6)
        return ForwardResult(replan=ctx, pred_norm=pred, chunk=chunk)

    def forward_replan_and_execute(self, lang_text: str) -> ForwardResult:
        result = self.forward_replan(lang_text)
        cfg = self._forward_cfg
        self._codec.execute_chunk(
            result.chunk,
            hz=cfg.control_hz,
            max_frames=cfg.max_execute_frames,
        )
        return result
