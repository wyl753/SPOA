import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Helper functions
# =========================================================
def _get_seg_logits(outputs):
    """
    兼容两种模型输出：
    1. 多任务/字典输出: outputs["seg_logits"]
    2. 纯分割模型直接输出 logits

    logits shape: [B, C, D, H, W]
    """
    if isinstance(outputs, dict):
        if "seg_logits" not in outputs:
            raise KeyError("outputs 是 dict，但未找到 outputs['seg_logits']")
        return outputs["seg_logits"]
    return outputs


def _get_seg_target(target):
    """
    兼容两种 target：
    1. target 是 dict: target["seg"]
    2. target 本身就是 segmentation tensor

    seg shape: [B, D, H, W]
    """
    if isinstance(target, dict):
        if "seg" not in target:
            raise KeyError("target 是 dict，但未找到 target['seg']")
        return target["seg"]
    return target


def _get_risk_pred(outputs):
    """
    Cox 预后分支输出。

    支持字段：
        outputs["risk_pred"]
        outputs["risk"]
        outputs["survival_pred"]

    输出 shape 最终会整理为 [B]
    """
    if not isinstance(outputs, dict):
        raise TypeError("CoxPrognosisLoss 需要模型输出 dict，并包含 'risk_pred' 字段。")

    for key in ["risk_pred", "risk", "survival_pred"]:
        if key in outputs:
            return outputs[key].view(-1)

    raise KeyError("未找到预后输出字段。请确保模型 forward 返回 outputs['risk_pred']。")


# =========================================================
# 1. Segmentation-only loss
# =========================================================
class SegmentationLoss(nn.Module):
    """
    纯分割损失：Dice Loss + Cross Entropy Loss。

    用途：
        第一阶段单独训练分割 backbone / decoder。

    BraTS2020 四分类建议：
        num_classes = 4
        0 = background
        1 = NCR/NET
        2 = ED
        3 = ET

    注意：
        BraTS 原始标签中 ET=4。
        如果 dataloader 尚未把 4 转成 3，本 loss 会自动执行 4 -> 3。

    支持输入：
        outputs:
            1. dict，包含 outputs["seg_logits"]
            2. tensor，直接为 seg_logits

        target:
            1. dict，包含 target["seg"]
            2. tensor，直接为 seg target

    返回：
        total_loss, loss_dict
    """

    def __init__(
        self,
        num_classes=4,
        dice_weight=1.0,
        ce_weight=1.0,
        include_background=False,
        smooth=1e-5,
        class_weights=None,
        ignore_index=None,
    ):
        super().__init__()

        self.num_classes = int(num_classes)
        self.dice_weight = float(dice_weight)
        self.ce_weight = float(ce_weight)
        self.include_background = bool(include_background)
        self.smooth = float(smooth)
        self.ignore_index = ignore_index

        if class_weights is not None:
            class_weights = torch.as_tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights)

    def _prepare_target(self, target):
        target = target.long()

        # BraTS 原始标签: 4 = ET。
        # CrossEntropyLoss 要求标签连续，因此转成 3。
        if self.num_classes == 4:
            target = torch.where(target == 4, torch.full_like(target, 3), target)

        return target

    def dice_loss(self, logits, target):
        """
        logits: [B, C, D, H, W]
        target: [B, D, H, W]
        """
        probs = torch.softmax(logits, dim=1)

        if self.ignore_index is not None:
            valid_mask = target != int(self.ignore_index)
            target_for_onehot = target.clone()
            target_for_onehot[~valid_mask] = 0
        else:
            valid_mask = None
            target_for_onehot = target

        target_onehot = F.one_hot(
            target_for_onehot.clamp(min=0, max=self.num_classes - 1),
            num_classes=self.num_classes,
        )
        target_onehot = target_onehot.permute(0, 4, 1, 2, 3).float()

        if valid_mask is not None:
            valid_mask = valid_mask.unsqueeze(1).float()
            probs = probs * valid_mask
            target_onehot = target_onehot * valid_mask

        if not self.include_background:
            probs = probs[:, 1:]
            target_onehot = target_onehot[:, 1:]

        dims = (0, 2, 3, 4)
        intersection = torch.sum(probs * target_onehot, dim=dims)
        denominator = torch.sum(probs + target_onehot, dim=dims)
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)

        return 1.0 - dice.mean()

    def ce_loss(self, logits, target):
        class_weights = self.class_weights
        if class_weights is not None:
            class_weights = class_weights.to(device=logits.device, dtype=logits.dtype)

        kwargs = {"weight": class_weights}
        if self.ignore_index is not None:
            kwargs["ignore_index"] = int(self.ignore_index)

        return F.cross_entropy(logits, target, **kwargs)

    def forward(self, outputs, target):
        logits = _get_seg_logits(outputs)
        seg = _get_seg_target(target)
        seg = self._prepare_target(seg)

        if logits.dim() != 5:
            raise ValueError(
                f"seg_logits 应为 [B,C,D,H,W]，但得到 shape={tuple(logits.shape)}"
            )
        if seg.dim() != 4:
            raise ValueError(f"seg target 应为 [B,D,H,W]，但得到 shape={tuple(seg.shape)}")
        if logits.shape[1] != self.num_classes:
            raise ValueError(
                f"模型输出类别数={logits.shape[1]}，但 loss 设置 num_classes={self.num_classes}。"
            )

        loss_dice = self.dice_loss(logits, seg)
        loss_ce = self.ce_loss(logits, seg)
        loss_seg = self.dice_weight * loss_dice + self.ce_weight * loss_ce

        loss_dict = {
            "loss": loss_seg.detach(),
            "loss_total": loss_seg.detach(),
            "loss_seg": loss_seg.detach(),
            "loss_dice": loss_dice.detach(),
            "loss_ce": loss_ce.detach(),
        }

        return loss_seg, loss_dict


# =========================================================
# 2. Prognosis-only Cox loss
# =========================================================
class CoxPrognosisLoss(nn.Module):
    """
    纯预后损失：Cox partial likelihood loss。

    用途：
        第二阶段加载分割权重后，训练预后分支。

    输入：
        outputs["risk_pred"]:
            [B] 或 [B, 1]
            Cox 风险分数。数值越大，风险越高，预后越差。

        target["os_months"]:
            [B]
            生存时间，单位建议为月。

        target["death"]:
            [B]
            1 = death event
            0 = censored

        target["has_survival"]:
            [B]
            1 = 有效预后样本
            0 = 不参与 loss

    返回：
        total_loss, loss_dict
    """

    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = float(eps)

    def forward(self, outputs, target):
        risk_pred = _get_risk_pred(outputs)

        required_keys = ["os_months", "death", "has_survival"]
        for key in required_keys:
            if key not in target:
                raise KeyError(f"CoxPrognosisLoss 需要 target['{key}']")

        os_months = target["os_months"].view(-1).float().to(risk_pred.device)
        death = target["death"].view(-1).float().to(risk_pred.device)
        has_survival = target["has_survival"].view(-1).float().to(risk_pred.device)

        valid_mask = (
            (has_survival > 0.5) & (os_months > 0) & ((death == 0) | (death == 1))
        )

        cox_valid_n = int(valid_mask.sum().item())

        if cox_valid_n < 2:
            loss_cox = risk_pred.sum() * 0.0
            cox_event_n = 0
        else:
            risk = risk_pred[valid_mask]
            time = os_months[valid_mask]
            event = death[valid_mask]
            cox_event_n = int(event.sum().item())

            if event.sum() < 1:
                loss_cox = risk_pred.sum() * 0.0
            else:
                # 按时间从长到短排序。
                # 对于第 i 个样本，风险集 R_i 是所有生存时间 >= t_i 的样本。
                order = torch.argsort(time, descending=True)
                risk = risk[order]
                event = event[order]
                time = time[order]

                log_cumsum_exp = torch.logcumsumexp(risk, dim=0)
                # Breslow ties: all events at the same time share the full risk set.
                _, counts = torch.unique_consecutive(time, return_counts=True)
                ends = counts.cumsum(0) - 1
                log_risk_set = torch.repeat_interleave(log_cumsum_exp[ends], counts)
                loss_cox = -torch.sum((risk - log_risk_set) * event) / (
                    event.sum() + self.eps
                )

        loss_dict = {
            "loss": loss_cox.detach(),
            "loss_total": loss_cox.detach(),
            "loss_cox": loss_cox.detach(),
            "loss_surv": loss_cox.detach(),
            "cox_valid_n": cox_valid_n,
            "cox_event_n": cox_event_n,
        }

        return loss_cox, loss_dict
