"""Synthetic regression checks; no patient data or trained weights required."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from Metrics.losses import CoxPrognosisLoss
from utils.training import sliding_window_logits


class TrainingChecks(unittest.TestCase):
    def test_cox_ties_and_gradient(self):
        risk = torch.tensor([0.3, -0.2, 0.7, 0.1], requires_grad=True)
        time = torch.tensor([2.0, 2.0, 3.0, 1.0])
        event = torch.tensor([1.0, 0.0, 1.0, 1.0])
        target = dict(os_months=time, death=event, has_survival=torch.ones(4))
        actual, _ = CoxPrognosisLoss()({"risk_pred": risk}, target)
        reference = torch.stack(
            [
                torch.logsumexp(risk[time >= time[i]], 0) - risk[i]
                for i in range(4)
                if event[i]
            ]
        ).mean()
        self.assertTrue(torch.allclose(actual, reference))
        (ga,) = torch.autograd.grad(actual, risk, retain_graph=True)
        (gr,) = torch.autograd.grad(reference, risk)
        self.assertTrue(torch.allclose(ga, gr))
        p = torch.tensor([1, 0, 3, 2])
        shuffled, _ = CoxPrognosisLoss()(
            {"risk_pred": risk[p]}, {k: v[p] for k, v in target.items()}
        )
        self.assertTrue(torch.allclose(actual, shuffled))

    def test_sliding_window_edges_and_padding(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return {"seg_logits": torch.cat([x, -x], dim=1)}

        for shape in [(3, 5, 7), (9, 11, 13)]:
            x = torch.randn(1, 1, *shape)
            y = sliding_window_logits(
                Model(), x, torch.device("cpu"), (6, 6, 6), 0.5, 3
            )
            self.assertTrue(torch.allclose(y, torch.cat([x, -x], 1), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
