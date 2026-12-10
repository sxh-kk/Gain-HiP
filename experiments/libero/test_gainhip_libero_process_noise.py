import unittest

import torch

from agent.worldModels.gaussianTransformations.joint_kalman import predict_joint
from experiments.libero.gainhip_libero_model import LiberoJointFilter, predictor_from_checkpoint


class DynamicsProcessNoiseTest(unittest.TestCase):
    def test_noise_changes_only_the_predicted_latent_covariance(self):
        mean = torch.zeros(3, dtype=torch.float64)
        covariance = torch.eye(3, dtype=mean.dtype)
        state_mean = torch.tensor([0.1, 0.2], dtype=mean.dtype)
        state_jacobian = torch.eye(2, dtype=mean.dtype)
        dynamics_jacobian = torch.tensor([[0.2], [0.1]], dtype=mean.dtype)
        state_noise = 0.01 * torch.eye(2, dtype=mean.dtype)
        arguments = (mean, covariance, state_mean, state_jacobian, dynamics_jacobian, state_noise)

        old_mean, old_covariance = predict_joint(*arguments)
        zero_mean, zero_covariance = predict_joint(*arguments, dynamics_noise=torch.zeros((1, 1), dtype=mean.dtype))
        new_mean, new_covariance = predict_joint(
            *arguments, dynamics_noise=torch.tensor([[0.04]], dtype=mean.dtype),
        )

        torch.testing.assert_close(zero_mean, old_mean, rtol=0, atol=0)
        torch.testing.assert_close(zero_covariance, old_covariance, rtol=0, atol=0)
        torch.testing.assert_close(new_mean, old_mean, rtol=0, atol=0)
        expected = torch.zeros_like(old_covariance)
        expected[-1, -1] = 0.04
        torch.testing.assert_close(new_covariance - old_covariance, expected, rtol=0, atol=1e-15)

    def test_checkpoint_noise_accumulates_until_feedback(self):
        location = torch.zeros((1, 9))
        scale = torch.ones_like(location)
        sensor_std = 0.01 * scale
        original = LiberoJointFilter(location, scale, sensor_std)
        saved = {
            "observation_location": location,
            "observation_scale": scale,
            "observation_noise_std": sensor_std,
            "hidden_size": 48,
            "state_dict": original.state_dict(),
        }
        legacy = predictor_from_checkpoint(saved, "cpu")
        dynamic = predictor_from_checkpoint({**saved, "dynamics_process_noise_std": 0.03}, "cpu")
        actions = torch.zeros((1, 5, 7))
        observations = torch.zeros((1, 6, 9))
        task = torch.zeros(1, dtype=torch.long)
        mask = torch.zeros(6, dtype=torch.bool)

        with torch.no_grad():
            old = original.filter_history(observations[:, 0], actions, observations, mask, task)
            no_noise = legacy.filter_history(observations[:, 0], actions, observations, mask, task)
            with_noise = dynamic.filter_history(observations[:, 0], actions, observations, mask, task)

        self.assertEqual(set(dynamic.state_dict()), set(saved["state_dict"]))
        torch.testing.assert_close(no_noise.mean, old.mean, atol=0, rtol=0)
        torch.testing.assert_close(no_noise.covariance, old.covariance, atol=0, rtol=0)
        torch.testing.assert_close(with_noise.mean, old.mean, atol=0, rtol=0)
        delta = with_noise.covariance[0, -2:, -2:] - no_noise.covariance[0, -2:, -2:]
        torch.testing.assert_close(delta, 5 * 0.03**2 * torch.eye(2), atol=1e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
