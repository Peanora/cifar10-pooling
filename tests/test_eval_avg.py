"""C · 在这里用 unittest 编写平均值池化的手算样例和边界测试。"""
import unittest

import torch

from cifar_pool.pooling.avg_pool import avg_pool


class TestAvgPool(unittest.TestCase):
    def test_window_mean(self):
        output = avg_pool(torch.tensor([[[[1., 3.], [2., 9.]]]]))
        self.assertEqual(output.shape, (1, 1, 1, 1))
        self.assertAlmostEqual(output.item(), 3.75)

    def test_three_by_three(self):
        output = avg_pool(torch.full((1, 1, 3, 3), 5.), kernel_size=3)
        self.assertAlmostEqual(output.item(), 5.)

    def test_equal_gradients(self):
        x = torch.tensor([[[[1., 3.], [2., 9.]]]], requires_grad=True)
        avg_pool(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 0.25))

    def test_zero_window(self):
        x = torch.zeros(1, 1, 2, 2, requires_grad=True)
        output = avg_pool(x)
        self.assertEqual(output.item(), 0.)
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 0.25))

    def test_default_shape(self):
        x = torch.zeros(8, 32, 32, 32)
        self.assertEqual(avg_pool(x).shape, (8, 32, 16, 16))
