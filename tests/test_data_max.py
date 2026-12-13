"""B · 在这里用 unittest 编写最大值池化的手算样例和边界测试。"""
import unittest

import torch

from cifar_pool.pooling.max_pool import max_pool


class TestMaxPool(unittest.TestCase):
    def test_positive_window(self):
        x = torch.tensor([[[[1., 3.], [2., 9.]]]], requires_grad=True)
        output = max_pool(x)
        self.assertEqual(tuple(output.shape), (1, 1, 1, 1))
        self.assertAlmostEqual(output.item(), 9.)
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[[0., 0.], [0., 1.]]]]))

    def test_negative_window(self):
        x = torch.tensor([[[[-4., -2.], [-8., -3.]]]], requires_grad=True)
        output = max_pool(x)
        self.assertEqual(tuple(output.shape), (1, 1, 1, 1))
        self.assertAlmostEqual(output.item(), -2.)
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[[0., 1.], [0., 0.]]]]))

    def test_zero_window_uses_first_position(self):
        x = torch.zeros((1, 1, 2, 2), requires_grad=True)
        output = max_pool(x)
        torch.testing.assert_close(output, torch.zeros((1, 1, 1, 1)))
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[[1., 0.], [0., 0.]]]]))

    def test_tied_maxima_use_first_row_major_position(self):
        x = torch.tensor([[[[1., 9.], [9., 2.]]]], requires_grad=True)
        output = max_pool(x)
        self.assertAlmostEqual(output.item(), 9.)
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[[0., 1.], [0., 0.]]]]))

    def test_batch_channels_shape_dtype_and_device(self):
        x = torch.arange(8 * 32 * 32 * 32, dtype=torch.float64).reshape(8, 32, 32, 32)
        output = max_pool(x)
        self.assertEqual(tuple(output.shape), (8, 32, 16, 16))
        self.assertEqual(output.dtype, x.dtype)
        self.assertEqual(output.device, x.device)
        torch.testing.assert_close(output, x[:, :, 1::2, 1::2])

    def test_overlapping_windows_accumulate_gradients(self):
        x = torch.tensor([[[[1., 2., 3.], [4., 9., 6.], [7., 8., 5.]]]],
                         requires_grad=True)
        output = max_pool(x, kernel_size=2, stride=1)
        torch.testing.assert_close(output, torch.full((1, 1, 2, 2), 9.))
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.tensor([[[[0., 0., 0.],
                                                         [0., 4., 0.],
                                                         [0., 0., 0.]]]]))

    def test_larger_kernel_and_noncontiguous_input(self):
        x = torch.arange(35, dtype=torch.float32).reshape(1, 1, 5, 7).transpose(2, 3)
        self.assertFalse(x.is_contiguous())
        output = max_pool(x, kernel_size=3, stride=2)
        expected = torch.tensor([[[[16., 30.], [18., 32.], [20., 34.]]]])
        torch.testing.assert_close(output, expected)


if __name__ == "__main__":
    unittest.main()
