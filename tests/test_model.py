import unittest

import torch

from russian_ai.config import make_config
from russian_ai.model import RussianTransformer, count_parameters


class ModelTests(unittest.TestCase):
    def test_forward_and_loss(self):
        config = make_config("tiny", vocab_size=300)
        model = RussianTransformer(config)
        inputs = torch.randint(0, config.vocab_size, (2, 32))
        targets = torch.randint(0, config.vocab_size, (2, 32))
        logits, loss = model(inputs, targets)
        self.assertEqual(tuple(logits.shape), (2, 32, config.vocab_size))
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(count_parameters(model), 0)

    def test_context_limit(self):
        config = make_config("tiny", vocab_size=100)
        model = RussianTransformer(config)
        too_long = torch.zeros((1, config.block_size + 1), dtype=torch.long)
        with self.assertRaises(ValueError):
            model(too_long)


if __name__ == "__main__":
    unittest.main()
