import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class TokenizerTests(unittest.TestCase):
    def test_bpe_round_trip_cyrillic(self):
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=300,
            special_tokens=["[UNK]", "<|end|>", "<|user|>", "<|assistant|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.txt"
            path.write_text("Привет, мир! Я учусь создавать модель.\\n" * 10, encoding="utf-8")
            tokenizer.train([str(path)], trainer)
            sample = "Привет, мир!"
            encoded = tokenizer.encode(sample)
            decoded = tokenizer.decode(encoded.ids)
            self.assertEqual(decoded, sample)
            self.assertGreater(tokenizer.get_vocab_size(), 0)


if __name__ == "__main__":
    unittest.main()
