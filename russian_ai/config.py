from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.1

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        allowed = {key: data[key] for key in cls.__dataclass_fields__ if key in data}
        return cls(**allowed)


def make_config(profile: str, vocab_size: int) -> ModelConfig:
    if profile == "tiny":
        return ModelConfig(
            vocab_size=vocab_size,
            block_size=128,
            n_layer=2,
            n_head=4,
            n_embd=128,
            dropout=0.0,
        )
    if profile == "base":
        return ModelConfig(
            vocab_size=vocab_size,
            block_size=512,
            n_layer=8,
            n_head=8,
            n_embd=512,
            dropout=0.1,
        )
    raise ValueError(f"Unknown model profile: {profile}")
