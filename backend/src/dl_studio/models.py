"""The networks of the Deep Learning Studio (Phase 24A): ANN, CNN, RNN, LSTM, Transformer.

Every network is small on purpose (CPU-only laptop). build_model() turns a checked
ModelSpec (specs.py) plus the data shape into a torch module, and refuses a network that is
too big or does not fit the data. No file is read, no model is downloaded and nothing from a
request is executed.

Input shapes (without the batch size):
    ann                  (features,)
    cnn                  (channels, height, width)
    rnn, lstm, transformer   (sequence_length, features)
"""
import torch
from torch import nn

from src.core.exceptions import BadRequestError
from src.dl_studio.specs import ModelSpec

DEFAULT_MAX_PARAMS = 500_000
MAX_FEATURES = 256
MAX_SEQUENCE_LENGTH = 128
MAX_IMAGE_SIDE = 64
MAX_IMAGE_CHANNELS = 4
MAX_OUTPUTS = 20

_ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


class Ann(nn.Module):
    """Plain feed-forward network (a stack of Linear layers)."""

    def __init__(
        self,
        features: int,
        hidden_sizes: tuple[int, ...],
        activation: str,
        dropout: float,
        output_dim: int,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = features
        for size in hidden_sizes:
            layers += [nn.Linear(previous, size), _ACTIVATIONS[activation](), nn.Dropout(dropout)]
            previous = size
        layers.append(nn.Linear(previous, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCnn(nn.Module):
    """Convolution, ReLU and pooling blocks, then global average pooling and one Linear layer."""

    def __init__(
        self,
        in_channels: int,
        height: int,
        width: int,
        channels: tuple[int, ...],
        dropout: float,
        output_dim: int,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        previous = in_channels
        h, w = height, width
        for size in channels:
            layers += [nn.Conv2d(previous, size, kernel_size=3, padding=1), nn.ReLU()]
            if h >= 2 and w >= 2:  # a tiny image cannot be halved forever
                layers.append(nn.MaxPool2d(2))
                h //= 2
                w //= 2
            previous = size
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(previous, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class RecurrentNet(nn.Module):
    """RNN or LSTM that reads a sequence and predicts from the last time step."""

    def __init__(
        self,
        kind: str,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        output_dim: int,
    ) -> None:
        super().__init__()
        layer = nn.LSTM if kind == "lstm" else nn.RNN
        self.rnn = layer(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _state = self.rnn(x)
        return self.head(output[:, -1, :])


class AttentionBlock(nn.Module):
    """One Transformer encoder block (pre-norm). It can keep its attention weights to be drawn."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        self.capture = False
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        out, weights = self.attention(
            h, h, h, need_weights=self.capture, average_attn_weights=True
        )
        if self.capture:
            self.last_attention = weights.detach()
        x = x + self.dropout(out)
        return x + self.dropout(self.feed_forward(self.norm2(x)))


class TinyTransformer(nn.Module):
    """Linear embedding, learned position vectors, encoder blocks, average over time, Linear."""

    def __init__(
        self,
        input_size: int,
        sequence_length: int,
        d_model: int,
        n_heads: int,
        num_layers: int,
        ff_dim: int,
        dropout: float,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.embed = nn.Linear(input_size, d_model)
        self.position = nn.Parameter(torch.zeros(1, sequence_length, d_model))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(
            AttentionBlock(d_model, n_heads, ff_dim, dropout) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, output_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x) + self.position
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x).mean(dim=1))

    def attention_maps(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Attention weights of every block for the input x: a list of (batch, time, time)."""
        was_training = self.training
        self.eval()
        for block in self.blocks:
            block.capture = True
        try:
            with torch.no_grad():
                self(x)
            return [block.last_attention for block in self.blocks]
        finally:
            for block in self.blocks:
                block.capture = False
            self.train(was_training)


def _check_shape(arch: str, input_shape: object) -> tuple[int, ...]:
    if not isinstance(input_shape, (tuple, list)) or not all(
        isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in input_shape
    ):
        raise BadRequestError("The input shape must be a list of positive whole numbers")
    shape = tuple(input_shape)
    wanted = {"ann": 1, "cnn": 3}.get(arch, 2)
    if len(shape) != wanted:
        raise BadRequestError(f"The {arch} network needs an input shape with {wanted} number(s)")
    if arch == "ann" and shape[0] > MAX_FEATURES:
        raise BadRequestError(f"Too many input features (limit {MAX_FEATURES})")
    if arch == "cnn":
        channels, height, width = shape
        if channels > MAX_IMAGE_CHANNELS or max(height, width) > MAX_IMAGE_SIDE:
            raise BadRequestError(
                f"Images are limited to {MAX_IMAGE_CHANNELS} channels and "
                f"{MAX_IMAGE_SIDE} x {MAX_IMAGE_SIDE} pixels"
            )
    if arch in ("rnn", "lstm", "transformer"):
        length, features = shape
        if length > MAX_SEQUENCE_LENGTH or features > MAX_FEATURES:
            raise BadRequestError(
                f"Sequences are limited to {MAX_SEQUENCE_LENGTH} steps and {MAX_FEATURES} features"
            )
    return shape


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(
    spec: ModelSpec,
    input_shape: tuple[int, ...],
    output_dim: int,
    max_params: int = DEFAULT_MAX_PARAMS,
) -> nn.Module:
    """Build the network. BadRequestError if the data shape does not fit or it is too big.

    output_dim is the number of classes for classification and 1 for regression.
    """
    shape = _check_shape(spec.arch, input_shape)
    if isinstance(output_dim, bool) or not isinstance(output_dim, int):
        raise BadRequestError("output_dim must be a whole number")
    if spec.task == "regression":
        if output_dim != 1:
            raise BadRequestError("A regression network has exactly 1 output")
    elif not 2 <= output_dim <= MAX_OUTPUTS:
        raise BadRequestError(f"A classifier needs 2 to {MAX_OUTPUTS} classes")

    model: nn.Module
    if spec.arch == "ann":
        model = Ann(shape[0], spec.hidden_sizes, spec.activation, spec.dropout, output_dim)
    elif spec.arch == "cnn":
        model = SmallCnn(shape[0], shape[1], shape[2], spec.channels, spec.dropout, output_dim)
    elif spec.arch in ("rnn", "lstm"):
        model = RecurrentNet(
            spec.arch, shape[1], spec.hidden_size, spec.num_layers, spec.dropout, output_dim
        )
    else:
        model = TinyTransformer(
            shape[1],
            shape[0],
            spec.d_model,
            spec.n_heads,
            spec.num_layers,
            spec.ff_dim,
            spec.dropout,
            output_dim,
        )

    parameters = count_parameters(model)
    if parameters > max_params:
        raise BadRequestError(
            f"This network has {parameters:,} parameters. The limit is {max_params:,}. "
            "Use fewer or narrower layers."
        )
    return model


def model_summary(model: nn.Module, spec: ModelSpec, input_shape: tuple[int, ...]) -> dict:
    """Small JSON-safe description of a network (for the page and for MLflow)."""
    return {
        "arch": spec.arch,
        "task": spec.task,
        "input_shape": list(input_shape),
        "parameters": count_parameters(model),
        "structure": [f"{name}: {type(child).__name__}" for name, child in model.named_children()],
    }