from copy import deepcopy

import torch
from torch import nn

from lab07.src.models import StudentCNN, TeacherCNN
from lab08.src.quantized_models import (
    QuantizableCNN,
    calibrate,
    convert_static,
    dynamic_quantize,
    prepare_static,
)


def test_quantizable_wrapper_preserves_float_model_output() -> None:
    source = TeacherCNN().eval()
    sample = torch.randn(3, 1, 28, 28)

    wrapped = QuantizableCNN.from_float(source).eval()

    assert torch.allclose(source(sample), wrapped(sample), atol=0.0, rtol=0.0)


def test_dynamic_quantization_replaces_linear_layers() -> None:
    model = dynamic_quantize(StudentCNN(), backend="qnnpack")

    assert "DynamicQuantizedLinear" in repr(model.fc1)
    assert "DynamicQuantizedLinear" in repr(model.fc2)
    assert torch.isfinite(model(torch.zeros(2, 1, 28, 28))).all()


def test_static_quantization_converts_convolutions_and_linears() -> None:
    float_model = QuantizableCNN.from_float(deepcopy(StudentCNN())).eval()
    prepared = prepare_static(float_model, backend="qnnpack")
    with torch.inference_mode():
        prepared(torch.randn(8, 1, 28, 28))

    quantized = convert_static(prepared)
    output = quantized(torch.zeros(2, 1, 28, 28))

    assert "QuantizedConvReLU2d" in repr(quantized.conv1)
    assert "QuantizedLinearReLU" in repr(quantized.fc1)
    assert output.shape == (2, 10)
    assert torch.isfinite(output).all()


def test_static_preparation_rejects_unsupported_backend() -> None:
    model = QuantizableCNN.from_float(StudentCNN())

    try:
        prepare_static(model, backend="not-a-backend")
    except ValueError as error:
        assert "unsupported quantization backend" in str(error)
    else:
        raise AssertionError("unsupported backend was accepted")


def test_calibration_stops_at_exact_image_limit() -> None:
    class CountingModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.seen = 0

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            self.seen += int(images.shape[0])
            return images

    batches = [
        (torch.zeros(4, 1, 28, 28), torch.zeros(4, dtype=torch.long)),
        (torch.zeros(4, 1, 28, 28), torch.zeros(4, dtype=torch.long)),
    ]
    model = CountingModel()

    count = calibrate(model, batches, image_limit=5)

    assert count == 5
    assert model.seen == 5
