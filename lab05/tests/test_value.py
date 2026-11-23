from __future__ import annotations

import math

import pytest

from lab05.src.value import Value


def test_arithmetic_builds_graph_with_correct_forward_value() -> None:
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")

    product = a * b
    shifted = product + 4.0
    output = shifted**2

    assert product.data == pytest.approx(-6.0)
    assert shifted.data == pytest.approx(-2.0)
    assert output.data == pytest.approx(4.0)
    assert product._op == "*"
    assert shifted._op == "+"
    assert output._op == "**2"
    assert product._prev == {a, b}
    assert product in shifted._prev
    assert shifted in output._prev


def test_nodes_store_parents_and_local_derivatives() -> None:
    left = Value(2.0)
    right = Value(-3.0)

    product = left * right

    assert product.parents == (left, right)
    assert product.local_derivatives == pytest.approx((-3.0, 2.0))


def test_reflected_scalar_operations_create_value_nodes() -> None:
    value = Value(3.0)

    assert (2.0 + value).data == pytest.approx(5.0)
    assert (2.0 * value).data == pytest.approx(6.0)


def test_relu_keeps_positive_values_and_clamps_negative_values() -> None:
    positive = Value(2.5).relu()
    negative = Value(-1.5).relu()

    assert positive.data == pytest.approx(2.5)
    assert negative.data == pytest.approx(0.0)
    assert positive._op == "ReLU"
    assert negative._op == "ReLU"


def test_backward_accumulates_gradients_from_shared_graph_paths() -> None:
    value = Value(3.0)
    output = value * value + value

    output.backward()

    assert output.grad == pytest.approx(1.0)
    assert value.grad == pytest.approx(7.0)


def test_relu_backward_uses_local_derivative() -> None:
    positive = Value(2.0)
    negative = Value(-2.0)

    (positive.relu() + negative.relu()).backward()

    assert positive.grad == pytest.approx(1.0)
    assert negative.grad == pytest.approx(0.0)


def test_backward_clears_stale_graph_gradients_before_reuse() -> None:
    value = Value(2.0)
    output = value * value + value

    output.backward()
    first_gradient = value.grad
    output.backward()

    assert first_gradient == pytest.approx(5.0)
    assert value.grad == pytest.approx(5.0)


def test_zero_grad_clears_every_node_in_the_reachable_graph() -> None:
    left = Value(2.0)
    right = Value(4.0)
    output = left * right
    output.backward()

    output.zero_grad()

    assert left.grad == 0.0
    assert right.grad == 0.0
    assert output.grad == 0.0


def test_exp_forward_and_backward_match_analytic_derivative() -> None:
    value = Value(1.0)
    output = value.exp()

    output.backward()

    assert output.data == pytest.approx(math.e)
    assert value.grad == pytest.approx(math.e)


def test_log_forward_and_backward_match_analytic_derivative() -> None:
    value = Value(2.0)
    output = value.log()

    output.backward()

    assert output.data == pytest.approx(math.log(2.0))
    assert value.grad == pytest.approx(0.5)


def test_sigmoid_forward_and_backward_are_correct_at_zero() -> None:
    value = Value(0.0)
    output = value.sigmoid()

    output.backward()

    assert output.data == pytest.approx(0.5)
    assert value.grad == pytest.approx(0.25)
