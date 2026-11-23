"""A small scalar reverse-mode automatic differentiation engine."""

from __future__ import annotations

import math
from collections.abc import Callable


class Value:
    """Store a scalar and the computation-graph information that produced it."""

    def __init__(
        self,
        data: float,
        _children: tuple[Value, ...] = (),
        _op: str = "",
        *,
        label: str = "",
    ) -> None:
        """Create a scalar graph node.

        Args:
            data: Scalar value held by this node.
            _children: Parent nodes used to produce this node.
            _op: Operation label used for graph inspection.
            label: Optional human-readable name.
        """
        self.data = float(data)
        self.grad = 0.0
        self.parents = _children
        self.local_derivatives: tuple[float, ...] = ()
        self._prev = set(_children)
        self._op = _op
        self.label = label
        self._backward: Callable[[], None] = lambda: None

    @staticmethod
    def _coerce(other: Value | float) -> Value:
        return other if isinstance(other, Value) else Value(float(other))

    def __add__(self, other: Value | float) -> Value:
        other_value = self._coerce(other)
        output = Value(self.data + other_value.data, (self, other_value), "+")
        output.local_derivatives = (1.0, 1.0)

        def _backward() -> None:
            self.grad += output.grad
            other_value.grad += output.grad

        output._backward = _backward
        return output

    def __radd__(self, other: Value | float) -> Value:
        return self + other

    def __mul__(self, other: Value | float) -> Value:
        other_value = self._coerce(other)
        output = Value(self.data * other_value.data, (self, other_value), "*")
        output.local_derivatives = (other_value.data, self.data)

        def _backward() -> None:
            self.grad += other_value.data * output.grad
            other_value.grad += self.data * output.grad

        output._backward = _backward
        return output

    def __rmul__(self, other: Value | float) -> Value:
        return self * other

    def __pow__(self, exponent: float) -> Value:
        output = Value(self.data**exponent, (self,), f"**{exponent:g}")
        output.local_derivatives = (exponent * self.data ** (exponent - 1.0),)

        def _backward() -> None:
            self.grad += exponent * self.data ** (exponent - 1.0) * output.grad

        output._backward = _backward
        return output

    def relu(self) -> Value:
        """Apply the rectified linear unit operation."""
        output = Value(max(0.0, self.data), (self,), "ReLU")
        output.local_derivatives = (1.0 if self.data > 0.0 else 0.0,)

        def _backward() -> None:
            self.grad += (1.0 if self.data > 0.0 else 0.0) * output.grad

        output._backward = _backward
        return output

    def exp(self) -> Value:
        """Apply the exponential operation."""
        output = Value(math.exp(self.data), (self,), "exp")
        output.local_derivatives = (output.data,)

        def _backward() -> None:
            self.grad += output.data * output.grad

        output._backward = _backward
        return output

    def log(self) -> Value:
        """Apply the natural logarithm to a positive scalar."""
        if self.data <= 0.0:
            raise ValueError("log is defined only for positive values")
        output = Value(math.log(self.data), (self,), "log")
        output.local_derivatives = (1.0 / self.data,)

        def _backward() -> None:
            self.grad += output.grad / self.data

        output._backward = _backward
        return output

    def sigmoid(self) -> Value:
        """Apply a numerically stable logistic sigmoid."""
        if self.data >= 0.0:
            probability = 1.0 / (1.0 + math.exp(-self.data))
        else:
            exponential = math.exp(self.data)
            probability = exponential / (1.0 + exponential)
        output = Value(probability, (self,), "sigmoid")
        output.local_derivatives = (probability * (1.0 - probability),)

        def _backward() -> None:
            self.grad += output.data * (1.0 - output.data) * output.grad

        output._backward = _backward
        return output

    def _topological_order(self) -> list[Value]:
        order: list[Value] = []
        visited: set[Value] = set()

        def visit(node: Value) -> None:
            if node in visited:
                return
            visited.add(node)
            for parent in node._prev:
                visit(parent)
            order.append(node)

        visit(self)
        return order

    def zero_grad(self) -> None:
        """Clear gradients on this node and every reachable parent node."""
        for node in self._topological_order():
            node.grad = 0.0

    def backward(self) -> None:
        """Run reverse-mode differentiation from this scalar output."""
        order = self._topological_order()
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            node._backward()

    def __repr__(self) -> str:
        return f"Value(data={self.data}, grad={self.grad})"
