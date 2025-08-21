from dataclasses import dataclass
from typing import Any, Iterable, List, Tuple
from collections import defaultdict

from typing_extensions import Protocol

# ## Task 1.1
# Central Difference calculation


def central_difference(f: Any, *vals: Any, arg: int = 0, epsilon: float = 1e-6) -> Any:
    r"""
    Computes an approximation to the derivative of `f` with respect to one arg.

    See :doc:`derivative` or https://en.wikipedia.org/wiki/Finite_difference for more details.

    Args:
        f : arbitrary function from n-scalar args to one value
        *vals : n-float values $x_0 \ldots x_{n-1}$
        arg : the number $i$ of the arg to compute the derivative
        epsilon : a small constant

    Returns:
        An approximation of $f'_i(x_0, \ldots, x_{n-1})$
    """
    # TODO: Implement for Task 1.1.
    vals_list_plus = list(vals)
    vals_list_minus = list(vals)

    # Increment and decrement the arg-th element by epsilon
    vals_list_plus[arg] += epsilon
    vals_list_minus[arg] -= epsilon

    # Calculate the function value at slightly increased and decreased points
    f_plus = f(*vals_list_plus)
    f_minus = f(*vals_list_minus)

    # Return the central difference approximation of the derivative
    return float(f_plus - f_minus) / (2.0 * epsilon)
    # vals_list = list(vals)

    # # Increment the arg-th element of vals_list by epsilon
    # vals_list[arg] += epsilon
    # new_list = list(vals)
    # new_list[arg] -= epsilon
    # return (f(*vals_list)- f(*new_list))/(2*epsilon)


variable_count = 1


class Variable(Protocol):
    def accumulate_derivative(self, x: Any) -> None:
        pass

    @property
    def unique_id(self) -> int:
        pass

    def is_leaf(self) -> bool:
        pass

    def is_constant(self) -> bool:
        pass

    @property
    def parents(self) -> Iterable["Variable"]:
        pass

    def chain_rule(self, d_output: Any) -> Iterable[Tuple["Variable", Any]]:
        pass


def topological_sort(variable: Variable) -> Iterable[Variable]:
    """
    Computes the topological order of the computation graph.

    Args:
        variable: The right-most variable

    Returns:
        Non-constant Variables in topological order starting from the right.
    """
    sorted_order = []
    visited = set()
    def visit(var: Variable):
        if var.is_constant():
            return
        if var.unique_id in visited:
            return
        visited.add(var.unique_id)
        for parent in var.parents:
            visit(parent)
        sorted_order.append(var)
    visit(variable)

    # TODO: Implement for Task 1.4.

    return sorted_order



def backpropagate(variable: Variable, deriv: Any) -> None:
    """
    Runs backpropagation on the computation graph in order to
    compute derivatives for the leave nodes.

    Args:
        variable: The right-most variable
        deriv  : Its derivative that we want to propagate backward to the leaves.

    No return. Should write to its results to the derivative values of each leaf through `accumulate_derivative`.
    """
    # TODO: Implement for Task 1.4.
    topo_sorted = reversed(topological_sort(variable))
    ctx = defaultdict(float)
    ctx[variable.unique_id] = deriv
    for var in topo_sorted:
        d_output = ctx[var.unique_id]
        if var.is_leaf():
            var.accumulate_derivative(d_output)
        elif not var.is_leaf():
            for (cur_var, value) in var.chain_rule(d_output):
                ctx[cur_var.unique_id] += value


@dataclass
class Context:
    """
    Context class is used by `Function` to store information during the forward pass.
    """

    no_grad: bool = False
    saved_values: Tuple[Any, ...] = ()

    def save_for_backward(self, *values: Any) -> None:
        "Store the given `values` if they need to be used during backpropagation."
        if self.no_grad:
            return
        self.saved_values = values

    @property
    def saved_tensors(self) -> Tuple[Any, ...]:
        return self.saved_values
