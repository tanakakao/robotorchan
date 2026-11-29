"""Native GPyTorch linear model of coregionalization on explicit task rows."""

from collections.abc import Sequence

from gpytorch.kernels import IndexKernel, Kernel


def make_lmc_kernel(
    kernels: Sequence[Kernel],
    *,
    num_tasks: int,
    task_dim: int,
    ranks: Sequence[int] | None = None,
) -> Kernel:
    """Sum independent input kernels multiplied by native task covariances.

    Each supplied kernel must operate only on non-task columns, via explicit
    active dimensions on the kernel or its children. The caller owns their
    initialization. Use distinct kernel instances for independent components.
    Task IDs must be integers in [0, num_tasks); IndexKernel uses integer IDs.
    The result is a scalar kernel for long-format SingleTaskGP, not a second
    task covariance to attach to MultiTaskGP.
    """
    if type(num_tasks) is not int or num_tasks < 2:
        raise ValueError("num_tasks must be an integer >= 2")
    if type(task_dim) is not int or task_dim < 0:
        raise ValueError("task_dim must be a nonnegative integer")
    if not kernels or len({id(k) for k in kernels}) != len(kernels):
        raise ValueError("provide distinct nonempty latent kernels")
    ranks = [1] * len(kernels) if ranks is None else list(ranks)
    if len(ranks) != len(kernels):
        raise ValueError("one rank per latent kernel is required")
    if any(type(r) is not int or not 1 <= r <= num_tasks for r in ranks):
        raise ValueError("ranks must lie in [1, num_tasks]")

    def validate_dims(kernel: Kernel) -> None:
        dims = kernel.active_dims
        if dims is not None:
            if task_dim in dims.tolist():
                raise ValueError("latent input kernels must exclude the task column")
            return
        children = [child for child in kernel.children() if isinstance(child, Kernel)]
        # AdditiveKernel and ProductKernel store their children in ModuleList.
        if hasattr(kernel, "kernels"):
            children = list(kernel.kernels)
        if not children:
            raise ValueError("latent kernels require explicit non-task active_dims")
        for child in children:
            validate_dims(child)

    terms = []
    for kernel, rank in zip(kernels, ranks, strict=True):
        validate_dims(kernel)
        index = IndexKernel(num_tasks=num_tasks, rank=rank, active_dims=(task_dim,))
        parameter = next(kernel.parameters(), None)
        if parameter is not None:
            index = index.to(parameter)
        terms.append(kernel * index)
    result = terms[0]
    for term in terms[1:]:
        result = result + term
    return result
