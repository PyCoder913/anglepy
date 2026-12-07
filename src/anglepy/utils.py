import os
import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from astropy.stats import kuiper_two
from scipy.stats import f as f_dist 
from contextlib import nullcontext
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional BLAS thread control
    threadpool_limits = None



__all__ = ["circular_conditional_equality_test", "get_circular_medians", "get_circular_quantiles", "plot_donut", "plot_spokeplot"]




def _to_numpy_2d(array, name):
    """Convert array-like or torch.Tensor covariates to a finite 2D float64 array."""
    if isinstance(array, torch.Tensor):
        array = array.detach().cpu().numpy()
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 1D or 2D array.")
    if not np.isfinite(arr).all():
        bad = np.where(~np.isfinite(arr).all(axis=1))[0][:8]
        raise ValueError(
            f"{name} contains non-finite values (first bad row indices: {bad.tolist()})."
        )
    return arr


def _to_numpy_1d(array, name):
    """Convert array-like or torch.Tensor angles to a finite 1D float64 array."""
    if isinstance(array, torch.Tensor):
        array = array.detach().cpu().numpy()
    arr = np.asarray(array, dtype=np.float64)
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    elif arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array or single-column 2D array.")
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.isfinite(arr).all():
        bad = np.where(~np.isfinite(arr))[0][:8]
        raise ValueError(
            f"{name} contains non-finite values (first bad indices: {bad.tolist()})."
        )
    return arr


def joint_mmd(x_generated, angles_generated, x_observed, angles_observed,
    bandwidth_x=None, bandwidth_y=1.0, permutations=999, random_state=42,
    blas_threads=None):
    r"""
    Two-sample joint Gaussian MMD permutation test for Euclidean--circular pairs.

    Computes the biased empirical squared Maximum Mean Discrepancy (MMD) between two
    joint samples :math:`\{(X_i, \widetilde{Y}_i)\}_{i=1}^m` and
    :math:`\{(X'_j, Y'_j)\}_{j=1}^n` on :math:`\mathbb{R}^d \times \mathbb{S}^1`
    using the characteristic joint Gaussian kernel

    .. math::

        k\big((x, y), (x', y')\big) = \exp\!\left\{
            -\frac{\|x - x'\|^2}{2 h_X^2}
            -\frac{\|u(y) - u(y')\|^2}{2 h_Y^2}
        \right\},

    where :math:`u(y) = (\cos y, \sin y)` embeds circular responses onto the unit
    circle. Significance is assessed by permuting group memberships of pooled
    covariate--response pairs while preserving group sizes :math:`(m, n)`.

    Parameters
    ----------
    x_generated : array-like or torch.Tensor of shape (m, d) or (m,)
        Covariates for the first (synthetic) group.
    angles_generated : array-like or torch.Tensor of shape (m,) or (m, 1)
        Circular responses (in radians) for the first (synthetic) group.
    x_observed : array-like or torch.Tensor of shape (n, d) or (n,)
        Covariates for the second (observed) group.
    angles_observed : array-like or torch.Tensor of shape (n,) or (n, 1)
        Circular responses (in radians) for the second (observed) group.
    bandwidth_x : float, optional
        Gaussian kernel bandwidth :math:`h_X > 0` for the Euclidean covariates.
        If ``None``, defaults to :math:`\sqrt{d}` where :math:`d` is the number of
        covariate coordinates.
    bandwidth_y : float, default=1.0
        Gaussian kernel bandwidth :math:`h_Y > 0` for the unit-circle embedding
        :math:`u(y) = (\cos y, \sin y)`.
    permutations : int, default=999
        Number of random permutations :math:`B` used to compute the permutation
        :math:`p`-value. Must be a positive integer.
    random_state : int, np.random.Generator, or None, default=42
        Random seed or NumPy generator controlling the permutation draws.
    blas_threads : int, optional
        Maximum number of BLAS threads to use via ``threadpoolctl`` during kernel
        matrix operations. If ``None``, leaves BLAS threading unchanged.

    Returns
    -------
    mmd2 : float
        Biased empirical squared MMD statistic :math:`T = w^\top K w` (including
        diagonal terms), clamped to be non-negative.
    p_value : float
        Upper-tailed permutation :math:`p`-value
        :math:`\left(1 + \sum_{b=1}^B \mathbf{1}\{T_b \ge T\}\right) / (B + 1)`.

    Raises
    ------
    ValueError
        If inputs are empty, contain non-finite values, have mismatched row counts
        or feature dimensions, or if bandwidths or ``permutations`` are invalid.

    References
    ----------
    .. [1] Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., and Smola, A.
       (2012). A Kernel Two-Sample Test. *Journal of Machine Learning Research*,
       13, 723--773.
    .. [2] Schrab, A., and Kim, I. (2025). Robust Kernel Hypothesis Testing under
       Data Corruption. *Proceedings of the 28th International Conference on
       Artificial Intelligence and Statistics (AISTATS)*, PMLR 258, 2629--2637.
    """
    x_gen = _to_numpy_2d(x_generated, "x_generated")
    y_gen = _to_numpy_1d(angles_generated, "angles_generated")
    x_obs = _to_numpy_2d(x_observed, "x_observed")
    y_obs = _to_numpy_1d(angles_observed, "angles_observed")

    if x_gen.shape[0] != y_gen.shape[0]:
        raise ValueError(
            f"x_generated ({x_gen.shape[0]}) and angles_generated ({y_gen.shape[0]}) "
            "must have the same number of rows."
        )
    if x_obs.shape[0] != y_obs.shape[0]:
        raise ValueError(
            f"x_observed ({x_obs.shape[0]}) and angles_observed ({y_obs.shape[0]}) "
            "must have the same number of rows."
        )
    if x_gen.shape[1] != x_obs.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch: x_generated has {x_gen.shape[1]} columns, "
            f"while x_observed has {x_obs.shape[1]}."
        )

    if bandwidth_x is None:
        bandwidth_x = float(np.sqrt(x_gen.shape[1]))
    if not all(np.isfinite(h) and h > 0 for h in (bandwidth_x, bandwidth_y)):
        raise ValueError("Bandwidths bandwidth_x and bandwidth_y must be finite and positive.")
    if isinstance(permutations, bool) or not isinstance(permutations, (int, np.integer)) or permutations < 1:
        raise ValueError("permutations must be a positive integer.")

    m, n = len(y_gen), len(y_obs)
    x = np.vstack((x_gen, x_obs)) / float(bandwidth_x)
    y = np.concatenate((y_gen, y_obs))
    z = np.column_stack((x, np.cos(y) / float(bandwidth_y), np.sin(y) / float(bandwidth_y)))
    # Centering improves numerical accuracy without changing pairwise distances.
    z -= z.mean(axis=0)

    blas_ctx = (
        threadpool_limits(limits=blas_threads, user_api="blas")
        if blas_threads is not None and threadpool_limits is not None
        else nullcontext()
    )

    with blas_ctx:
        kernel = z @ z.T
        norm2 = kernel.diagonal().copy()
        kernel *= -2.0
        kernel += norm2[:, None]
        kernel += norm2
        np.maximum(kernel, 0.0, out=kernel)
        kernel *= -0.5
        np.exp(kernel, out=kernel)
        np.fill_diagonal(kernel, 1.0)

        # Weight vectors sum to zero, so double-centering preserves every w^T K w.
        means = kernel.mean(axis=1)
        kernel -= means[:, None]
        kernel -= means[None, :]
        kernel += means.mean()

        weights = np.full(m + n, -1.0 / n, dtype=np.float64)
        weights[:m] = 1.0 / m
        observed = float(weights @ (kernel @ weights))

        rng = np.random.default_rng(random_state)
        exceed = 0
        # Count numerical ties conservatively.
        tol = 64.0 * np.finfo(np.float64).eps * abs(observed)
        for start in range(0, permutations, 64):
            k = min(64, permutations - start)
            shuffled = np.column_stack([rng.permutation(weights) for _ in range(k)])
            stats = np.einsum("ij,ij->j", shuffled, kernel @ shuffled)
            exceed += int(np.count_nonzero(stats >= observed - tol))

    return max(0.0, observed), float((1 + exceed) / (1 + permutations))


def circular_conditional_equality_test(
    X_1, y_1, X_2, y_2, angle_params=None, bandwidth_x=None,
    bandwidth_y=1.0, permutations=999, test_size=0.5, random_state=42,
    fitted_model=None, blas_threads=None,
):
    r"""
    Tests the equality of conditional circular distributions using ANGLE and joint Gaussian MMD.

    Evaluates the null hypothesis

    .. math::

        H_0 : \mathbf{P}_{Y \mid X}^{(1)}(\cdot \mid x)
              = \mathbf{P}_{Y \mid X}^{(2)}(\cdot \mid x)
              \quad \mathbf{P}_X^{(2)}\text{-almost everywhere}

    against the alternative

    .. math::

        H_1 : \mathbf{P}_X^{(2)}\!\left(
            \left\{x : \mathbf{P}_{Y \mid X}^{(1)}(\cdot \mid x)
                   \neq \mathbf{P}_{Y \mid X}^{(2)}(\cdot \mid x)\right\}
        \right) > 0,

    assuming :math:`\mathbf{P}_X^{(2)} \ll \mathbf{P}_X^{(1)}`. Using the
    joint-distribution reduction

    .. math::

        \mathbf{J}_1(dx, dy) = \mathbf{P}_X^{(2)}(dx)\mathbf{P}_{Y \mid X}^{(1)}(dy \mid x),
        \qquad
        \mathbf{J}_2(dx, dy) = \mathbf{P}_X^{(2)}(dx)\mathbf{P}_{Y \mid X}^{(2)}(dy \mid x),

    the procedure fits an ANGLE conditional generator on the source sample
    :math:`\mathcal{S}_1`, splits the target sample :math:`\mathcal{S}_2` into two
    disjoint subsets, generates synthetic circular responses on the first subset, and
    compares the synthetic and observed joint covariate--response pairs via a
    permutation-based joint Gaussian MMD test (Algorithm 1 of the ANGLE manuscript).

    Parameters
    ----------
    X_1 : array-like or torch.Tensor of shape (n_1, d) or (n_1,)
        Covariates for the source sample :math:`\mathcal{S}_1`. Ignored if
        ``fitted_model`` is provided.
    y_1 : array-like or torch.Tensor of shape (n_1,) or (n_1, 1)
        Angular responses (in radians) for the source sample :math:`\mathcal{S}_1`.
        Ignored if ``fitted_model`` is provided.
    X_2 : array-like or torch.Tensor of shape (n_2, d) or (n_2,)
        Covariates for the target sample :math:`\mathcal{S}_2`, with
        :math:`n_2 \ge 2`.
    y_2 : array-like or torch.Tensor of shape (n_2,) or (n_2, 1)
        Angular responses (in radians) for the target sample :math:`\mathcal{S}_2`.
    angle_params : dict, optional
        Keyword arguments forwarded to :class:`anglepy.ANGLE.ANGLE` when fitting the
        source generator. Defaults ``sdr=False`` and ``random_state=random_state``
        if not specified. Ignored when ``fitted_model`` is supplied.
    bandwidth_x : float, optional
        Gaussian kernel bandwidth :math:`h_X > 0` for the Euclidean covariates.
        Defaults to :math:`\sqrt{d}`.
    bandwidth_y : float, default=1.0
        Gaussian kernel bandwidth :math:`h_Y > 0` for the unit-circle embedding
        :math:`u(y) = (\cos y, \sin y)`.
    permutations : int, default=999
        Number of random permutations :math:`B` used to approximate the null
        distribution of the joint MMD statistic.
    test_size : float, default=0.5
        Proportion of :math:`\mathcal{S}_2` allocated to the observed holdout group
        :math:`J`; the remaining fraction :math:`1 - \text{test\_size}` forms the
        synthetic group :math:`I`. Must lie strictly in :math:`(0, 1)`.
    random_state : int, default=42
        Base seed used to derive independent, reproducible random streams for model
        fitting, splitting :math:`\mathcal{S}_2`, forward sampling, and permutations.
    fitted_model : object, optional
        A pre-fitted ANGLE model exposing ``.sample(X, sample_size=1)`` (and
        optionally ``.model`` for device inference). Useful when testing one source
        population against multiple target populations without refitting.
    blas_threads : int, optional
        Maximum number of BLAS threads passed to :func:`joint_mmd`.

    Returns
    -------
    mmd2 : float
        Biased empirical squared joint Gaussian MMD statistic :math:`T = w^\top K w`.
    p_value : float
        Permutation :math:`p`-value
        :math:`\left(1 + \sum_{b=1}^B \mathbf{1}\{T_b \ge T\}\right) / (B + 1)`.
        Reject :math:`H_0` at nominal level :math:`\alpha` when ``p_value <= alpha``.

    Raises
    ------
    ValueError
        If input shapes, dimensions, finiteness checks, or ``test_size`` are invalid.
    FloatingPointError
        If fitting ANGLE produces non-finite model parameters or generated angles.

    Notes
    -----
    Implements Algorithm 1 of the ANGLE framework:

    1. Fit the ANGLE conditional generator :math:`\widehat{g}_1` on
       :math:`\mathcal{S}_1` (or reuse ``fitted_model``). Independently of the data,
       randomly partition the indices of :math:`\mathcal{S}_2` into disjoint subsets
       :math:`I` and :math:`J`.
    2. For each :math:`i \in I`, draw independent latent noise
       :math:`\varepsilon_i \sim \mathcal{U}(0, 1)` and generate
       :math:`\widetilde{Y}_i = \widehat{g}_1(X_{2i}, \varepsilon_i)`.
    3. Pool the synthetic pairs :math:`\{(X_{2i}, \widetilde{Y}_i) : i \in I\}` and
       observed pairs :math:`\{(X_{2j}, Y_{2j}) : j \in J\}` and compute the joint
       Gaussian kernel matrix :math:`K`.
    4. Evaluate the biased empirical squared MMD :math:`T = w^\top K w` with weights
       :math:`w_i = 1/|I|` on synthetic rows and :math:`w_i = -1/|J|` on observed
       rows, and compute the permutation :math:`p`-value over :math:`B` uniform
       permutations of :math:`w`.

    Unlike marginal response tests, comparing joint covariate--response distributions
    retains power against conditional alternatives whose marginal response
    distributions coincide. In finite samples, calibration depends on source
    generator estimation error; when comparing two samples of unequal size, using
    the larger sample as the source :math:`\mathcal{S}_1` is generally recommended.

    References
    ----------
    .. [1] Gretton, A., Borgwardt, K. M., Rasch, M. J., Schölkopf, B., and Smola, A.
       (2012). A Kernel Two-Sample Test. *Journal of Machine Learning Research*,
       13, 723--773.
    .. [2] Schrab, A., and Kim, I. (2025). Robust Kernel Hypothesis Testing under
       Data Corruption. *AISTATS*, PMLR 258, 2629--2637.
    .. [3] Zheng, S., Wang, T., Lan, M., and Lin, Y. (2025). A Conditional
       Distribution Equality Testing Framework using Deep Generative Learning.
       *arXiv preprint arXiv:2509.17729*.
    """
    from .ANGLE import ANGLE

    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must lie strictly between 0 and 1.")

    x2_np = _to_numpy_2d(X_2, "X_2")
    y2_np = _to_numpy_1d(y_2, "y_2")
    if x2_np.shape[0] != y2_np.shape[0]:
        raise ValueError(
            f"X_2 ({x2_np.shape[0]}) and y_2 ({y2_np.shape[0]}) must have the same number of rows."
        )
    if x2_np.shape[0] < 2:
        raise ValueError("S_2 must contain at least 2 observations to be partitioned.")

    fit_seed, split_seed, draw_seed, perm_seed = map(
        int, np.random.SeedSequence(random_state).generate_state(4)
    )

    if fitted_model is None:
        x1_np = _to_numpy_2d(X_1, "X_1")
        y1_np = _to_numpy_1d(y_1, "y_1")
        if x1_np.shape[0] != y1_np.shape[0]:
            raise ValueError(
                f"X_1 ({x1_np.shape[0]}) and y_1 ({y1_np.shape[0]}) must have the same number of rows."
            )
        if x1_np.shape[1] != x2_np.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: X_1 has {x1_np.shape[1]} columns, "
                f"while X_2 has {x2_np.shape[1]}."
            )

        params = dict(angle_params) if angle_params is not None else {}
        params.setdefault("sdr", False)
        params.setdefault("random_state", fit_seed)

        if "device" in params and params["device"] is not None:
            device = torch.device(params["device"])
        elif isinstance(X_1, torch.Tensor):
            device = X_1.device
        else:
            device = torch.device("cpu")
        params["device"] = device

        x1_t = torch.as_tensor(x1_np, dtype=torch.float32, device=device)
        y1_t = torch.as_tensor(y1_np, dtype=torch.float32, device=device).reshape(-1, 1)

        model = ANGLE(x1_t, y1_t, **params)
        if hasattr(model, "model") and hasattr(model.model, "state_dict"):
            bad_state = [
                name
                for name, value in model.model.state_dict().items()
                if value.is_floating_point() and not torch.isfinite(value).all().item()
            ]
            if bad_state:
                raise FloatingPointError(
                    f"ANGLE fit produced non-finite model state: {bad_state[:8]}."
                )
    else:
        model = fitted_model
        if angle_params and angle_params.get("device") is not None:
            device = torch.device(angle_params["device"])
        elif hasattr(model, "model"):
            try:
                device = next(model.model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
        else:
            device = torch.device("cpu")

    # Step 1: Independently partition S_2 into I (synthetic) and J (observed).
    gen_idx, obs_idx = train_test_split(
        np.arange(x2_np.shape[0]),
        test_size=test_size,
        random_state=split_seed,
    )

    # Step 2: Generate synthetic circular responses on I without mutating global RNG state.
    x2_gen_t = torch.as_tensor(x2_np[gen_idx], dtype=torch.float32, device=device)
    fork_devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(draw_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(draw_seed)
        with torch.no_grad():
            y2_synth_t = model.sample(x2_gen_t, sample_size=1)

    y2_synth_np = _to_numpy_1d(y2_synth_t, "generated angles")
    if y2_synth_np.shape[0] != len(gen_idx):
        raise ValueError(
            f"Expected {len(gen_idx)} generated angles from model.sample, got {y2_synth_np.shape[0]}."
        )

    # Steps 3-6: Joint Gaussian MMD permutation test on pooled (X, Y) pairs.
    return joint_mmd(
        x_generated=x2_np[gen_idx],
        angles_generated=y2_synth_np,
        x_observed=x2_np[obs_idx],
        angles_observed=y2_np[obs_idx],
        bandwidth_x=bandwidth_x,
        bandwidth_y=bandwidth_y,
        permutations=permutations,
        random_state=perm_seed,
        blas_threads=blas_threads,
    )

def get_circular_medians(ensemble):
    r"""
    Calculates the circular median along the last dimension of the ensemble.
    
    Args:
        ensemble (torch.Tensor): A tensor of shape :math:`(..., \text{sample\_size})`.
            Predictions for a circular target in the range :math:`[0, 2\pi)`.
            
    Returns:
        torch.Tensor: A tensor of shape :math:`(...)` containing the computed point medians.
    """
    pi = torch.pi
    
    # Define candidates: (..., 2 * sample_size)
    antipodes = (ensemble + pi) % (2 * pi)
    candidates = torch.cat([ensemble, antipodes], dim=-1)
    
    # Expand dimensions to compute pairwise geodesic distances
    ensemble_exp = ensemble.unsqueeze(-1) # shape:   (..., sample_size, 1)
    candidates_exp = candidates.unsqueeze(-2) # shape: (..., 1, 2 * sample_size)
    
    # Calculate geodesic distance
    diff = torch.abs(ensemble_exp - candidates_exp) % (2 * pi)
    arc = torch.minimum(diff, 2 * pi - diff) 
    
    # Sum distances across the ensemble's sample dimension (dim=-2)
    total_distances = arc.sum(dim=-2) # shape: (..., 2 * sample_size)
    
    # Find the index of the best candidate
    best_idx = torch.argmin(total_distances, dim=-1, keepdim=True)
    
    # Gather the final medians and remove the trailing dummy dimension
    medians = torch.gather(candidates, dim=-1, index=best_idx).squeeze(-1) # shape: (...)
    return medians


def get_circular_quantiles(ensemble, a):
    r"""
    Calculates the circular conditional quantile along the last dimension.
    
    Args:
        ensemble (torch.Tensor): A tensor of shape :math:`(..., \text{sample\_size})`.
            Predictions for a circular target in the range :math:`[0, 2\pi)`.
        a (float): The quantile level in :math:`(0, 1)`.
                  
    Returns:
        torch.Tensor: A tensor of shape :math:`(...)` containing the computed point quantiles.
    """
    pi = torch.pi
    
    # Define candidates: (..., 2 * sample_size)
    antipodes = (ensemble + pi) % (2 * pi)
    candidates = torch.cat([ensemble, antipodes], dim=-1) 
    
    ensemble_exp = ensemble.unsqueeze(-1)
    candidates_exp = candidates.unsqueeze(-2)
    
    u = (ensemble_exp - candidates_exp) % (2 * pi)
    
    cost = torch.where(
        u < pi, 
        a * u, 
        (1 - a) * (2 * pi - u)
    )
    total_cost = cost.sum(dim=-2)
    best_idx = torch.argmin(total_cost, dim=-1, keepdim=True)
    quantiles = torch.gather(candidates, dim=-1, index=best_idx).squeeze(-1)
    return quantiles

def plot_donut(y_test, y_pred, ax, title="Donut Plot"):
    """
    Plots a donut plot on a given matplotlib Axes object.
    Considers North as 0 radians and angle increases clockwise.
    Reference: Jha, J., & Biswas, A. (2017). Multiple circular–circular regression. Statistical Modelling, 17(3), 142-171.
    """
    # Calculate the radius based on the cosine of the error
    r = 1 + torch.cos(y_pred - y_test)
    
    # Calculate Cartesian coordinates
    x = r * torch.cos(y_pred)
    y = r * torch.sin(y_pred)
    
    # Determine Deviation Direction
    diff = (y_pred - y_test + torch.pi) % (2 * torch.pi) - torch.pi
    cw_mask = diff < 0
    acw_mask = diff >= 0
    
    # Convert tensors to numpy for plotting
    x_np, y_np = x.numpy(), y.numpy()
    cw_mask_np, acw_mask_np = cw_mask.numpy(), acw_mask.numpy()
    
    # Draw the reference circles
    inner_circle = plt.Circle((0, 0), 1, color='black', fill=False, linewidth=1, alpha=0.7)
    outer_circle = plt.Circle((0, 0), 2, color='black', fill=False, linewidth=1, alpha=0.7)
    ax.add_patch(inner_circle)
    ax.add_patch(outer_circle)
    
    # Scatter the points
    base_color = '#0072B2' 
    
    # Clockwise deviations: Solid circles
    ax.scatter(x_np[cw_mask_np], y_np[cw_mask_np], 
               facecolors=base_color, edgecolors='black', 
               marker='o', s=60, zorder=3, label='Clockwise Deviation')
    
    # Anticlockwise deviations: Empty circles
    ax.scatter(x_np[acw_mask_np], y_np[acw_mask_np], 
               facecolors='none', edgecolors=base_color, 
               linewidths=1.5, marker='o', s=60, zorder=3, label='Anticlockwise Deviation')
    
    # Formatting
    ax.set_aspect('equal')
    ax.set_xlim(-2.4, 2.4)
    ax.set_ylim(-2.4, 2.4)
    ax.axis('off')
    ax.legend(loc='upper right', frameon=False, fontsize=10)
    ax.set_title(title, y=-0.05, fontsize=14, fontweight='bold')


def plot_spokeplot(y_test, y_pred, ax, r_inner=1, r_outer=2, title="Spokeplot"):
    """
    Plots a spokeplot on a given matplotlib Axes object.
    Considers North as 0 radians and angle increases clockwise.
    """
    # Map to Cartesian coordinates (North = 0, Clockwise)
    x_test = r_outer * torch.sin(y_test)
    y_test_cart = r_outer * torch.cos(y_test)
    x_pred = r_inner * torch.sin(y_pred)
    y_pred_cart = r_inner * torch.cos(y_pred)
    
    x_test_np, y_test_cart_np = x_test.numpy(), y_test_cart.numpy()
    x_pred_np, y_pred_cart_np = x_pred.numpy(), y_pred_cart.numpy()
    
    # Draw the reference circles
    inner_circle = plt.Circle((0, 0), r_inner, color='black', fill=False, linewidth=1, alpha=0.7, zorder=1)
    outer_circle = plt.Circle((0, 0), r_outer, color='black', fill=False, linewidth=1, alpha=0.7, zorder=1)
    ax.add_patch(inner_circle)
    ax.add_patch(outer_circle)
    ax.scatter([0], [0], color='#333333', s=30, zorder=2) # Center dot
    
    # Draw the connecting lines (spokes)
    for i in range(len(y_test)):
        ax.plot([x_test_np[i], x_pred_np[i]], 
                [y_test_cart_np[i], y_pred_cart_np[i]], 
                color='gray', alpha=0.5, linewidth=1.2, zorder=2)

    # Scatter the points
    color_true = '#0072B2'
    color_pred = '#D55E00'
    
    ax.scatter(x_test_np, y_test_cart_np, 
               facecolors=color_true, edgecolors='black', 
               s=60, zorder=3, label='True (Observed)')
    ax.scatter(x_pred_np, y_pred_cart_np, 
               facecolors=color_pred, edgecolors='black', 
               s=60, zorder=3, label='Predicted')

    # Formatting
    ax.set_aspect('equal')
    padding = 0.4
    ax.set_xlim(-r_outer - padding, r_outer + padding)
    ax.set_ylim(-r_outer - padding, r_outer + padding)
    ax.axis('off') 
    ax.legend(loc='upper right', bbox_to_anchor=(1.1, 1), frameon=False, fontsize=10)
    ax.text(0, r_outer + 0.1, 'N (0 rad)', ha='center', va='bottom', fontsize=11)
    ax.set_title(title, y=-0.05, fontsize=14, fontweight='bold')


def vectorize(x, multichannel=False):
    """Vectorize data in any shape.

    Args:
        x (torch.Tensor): input data
        multichannel (bool, optional): whether to keep the multiple channels (in the second dimension). Defaults to False.

    Returns:
        torch.Tensor: data of shape (sample_size, dimension) or (sample_size, num_channel, dimension) if multichannel is True.
    """
    if len(x.shape) == 1:
        return x.unsqueeze(1)
    if len(x.shape) == 2:
        return x
    else:
        if not multichannel: # one channel
            return x.reshape(x.shape[0], -1)
        else: # multi-channel
            return x.reshape(x.shape[0], x.shape[1], -1)
        
def cor(x, y):
    """Compute the correlation between two signals.

    Args:
        x (torch.Tensor): input data
        y (torch.Tensor): input data

    Returns:
        torch.Tensor: correlation between x and y
    """
    x = vectorize(x)
    y = vectorize(y)
    x = x - x.mean(0)
    y = y - y.mean(0)
    return ((x * y).mean()) / (x.std(unbiased=False) * y.std(unbiased=False))

def make_folder(name):
    """Make a folder.

    Args:
        name (str): folder name.
    """
    if not os.path.exists(name):
        print('Creating folder: {}'.format(name))
        os.makedirs(name)

def check_for_gpu(device):
    """Check if a CUDA device is available.

    Args:
        device (torch.device): current set device.
    """
    if device.type == "cuda":
        if torch.cuda.is_available():
            print("GPU is available, running on GPU.\n")
        else:
            print("GPU is NOT available, running instead on CPU.\n")
    else:
        if torch.cuda.is_available():
            print("Warning: You have a CUDA device, so you may consider using GPU for potential acceleration\n by setting device to 'cuda'.\n")
        else:
            print("Running on CPU.\n")


# Discarded CD equality testing procedure:

# def trigonometric_manova_two_sample(x1, x2):
#     r"""
#     Computes the trigonometric MANOVA (Hotelling's :math:`T^2`) test for two circular samples.

#     This function tests the null hypothesis :math:`H_0` that the mean vectors of two 
#     independent circular samples are equal against the alternative :math:`H_1` that they 
#     are different. It operates by embedding the angular data into a bivariate Cartesian 
#     space using trigonometric transformations and then applying the standard two-sample 
#     Hotelling's :math:`T^2` test.

#     Parameters
#     ----------
#     x1 : array-like
#         First sample of circular observations, represented as angles in radians.
#     x2 : array-like
#         Second sample of circular observations, represented as angles in radians.

#     Returns
#     -------
#     f_stat : float
#         The computed :math:`F`-statistic derived from Hotelling's :math:`T^2` value.
#     p_value : float
#         The corresponding :math:`p`-value evaluated from the :math:`F`-distribution.

#     Notes
#     -----
#     The procedure involves the following mathematical steps:

#     1. Transform the angular observations into bivariate coordinates: 
#        :math:`Y = [\cos(x), \sin(x)]`.
#     2. Compute the sample mean vectors and the sample covariance matrices for both groups.
#     3. Calculate the pooled covariance matrix :math:`S_{pool}`.
#     4. Compute Hotelling's :math:`T^2` statistic:
       
#        .. math::
#           T^2 = \\frac{n_1 n_2}{n_1 + n_2} (\bar{Y}_1 - \bar{Y}_2)^T S_{pool}^{-1} (\bar{Y}_1 - \bar{Y}_2)

#     5. Convert the :math:`T^2` statistic to an :math:`F`-statistic, which follows an 
#        :math:`F`-distribution with degrees of freedom :math:`df_1 = p` and :math:`df_2 = n - p - 1`, 
#        where :math:`p = 2` and :math:`n = n_1 + n_2`.
#     """
#     n1 = len(x1)
#     n2 = len(x2)
#     n = n1 + n2
#     p = 2  # Two dimensions: cosine and sine

#     # Transform angles to bivariate Cartesian coordinates
#     Y1 = np.column_stack([np.cos(x1), np.sin(x1)])
#     Y2 = np.column_stack([np.cos(x2), np.sin(x2)])

#     # Calculate group means
#     mean1 = np.mean(Y1, axis=0)
#     mean2 = np.mean(Y2, axis=0)

#     # Calculate sample covariance matrices (ddof=1 for unbiased estimator)
#     S1 = np.cov(Y1, rowvar=False, ddof=1)
#     S2 = np.cov(Y2, rowvar=False, ddof=1)

#     # Compute the pooled covariance matrix
#     S_pool = ((n1 - 1) * S1 + (n2 - 1) * S2) / (n - 2)

#     # Compute Hotelling's T^2 statistic
#     mean_diff = mean1 - mean2
#     inv_S_pool = np.linalg.pinv(S_pool)
#     t2 = (n1 * n2 / n) * (mean_diff @ inv_S_pool @ mean_diff.T)

#     # 6. Convert T^2 to the F-statistic
#     f_stat = t2 * (n - p - 1) / ((n - 2) * p)

#     # Calculate P-value using the F-distribution 
#     df1 = p
#     df2 = n - p - 1
#     p_value = f_dist.sf(f_stat, df1, df2) 

#     return f_stat, p_value

            
# def circular_conditional_equality_test(X_1, y_1, X_2, y_2, angle_params, random_state=42):
#     r"""
#     Tests the equality of conditional distributions for circular responses using the ANGLE framework.

#     This function evaluates the null hypothesis :math:`H_0: P_{Y|X}^{(1)} = P_{Y|X}^{(2)}` against 
#     the alternative :math:`H_1: P_{Y|X}^{(1)} \neq P_{Y|X}^{(2)}`. It trains the ANGLE generative 
#     model once on the first dataset and evaluates the generative mismatch on a randomly 
#     partitioned second dataset using two-sample circular tests.

#     Parameters
#     ----------
#     X_1 : array-like or torch.Tensor
#         Covariates for the first sample, representing :math:`\mathcal{S}_1`.
#     y_1 : array-like or torch.Tensor
#         Angular responses for the first sample :math:`\mathcal{S}_1`, bounded in :math:`[0, 2\pi)`.
#     X_2 : array-like or torch.Tensor
#         Covariates for the second sample, representing :math:`\mathcal{S}_2`.
#     y_2 : array-like or torch.Tensor
#         Angular responses for the second sample :math:`\mathcal{S}_2`, bounded in :math:`[0, 2\pi)`.
#     angle_params : dict
#         Dictionary of hyperparameters used to initialize the ANGLE model.
#     random_state : int, default=42
#         Random seed for reproducibility in model initialization and dataset partitioning.

#     Returns
#     -------
#     p_val_kuiper : float
#         The :math:`p`-value obtained from the two-sample Kuiper's test.
#     p_val_manova : float
#         The :math:`p`-value obtained from the Trigonometric MANOVA two-sample test.

#     Notes
#     -----
#     The testing procedure implements Algorithm 1 from the ANGLE framework:
    
#     1. Fit the ANGLE network on :math:`\mathcal{S}_1` to obtain the generative model :math:`\tilde{g}_1`.
#     2. Randomly partition :math:`\mathcal{S}_2` into two equal halves, :math:`\mathcal{S}_{21}` and :math:`\mathcal{S}_{22}`.
#     3. Generate synthetic circular responses :math:`\tilde{Y}_{21,i} = \tilde{g}_1(X_{21,i}, \epsilon_i)` 
#        for the covariates in :math:`\mathcal{S}_{21}`.
#     4. Compare the synthetic responses :math:`\tilde{\mathcal{S}}_{21}` with the true held-out 
#        responses :math:`\mathcal{S}_{22}` using standard circular two-sample tests. Under :math:`H_0`, 
#        these sets of responses are approximately identically distributed.
#     """
#     from .ANGLE import ANGLE
#     # Fit structured ANGLE on S1
#     angle_S1 = ANGLE(
#         X_1, y_1, 
#         **angle_params,
#         sdr=False,             
#         random_state=random_state
#     )
    
#     # Randomly partition S2 into two equal halves
#     X_21, X_22, y_21, y_22 = train_test_split(
#         X_2, y_2, 
#         test_size=0.5, 
#         random_state=random_state
#     )
    
#     # Generate synthetic circular responses for S21
#     y_21_synth_tensor = angle_S1.sample(X_21, sample_size=1)
    
#     y_21_synth = y_21_synth_tensor.detach().cpu().numpy().flatten() % (2 * np.pi)
#     y_22_true = y_22.detach().cpu().numpy().flatten() % (2 * np.pi)
    
#     # Perform both tests: Kuiper and MANOVA
#     _, p_val_kuiper = kuiper_two(y_21_synth, y_22_true)
#     _, p_val_manova = trigonometric_manova_two_sample(y_21_synth, y_22_true)
    
#     return p_val_kuiper, p_val_manova
