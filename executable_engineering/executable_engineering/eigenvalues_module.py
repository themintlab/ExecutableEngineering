import numpy as np
import plotly.colors as pcolors
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.integrate import solve_ivp
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import diags, kronsum


# =====================================================================
# 1. Pedagogical Eigenvalue Algorithms
#    Exposed in notebooks via {literalinclude} and exe.display_source()
# =====================================================================


def coupled_oscillators(t, y, k=1.0, m=1.0):
    x1, x2, v1, v2 = y
    dv1dt = -(k / m) * (2.0 * x1 - x2)
    dv2dt = -(k / m) * (-x1 + 2.0 * x2)
    return [v1, v2, dv1dt, dv2dt]


def power_method(A, v0, max_iter=100, tol=1e-8):
    A = np.asarray(A, dtype=float)
    v = np.asarray(v0, dtype=float)
    v = v / np.linalg.norm(v)
    vectors = [v.copy()]
    eigenvalues = [float(v @ (A @ v))]

    for _ in range(max_iter):
        w = A @ v
        w_norm = np.linalg.norm(w)
        if w_norm < 1e-15:
            break
        v = w / w_norm
        lam = float(v @ (A @ v))
        vectors.append(v.copy())
        eigenvalues.append(lam)
        if np.linalg.norm(A @ v - lam * v) < tol:
            break

    return eigenvalues[-1], v, vectors, eigenvalues


def inverse_power_method(A, v0, max_iter=100, tol=1e-8):
    A = np.asarray(A, dtype=float)
    lu, piv = lu_factor(A)
    v = np.asarray(v0, dtype=float)
    v = v / np.linalg.norm(v)
    vectors = [v.copy()]
    eigenvalues = [float(v @ (A @ v))]

    for _ in range(max_iter):
        w = lu_solve((lu, piv), v)
        v = w / np.linalg.norm(w)
        lam = float(v @ (A @ v))
        vectors.append(v.copy())
        eigenvalues.append(lam)
        if np.linalg.norm(A @ v - lam * v) < tol:
            break

    return eigenvalues[-1], v, vectors, eigenvalues


def qr_eigenvalues(A, tol=1e-10, max_iter=200):
    Ak = np.array(A, dtype=float)
    V = np.eye(Ak.shape[0])
    history = [Ak.copy()]
    off_diag_norms = [float(np.linalg.norm(np.tril(Ak, -1)))]

    for _ in range(max_iter):
        Q, R = np.linalg.qr(Ak)
        Ak = R @ Q
        V = V @ Q
        history.append(Ak.copy())
        off_diag = float(np.linalg.norm(np.tril(Ak, -1)))
        off_diag_norms.append(off_diag)
        if off_diag < tol:
            break

    return np.diag(Ak), V, history, off_diag_norms


def membrane_laplacian_2d(Nx=30, Ny=30, Lx=1.0, Ly=1.0):
    dx = Lx / (Nx + 1)
    dy = Ly / (Ny + 1)
    Tx = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(Nx, Nx), format="csc") / dx**2
    Ty = diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(Ny, Ny), format="csc") / dy**2
    return kronsum(Tx, Ty, format="csc")


def _add_2d_transformation_traces(fig, A, symmetric=False, row=None, col=None):
    A = np.asarray(A, dtype=float)
    theta_fine = np.linspace(0.0, 2.0 * np.pi, 160)
    unit_fine = np.vstack([np.cos(theta_fine), np.sin(theta_fine)])
    trans_fine = A @ unit_fine

    num_pts = 16
    angles = np.linspace(0.0, 2.0 * np.pi, num_pts, endpoint=False)
    unit_pts = np.vstack([np.cos(angles), np.sin(angles)])
    trans_pts = A @ unit_pts
    pt_colors = pcolors.sample_colorscale(
        "Turbo", np.linspace(0.05, 0.95, num_pts)
    )

    trace_kwargs = {}
    if row is not None and col is not None:
        trace_kwargs = {"row": row, "col": col}

    fig.add_trace(
        go.Scatter(
            x=unit_fine[0],
            y=unit_fine[1],
            mode="lines",
            name="Unit circle x",
            line=dict(color="#6B7280", width=1.5),
            hoverinfo="skip",
        ),
        **trace_kwargs,
    )
    fig.add_trace(
        go.Scatter(
            x=trans_fine[0],
            y=trans_fine[1],
            mode="lines",
            name="Transformed Ax",
            line=dict(color="#111827", width=1.5, dash="dash"),
            hoverinfo="skip",
        ),
        **trace_kwargs,
    )
    fig.add_trace(
        go.Scatter(
            x=unit_pts[0],
            y=unit_pts[1],
            mode="markers",
            marker=dict(size=8, color=pt_colors, line=dict(color="black", width=0.5)),
            name="Unit points",
            showlegend=False,
            hovertemplate="x = (%{x:.2f}, %{y:.2f})<extra></extra>",
        ),
        **trace_kwargs,
    )
    fig.add_trace(
        go.Scatter(
            x=trans_pts[0],
            y=trans_pts[1],
            mode="markers",
            marker=dict(
                size=9,
                symbol="diamond",
                color=pt_colors,
                line=dict(color="black", width=0.5),
            ),
            name="Transformed points",
            showlegend=False,
            hovertemplate="Ax = (%{x:.2f}, %{y:.2f})<extra></extra>",
        ),
        **trace_kwargs,
    )

    eigvals, eigvecs = np.linalg.eigh(A) if symmetric else np.linalg.eig(A)
    eig_colors = ["#DC2626", "#059669"]
    all_real = np.all(np.abs(np.imag(eigvals)) < 1e-10)

    if all_real:
        eigvals = np.real(eigvals)
        eigvecs = np.real(eigvecs)
        for i in range(2):
            v = eigvecs[:, i]
            v = v / np.linalg.norm(v)
            lam = eigvals[i]
            Av = lam * v
            fig.add_trace(
                go.Scatter(
                    x=[0.0, v[0]],
                    y=[0.0, v[1]],
                    mode="lines+markers",
                    line=dict(color=eig_colors[i], width=2, dash="dot"),
                    marker=dict(size=[4, 7], color=eig_colors[i]),
                    name=f"v{i + 1} (unit)",
                    showlegend=False,
                    hovertemplate=f"v{i + 1} = (%{{x:.2f}}, %{{y:.2f}})<extra></extra>",
                ),
                **trace_kwargs,
            )
            fig.add_trace(
                go.Scatter(
                    x=[0.0, Av[0]],
                    y=[0.0, Av[1]],
                    mode="lines+markers",
                    line=dict(color=eig_colors[i], width=3.5),
                    marker=dict(size=[4, 11], symbol=["circle", "arrow-bar-up"], angleref="previous", color=eig_colors[i]),
                    name=f"λ{i + 1} v{i + 1} (λ{i + 1} = {lam:.2f})",
                    hovertemplate=f"λ{i + 1} v{i + 1} = (%{{x:.2f}}, %{{y:.2f}})<extra></extra>",
                ),
                **trace_kwargs,
            )

    max_extent = max(
        1.5,
        float(np.max(np.abs(trans_fine))) * 1.15,
    )
    return eigvals, eigvecs, all_real, max_extent


def _matrix_subtitle(eigvals, all_real, symmetric=False, eigvecs=None):
    if not all_real:
        return (
            f"Complex eigenvalues: λ = {eigvals[0].real:.2f} ± "
            f"{abs(eigvals[0].imag):.2f}i (no real eigenvectors)"
        )
    if symmetric and eigvecs is not None:
        dot = float(eigvecs[:, 0] @ eigvecs[:, 1])
        return f"λ₁ = {eigvals[0]:.3g}, λ₂ = {eigvals[1]:.3g} (v₁ · v₂ = {dot:.1e})"
    return f"Real eigenvalues: λ₁ = {eigvals[0]:.3g}, λ₂ = {eigvals[1]:.3g}"


def plot_matrix_eigenvectors(A=None, title="Linear Transformation & Eigenvectors", presets=True):
    default_A = np.array([[1.5, 0.5], [0.2, 1.0]], dtype=float)
    A_user = default_A if A is None else np.asarray(A, dtype=float)

    cases = [("Custom A", A_user)]
    if presets:
        preset_list = [
            ("Shear", np.array([[1.0, 1.0], [0.0, 1.0]])),
            ("Reflection", np.array([[0.0, 1.0], [1.0, 0.0]])),
            ("Singular (λ=0)", np.array([[1.0, 1.0], [1.0, 1.0]])),
            ("Rotation (Complex)", np.array([[0.0, -1.0], [1.0, 0.0]])),
        ]
        for label, mat in preset_list:
            if not np.allclose(mat, A_user):
                cases.append((label, mat))

    fig = go.Figure()
    case_ranges = []
    case_meta = []

    for idx, (label, mat) in enumerate(cases):
        start = len(fig.data)
        eigvals, eigvecs, all_real, lim = _add_2d_transformation_traces(
            fig, mat, symmetric=False
        )
        end = len(fig.data)
        for tr in fig.data[start:end]:
            tr.visible = idx == 0
        case_ranges.append((start, end))
        sub = _matrix_subtitle(eigvals, all_real)
        mat_str = f"A = [[{mat[0,0]:g}, {mat[0,1]:g}], [{mat[1,0]:g}, {mat[1,1]:g}]]"
        case_meta.append((label, f"{title} ({label})<br><sup>{mat_str} — {sub}</sup>", lim))

    total = len(fig.data)
    buttons = []
    for (start, end), (label, full_title, lim) in zip(case_ranges, case_meta):
        vis = [False] * total
        for j in range(start, end):
            vis[j] = True
        buttons.append(
            dict(
                label=label,
                method="update",
                args=[
                    {"visible": vis},
                    {
                        "title": full_title,
                        "xaxis.range": [-lim, lim],
                        "yaxis.range": [-lim, lim],
                    },
                ],
            )
        )

    init_lim = case_meta[0][2]
    layout_kwargs = dict(
        title=case_meta[0][1],
        template="plotly_white",
        width=680,
        height=580,
        margin=dict(t=110, b=80),
        xaxis=dict(title="x₁", range=[-init_lim, init_lim], zeroline=True, zerolinecolor="#9CA3AF"),
        yaxis=dict(
            title="x₂",
            range=[-init_lim, init_lim],
            scaleanchor="x",
            scaleratio=1,
            zeroline=True,
            zerolinecolor="#9CA3AF",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.20, xanchor="center", x=0.5),
    )
    if len(buttons) > 1:
        layout_kwargs["updatemenus"] = [
            dict(
                type="buttons",
                direction="right",
                active=0,
                x=0.5,
                xanchor="center",
                y=1.13,
                yanchor="top",
                buttons=buttons,
                showactive=True,
            )
        ]

    fig.update_layout(**layout_kwargs)
    return fig


def plot_symmetric_eigenvectors(A=None, title="Symmetric Matrix & Quadratic Form", presets=True):
    default_A = np.array([[2.0, 0.8], [0.8, 1.0]], dtype=float)
    A_in = default_A if A is None else np.asarray(A, dtype=float)
    a0, b0, d0 = A_in[0, 0], 0.5 * (A_in[0, 1] + A_in[1, 0]), A_in[1, 1]
    A_user = np.array([[a0, b0], [b0, d0]], dtype=float)

    cases = [("Positive Definite (Bowl)" if A is None else "Custom A", A_user)]
    if presets:
        preset_list = [
            ("Positive Definite (Bowl)", np.array([[2.0, 0.8], [0.8, 1.0]])),
            ("Indefinite (Saddle)", np.array([[2.0, 0.8], [0.8, -1.0]])),
            ("Negative Definite (Cap)", np.array([[-2.0, -0.8], [-0.8, -1.0]])),
            ("Isotropic (λ₁ = λ₂)", np.array([[1.5, 0.0], [0.0, 1.5]])),
        ]
        for label, mat in preset_list:
            if not np.allclose(mat, A_user):
                cases.append((label, mat))

    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "xy"}, {"type": "surface"}]],
        subplot_titles=(
            "2D Transformation (Orthogonal Eigenvectors)",
            "Quadratic Form z = ½ xᵀ A x",
        ),
        horizontal_spacing=0.08,
    )

    grid = np.linspace(-2.0, 2.0, 45)
    X, Y = np.meshgrid(grid, grid)
    t = np.linspace(-2.0, 2.0, 80)
    eig_colors = ["#DC2626", "#059669"]

    case_ranges = []
    case_meta = []

    for idx, (label, mat) in enumerate(cases):
        a, b, d = mat[0, 0], mat[0, 1], mat[1, 1]
        start = len(fig.data)
        eigvals, eigvecs, _, lim = _add_2d_transformation_traces(
            fig, mat, symmetric=True, row=1, col=1
        )

        Z = 0.5 * (a * X**2 + 2.0 * b * X * Y + d * Y**2)
        z_span = max(float(np.ptp(Z)), 1.0)
        z_lift = 0.015 * z_span

        fig.add_trace(
            go.Surface(
                x=X,
                y=Y,
                z=Z,
                colorscale="Viridis",
                opacity=0.82,
                showscale=False,
                name="½ xᵀ A x",
            ),
            row=1,
            col=2,
        )

        for i in range(2):
            v = eigvecs[:, i] / np.linalg.norm(eigvecs[:, i])
            xl = v[0] * t
            yl = v[1] * t
            zl = 0.5 * (a * xl**2 + 2.0 * b * xl * yl + d * yl**2) + z_lift
            fig.add_trace(
                go.Scatter3d(
                    x=xl,
                    y=yl,
                    z=zl,
                    mode="lines",
                    line=dict(color=eig_colors[i], width=7),
                    name=f"Principal axis {i + 1} (λ{i + 1} = {eigvals[i]:.2f})",
                    showlegend=False,
                ),
                row=1,
                col=2,
            )

        end = len(fig.data)
        for tr in fig.data[start:end]:
            tr.visible = idx == 0

        case_ranges.append((start, end))
        sub = _matrix_subtitle(eigvals, True, symmetric=True, eigvecs=eigvecs)
        mat_str = f"A = [[{a:g}, {b:g}], [{b:g}, {d:g}]]"
        case_meta.append((label, f"{title} ({label})<br><sup>{mat_str} — {sub}</sup>", lim))

    total = len(fig.data)
    buttons = []
    for (start, end), (label, full_title, lim) in zip(case_ranges, case_meta):
        vis = [False] * total
        for j in range(start, end):
            vis[j] = True
        buttons.append(
            dict(
                label=label,
                method="update",
                args=[
                    {"visible": vis},
                    {
                        "title": full_title,
                        "xaxis.range": [-lim, lim],
                        "yaxis.range": [-lim, lim],
                    },
                ],
            )
        )

    init_lim = case_meta[0][2]
    fig.update_xaxes(title_text="x₁", range=[-init_lim, init_lim], zeroline=True, row=1, col=1)
    fig.update_yaxes(
        title_text="x₂",
        range=[-init_lim, init_lim],
        scaleanchor="x",
        scaleratio=1,
        zeroline=True,
        row=1,
        col=1,
    )
    layout_kwargs = dict(
        title=case_meta[0][1],
        template="plotly_white",
        height=560,
        margin=dict(t=120, b=70),
        scene=dict(xaxis_title="x₁", yaxis_title="x₂", zaxis_title="z"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.25),
    )
    if len(buttons) > 1:
        layout_kwargs["updatemenus"] = [
            dict(
                type="buttons",
                direction="right",
                active=0,
                x=0.5,
                xanchor="center",
                y=1.18,
                yanchor="top",
                buttons=buttons,
                showactive=True,
            )
        ]

    fig.update_layout(**layout_kwargs)
    return fig


def _solve_oscillators_series(x1_0, x2_0, k, m, t_end):
    y0 = [x1_0, x2_0, 0.0, 0.0]
    sol = solve_ivp(
        coupled_oscillators,
        (0.0, t_end),
        y0,
        args=(k, m),
        max_step=0.05,
        dense_output=True,
    )
    t = np.linspace(0.0, t_end, 1200)
    x1, x2, _, _ = sol.sol(t)
    dt = t[1] - t[0]
    omega = 2.0 * np.pi * np.fft.rfftfreq(len(t), d=dt)
    amp1 = 2.0 * np.abs(np.fft.rfft(x1)) / len(t)
    amp2 = 2.0 * np.abs(np.fft.rfft(x2)) / len(t)
    return t, x1, x2, omega, amp1, amp2


def plot_coupled_oscillators(x1_0=1.0, x2_0=None, k=1.0, m=1.0, t_end=60.0):
    w1 = np.sqrt(k / m)
    w2 = np.sqrt(3.0 * k / m)

    if x2_0 is None:
        x2_values = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
        default_idx = 4
    else:
        x2_values = [float(x2_0)]
        default_idx = 0

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "Displacements x₁(t) and x₂(t)",
            "Angular Frequency Spectrum (FFT)",
        ),
        vertical_spacing=0.16,
    )

    for idx, x2_val in enumerate(x2_values):
        t, x1, x2, omega, amp1, amp2 = _solve_oscillators_series(
            x1_0, x2_val, k, m, t_end
        )
        vis = idx == default_idx
        fig.add_trace(
            go.Scatter(
                x=t, y=x1, mode="lines", name="x₁(t)",
                line=dict(color="#2563EB", width=2), visible=vis,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=t, y=x2, mode="lines", name="x₂(t)",
                line=dict(color="#DC2626", width=2, dash="dash"), visible=vis,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=omega, y=amp1, mode="lines", name="|FFT(x₁)|",
                line=dict(color="#2563EB", width=2), visible=vis,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=omega, y=amp2, mode="lines", name="|FFT(x₂)|",
                line=dict(color="#DC2626", width=2, dash="dash"), visible=vis,
            ),
            row=2,
            col=1,
        )

    fig.add_vline(
        x=w1,
        line_dash="dot",
        line_color="#059669",
        annotation_text=f"ω₁ = {w1:.2f}",
        annotation_position="top right",
        row=2,
        col=1,
    )
    fig.add_vline(
        x=w2,
        line_dash="dot",
        line_color="#7C3AED",
        annotation_text=f"ω₂ = {w2:.2f}",
        annotation_position="top right",
        row=2,
        col=1,
    )

    def _title_for(x2_val):
        mode_note = ""
        if np.isclose(x2_val, x1_0):
            mode_note = " — In-phase normal mode (ω₁ only!)"
        elif np.isclose(x2_val, -x1_0):
            mode_note = " — Out-of-phase normal mode (ω₂ only!)"
        return f"Coupled Oscillators: x₁(0) = {x1_0:g}, x₂(0) = {x2_val:g}{mode_note}"

    layout_kwargs = dict(
        title=_title_for(x2_values[default_idx]),
        template="plotly_white",
        height=580 if len(x2_values) > 1 else 540,
    )

    if len(x2_values) > 1:
        steps = []
        total = 4 * len(x2_values)
        for idx, x2_val in enumerate(x2_values):
            vis = [False] * total
            for j in range(4 * idx, 4 * idx + 4):
                vis[j] = True
            steps.append(
                dict(
                    method="update",
                    args=[{"visible": vis}, {"title": _title_for(x2_val)}],
                    label=f"{x2_val:g}",
                )
            )
        layout_kwargs["sliders"] = [
            dict(
                active=default_idx,
                currentvalue={"prefix": "Initial x₂(0) = "},
                pad={"t": 50},
                steps=steps,
            )
        ]

    fig.update_xaxes(title_text="Time t", row=1, col=1)
    fig.update_yaxes(title_text="Displacement", range=[-1.6, 1.6], row=1, col=1)
    fig.update_xaxes(title_text="Angular frequency ω", range=[0.0, 3.0 * w2], row=2, col=1)
    fig.update_yaxes(title_text="Amplitude", range=[0.0, 1.2], row=2, col=1)
    fig.update_layout(**layout_kwargs)
    return fig


def plot_power_method(A, vectors, eigenvalues, title="Power Method Convergence"):
    A = np.asarray(A, dtype=float)
    vecs = np.asarray(vectors, dtype=float)
    lams = np.asarray(eigenvalues, dtype=float)
    n_steps = len(vecs)
    iters = np.arange(n_steps)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Unit Vector Direction v⁽ᵏ⁾", "Rayleigh Quotient λ⁽ᵏ⁾"),
        horizontal_spacing=0.12,
    )

    # Static background traces on left (unit circle + true eigenvector lines)
    theta = np.linspace(0.0, 2.0 * np.pi, 160)
    fig.add_trace(
        go.Scatter(
            x=np.cos(theta),
            y=np.sin(theta),
            mode="lines",
            line=dict(color="#D1D5DB", width=1.5),
            name="Unit circle",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    eigvals_true, eigvecs_true = np.linalg.eig(A)
    n_static = 1
    if np.all(np.abs(np.imag(eigvals_true)) < 1e-10):
        eigvals_true = np.real(eigvals_true)
        eigvecs_true = np.real(eigvecs_true)
        ref_colors = ["#9CA3AF", "#6B7280"]
        for i in range(2):
            v = eigvecs_true[:, i] / np.linalg.norm(eigvecs_true[:, i])
            fig.add_trace(
                go.Scatter(
                    x=[-1.2 * v[0], 1.2 * v[0]],
                    y=[-1.2 * v[1], 1.2 * v[1]],
                    mode="lines",
                    line=dict(color=ref_colors[i], width=1.5, dash="dash"),
                    name=f"Eigendirection (λ = {eigvals_true[i]:.2g})",
                ),
                row=1,
                col=1,
            )
            n_static += 1

    # Static convergence curve on right
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=lams,
            mode="lines+markers",
            line=dict(color="#2563EB", width=2),
            marker=dict(size=6),
            name="λ⁽ᵏ⁾ estimate",
        ),
        row=1,
        col=2,
    )
    n_static += 1

    # Dynamic traces (2 per iteration: vector + highlighted marker)
    default_idx = n_steps - 1
    for k in range(n_steps):
        vis = k == default_idx
        fig.add_trace(
            go.Scatter(
                x=[0.0, vecs[k, 0]],
                y=[0.0, vecs[k, 1]],
                mode="lines+markers",
                line=dict(color="#DC2626", width=3.5),
                marker=dict(size=[5, 11], color="#DC2626"),
                name="Current iterate v⁽ᵏ⁾",
                showlegend=True,
                visible=vis,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[iters[k]],
                y=[lams[k]],
                mode="markers",
                marker=dict(size=12, color="#DC2626", symbol="diamond"),
                name="Current λ⁽ᵏ⁾",
                showlegend=False,
                visible=vis,
            ),
            row=1,
            col=2,
        )

    steps = []
    for k in range(n_steps):
        vis = [True] * n_static + [False] * (2 * n_steps)
        vis[n_static + 2 * k] = True
        vis[n_static + 2 * k + 1] = True
        steps.append(
            dict(
                method="update",
                args=[
                    {"visible": vis},
                    {
                        "title": f"{title} — Iteration {k} (λ ≈ {lams[k]:.6f})"
                    },
                ],
                label=str(k),
            )
        )

    fig.update_xaxes(title_text="v₁", range=[-1.35, 1.35], zeroline=True, row=1, col=1)
    fig.update_yaxes(
        title_text="v₂",
        range=[-1.35, 1.35],
        scaleanchor="x",
        scaleratio=1,
        zeroline=True,
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Iteration k", row=1, col=2)
    fig.update_yaxes(title_text="Rayleigh quotient λ⁽ᵏ⁾", row=1, col=2)
    fig.update_layout(
        title=f"{title} — Iteration {default_idx} (λ ≈ {lams[default_idx]:.6f})",
        template="plotly_white",
        height=490,
        sliders=[
            dict(
                active=default_idx,
                currentvalue={"prefix": "Iteration k = "},
                pad={"t": 50},
                steps=steps,
            )
        ],
    )
    return fig


def plot_qr_convergence(history, off_diag_norms, title="QR Eigenvalue Algorithm Convergence"):
    n_total = len(history)
    if n_total > 21:
        step_indices = sorted(set(np.linspace(0, n_total - 1, 21, dtype=int).tolist()))
    else:
        step_indices = list(range(n_total))

    norms = np.maximum(np.asarray(off_diag_norms, dtype=float), 1e-16)
    iters = np.arange(n_total)
    n = history[0].shape[0]
    labels = [f"{i + 1}" for i in range(n)]
    zmax = max(float(np.max(np.abs(history[0]))), 1e-12)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Matrix Entries A⁽ᵏ⁾ (colored by |Aᵢⱼ|)",
            "Strictly Lower-Triangular Norm vs Iteration",
        ),
        horizontal_spacing=0.14,
    )

    # Static convergence curve on right
    fig.add_trace(
        go.Scatter(
            x=iters,
            y=norms,
            mode="lines+markers",
            line=dict(color="#2563EB", width=2),
            marker=dict(size=5),
            name="‖tril(A⁽ᵏ⁾, −1)‖",
        ),
        row=1,
        col=2,
    )
    n_static = 1

    default_pos = 0
    for pos, k in enumerate(step_indices):
        Ak = history[k]
        vis = pos == default_pos
        fig.add_trace(
            go.Heatmap(
                z=np.abs(Ak),
                x=labels,
                y=labels,
                text=np.round(Ak, 4),
                texttemplate="%{text}",
                colorscale="Blues",
                zmin=0.0,
                zmax=zmax,
                showscale=False,
                visible=vis,
                hovertemplate="A[%{y}, %{x}] = %{text}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[k],
                y=[norms[k]],
                mode="markers",
                marker=dict(size=12, color="#DC2626", symbol="diamond"),
                name="Selected iteration",
                showlegend=False,
                visible=vis,
            ),
            row=1,
            col=2,
        )

    steps = []
    for pos, k in enumerate(step_indices):
        vis = [True] * n_static + [False] * (2 * len(step_indices))
        vis[n_static + 2 * pos] = True
        vis[n_static + 2 * pos + 1] = True
        steps.append(
            dict(
                method="update",
                args=[
                    {"visible": vis},
                    {
                        "title": f"{title} — Iteration {k} (off-diagonal norm = {off_diag_norms[k]:.2e})"
                    },
                ],
                label=str(k),
            )
        )

    fig.update_xaxes(title_text="Column j", row=1, col=1)
    fig.update_yaxes(title_text="Row i", autorange="reversed", row=1, col=1)
    fig.update_xaxes(title_text="Iteration k", row=1, col=2)
    fig.update_yaxes(title_text="‖tril(A⁽ᵏ⁾, −1)‖", type="log", row=1, col=2)
    fig.update_layout(
        title=f"{title} — Iteration {step_indices[default_pos]} (off-diagonal norm = {off_diag_norms[step_indices[default_pos]]:.2e})",
        template="plotly_white",
        height=490,
        sliders=[
            dict(
                active=default_pos,
                currentvalue={"prefix": "Iteration k = "},
                pad={"t": 50},
                steps=steps,
            )
        ],
    )
    return fig


def plot_membrane_modes(eigenvalues, eigenvectors, Nx, Ny, Lx=1.0, Ly=1.0, modes=4):
    order = np.argsort(eigenvalues)
    eigenvalues = np.asarray(eigenvalues)[order]
    eigenvectors = np.asarray(eigenvectors)[:, order]

    x = np.linspace(0.0, Lx, Nx + 2)
    y = np.linspace(0.0, Ly, Ny + 2)
    X, Y = np.meshgrid(x, y)

    cols = 2
    rows = int(np.ceil(modes / cols))
    titles = [f"Mode {i + 1}: λ = {eigenvalues[i]:.2f}" for i in range(modes)]
    specs = [[{"type": "surface"} for _ in range(cols)] for _ in range(rows)]

    fig = make_subplots(
        rows=rows,
        cols=cols,
        specs=specs,
        subplot_titles=titles,
        horizontal_spacing=0.04,
        vertical_spacing=0.08,
    )

    scene_updates = {}
    for idx in range(modes):
        r = idx // cols + 1
        c = idx % cols + 1
        mode_2d = np.pad(
            eigenvectors[:, idx].reshape(Ny, Nx),
            pad_width=1,
            mode="constant",
            constant_values=0.0,
        )
        peak = max(float(np.max(np.abs(mode_2d))), 1e-12)
        mode_2d = mode_2d / peak

        fig.add_trace(
            go.Surface(
                x=X,
                y=Y,
                z=mode_2d,
                colorscale="RdBu",
                cmin=-1.0,
                cmax=1.0,
                showscale=(idx == 0),
                colorbar=dict(title="Normalized u", x=1.02) if idx == 0 else None,
            ),
            row=r,
            col=c,
        )
        scene_key = "scene" if idx == 0 else f"scene{idx + 1}"
        scene_updates[scene_key] = dict(
            xaxis=dict(title="x", range=[0.0, Lx]),
            yaxis=dict(title="y", range=[0.0, Ly]),
            zaxis=dict(title="u", range=[-1.05, 1.05]),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=0.65),
        )

    fig.update_layout(
        title="Fundamental Vibrational Modes of a Clamped Square Membrane",
        template="plotly_white",
        height=380 * rows + 60,
        width=820,
        **scene_updates,
    )
    return fig
