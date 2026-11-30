import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import Delaunay
from matplotlib.path import Path

# ==========================================
# ЧАСТИНА 1: ГЕОМЕТРІЯ ТА ТРИАНГУЛЯЦІЯ (ЛР №1)
# ==========================================

def get_triangle_data(pts):
    A, B, C = pts[0], pts[1], pts[2]
    a, b, c = np.linalg.norm(B - C), np.linalg.norm(A - C), np.linalg.norm(A - B)
    
    area = 0.5 * abs(A[0]*(B[1] - C[1]) + B[0]*(C[1] - A[1]) + C[0]*(A[1] - B[1]))
    
    cos_vals = [
        np.clip((b**2 + c**2 - a**2) / (2 * b * c), -1.0, 1.0),
        np.clip((a**2 + c**2 - b**2) / (2 * a * c), -1.0, 1.0),
        np.clip((a**2 + b**2 - c**2) / (2 * a * b), -1.0, 1.0)
    ]
    min_deg = float(np.min(np.degrees(np.arccos(cos_vals))))

    D = 2 * (A[0] * (B[1] - C[1]) + B[0] * (C[1] - A[1]) + C[0] * (A[1] - B[1]))
    if abs(D) < 1e-9:
        return min_deg, area, np.mean(pts, axis=0)
    
    ux = ((A[0]**2 + A[1]**2)*(B[1] - C[1]) + (B[0]**2 + B[1]**2)*(C[1] - A[1]) + (C[0]**2 + C[1]**2)*(A[1] - B[1])) / D
    uy = ((A[0]**2 + A[1]**2)*(C[0] - B[0]) + (B[0]**2 + B[1]**2)*(A[0] - C[0]) + (C[0]**2 + C[1]**2)*(B[0] - A[0])) / D
    return min_deg, area, np.array([ux, uy])

def check_convexity(pts):
    n = len(pts)
    signs = []
    for i in range(n):
        v1 = pts[(i + 1) % n] - pts[i]
        v2 = pts[(i + 2) % n] - pts[(i + 1) % n]
        cross_2d = v1[0] * v2[1] - v1[1] * v2[0]
        if abs(cross_2d) > 1e-7:
            signs.append(cross_2d > 0)
    return len(set(signs)) <= 1

def generate_mesh(poly, edge_types, target_angle, max_area, max_iter=150):
    path = Path(poly)
    n_v = len(poly)
    pts = []
    seg_len = sum(np.linalg.norm(poly[(i+1)%n_v] - poly[i]) for i in range(n_v)) / (n_v * 3)
    
    for i in range(n_v):
        p1, p2 = poly[i], poly[(i+1)%n_v]
        n_segs = max(1, int(np.ceil(np.linalg.norm(p2 - p1) / seg_len)))
        for j in range(n_segs):
            pts.append(p1 + (p2 - p1) * (j / n_segs))
    pts = np.array(pts)

    for _ in range(max_iter):
        tri = Delaunay(pts)
        simplices = tri.simplices[path.contains_points(np.mean(pts[tri.simplices], axis=1), radius=-1e-5)]
        
        bad_elems = []
        for s in simplices:
            deg, area, cc = get_triangle_data(pts[s])
            if deg < target_angle or area > max_area:
                error = max(0, target_angle - deg) + max(0, (area - max_area) / max_area * 10)
                bad_elems.append((error, cc, np.mean(pts[s], axis=0)))
                
        if not bad_elems:
            break
            
        bad_elems.sort(key=lambda x: x[0], reverse=True)
        added = False
        for _, cc, centroid in bad_elems:
            candidate = cc if path.contains_point(cc) else centroid
            if np.min(np.linalg.norm(pts - candidate, axis=1)) > 1e-3:
                pts = np.vstack([pts, candidate])
                added = True
                break
        if not added:
            break

    tri = Delaunay(pts)
    simplices = tri.simplices[path.contains_points(np.mean(pts[tri.simplices], axis=1), radius=-1e-5)]
    
    # Визначаємо мітки вузлів та знаходимо всі граничні ребра (пари вузлів на кожному боці полігона)
    boundaries = [0] * len(pts)
    boundary_edges = [] # список кортежів (node_i, node_j, edge_type)
    
    for i in range(n_v):
        p1, p2 = poly[i], poly[(i+1)%n_v]
        edge_len = np.linalg.norm(p2 - p1)
        edge_nodes = []
        for idx, p in enumerate(pts):
            if abs(np.linalg.norm(p - p1) + np.linalg.norm(p2 - p) - edge_len) < 1e-4:
                # Пріоритет умови Діріхле (1) у кутових точках
                if boundaries[idx] != 1:
                    boundaries[idx] = edge_types[i]
                dist_from_p1 = np.linalg.norm(p - p1)
                edge_nodes.append((dist_from_p1, idx))
        
        # Сортуємо вузли вздовж ребра, щоб сформувати послідовні граничні відрізки
        edge_nodes.sort(key=lambda x: x[0])
        for k in range(len(edge_nodes) - 1):
            n1 = edge_nodes[k][1]
            n2 = edge_nodes[k+1][1]
            boundary_edges.append((n1, n2, edge_types[i]))
            
    return pts, simplices, boundaries, boundary_edges

# ==========================================
# ЧАСТИНА 2: ПОБУДОВА БАЗОВОЇ СЛАР (ЛР №3)
# ==========================================

def build_fem_matrices(nodes, elements, a11, a22, d_c, f_c):
    N_nodes = len(nodes)
    A = np.zeros((N_nodes, N_nodes))
    B = np.zeros(N_nodes)
    local_mats = {}
    
    for e_idx, elem in enumerate(elements):
        p = nodes[elem]
        x_i, y_i = p[0]
        x_j, y_j = p[1]
        x_m, y_m = p[2]
        
        b = np.array([y_j - y_m, y_m - y_i, y_i - y_j])
        c = np.array([x_m - x_j, x_i - x_m, x_j - x_i])
        delta = abs(x_i*(y_j - y_m) + x_j*(y_m - y_i) + x_m*(y_i - y_j))
        
        K_e = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                K_e[i, j] = (a11 * b[i] * b[j] + a22 * c[i] * c[j]) / (2.0 * delta)
                
        M_e = d_c * (delta / 24.0) * np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]])
        Q_e = f_c * (delta / 6.0) * np.array([1, 1, 1])
        
        local_mats[e_idx] = {'K': K_e, 'M': M_e, 'Q': Q_e}
        
        for i in range(3):
            B[elem[i]] += Q_e[i]
            for j in range(3):
                A[elem[i], elem[j]] += K_e[i, j] + M_e[i, j]
                
    return A, B, local_mats

# ==========================================
# ЧАСТИНА 3: ГРАНИЧНІ УМОВИ ТА РОЗВ'ЯЗОК (ЛР №4)
# ==========================================

def apply_bc_and_solve(A_base, B_base, nodes, boundaries, boundary_edges, bc_params):
    """
    1. Накладання природних граничних умов (Неймана - тип 2, Робіна - тип 3) через контурні інтеграли.
    2. Накладання головних граничних умов (Діріхле - тип 1) шляхом модифікації рядків/стовпців.
    3. Розв'язання модифікованої СЛАР A_mod * U = B_mod.
    """
    A_mod = A_base.copy()
    B_mod = B_base.copy()
    
    mode = bc_params['mode']
    
    if mode == "Аналітичний тест (Верифікація)":
        # Точний розв'язок: u(x,y) = -x^2 / 20 - y^2 / 20 + 1
        # Для a11=8, a22=2, d=0: -8*(-1/10) - 2*(-1/10) = 0.8 + 0.2 = 1.0 (точно відповідає f=1!)
        u_exact_func = lambda x, y: -(x**2)/20.0 - (y**2)/20.0 + 1.0
        du_dx_func = lambda x, y: -x / 10.0
        du_dy_func = lambda x, y: -y / 10.0
        
        sigma_beta = bc_params['sigma_beta']
        
        # 1. Природні умови (Неймана та Робіна) по граничних ребрах
        for n1, n2, b_type in boundary_edges:
            if b_type in (2, 3):
                p1, p2 = nodes[n1], nodes[n2]
                L = np.linalg.norm(p2 - p1)
                mid = 0.5 * (p1 + p2)
                
                # Зовнішня нормаль (вектор вздовж ребра (dx, dy) -> нормаль (dy, -dx)/L для обходу проти год. стрілки)
                dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                nx, ny = dy / L, -dx / L
                
                # Потік Nu = a11 * du/dx * nx + a22 * du/dy * ny у середній точці ребра
                flux_mid = bc_params['a11'] * du_dx_func(mid[0], mid[1]) * nx + \
                           bc_params['a22'] * du_dy_func(mid[0], mid[1]) * ny
                
                if b_type == 2:
                    # Умова Неймана: Nu = q_N
                    B_mod[n1] += flux_mid * L / 2.0
                    B_mod[n2] += flux_mid * L / 2.0
                elif b_type == 3:
                    # Умова Робіна: Nu + sigma_beta * u = sigma_beta * u_c
                    u_mid = u_exact_func(mid[0], mid[1])
                    rhs_robin = flux_mid + sigma_beta * u_mid
                    
                    R_e = sigma_beta * (L / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]])
                    P_e = rhs_robin * (L / 2.0) * np.array([1.0, 1.0])
                    
                    idx_pair = [n1, n2]
                    for i in range(2):
                        B_mod[idx_pair[i]] += P_e[i]
                        for j in range(2):
                            A_mod[idx_pair[i], idx_pair[j]] += R_e[i, j]
                            
        # 2. Головні умови (Діріхле - тип 1)
        for idx, b_type in enumerate(boundaries):
            if b_type == 1:
                u_val = u_exact_func(nodes[idx][0], nodes[idx][1])
                # Симетрична редукція (перенесення відомих значень у праву частину для збереження симетрії A_mod)
                for row in range(len(nodes)):
                    if row != idx and boundaries[row] != 1:
                        B_mod[row] -= A_mod[row, idx] * u_val
                A_mod[idx, :] = 0.0
                A_mod[:, idx] = 0.0
                A_mod[idx, idx] = 1.0
                B_mod[idx] = u_val
                
        u_exact_nodes = np.array([u_exact_func(p[0], p[1]) for p in nodes])
        
    else:
        # Користувацькі сталі крайові умови для Варіанта 12
        u1_val = bc_params['u1']
        q2_val = bc_params['q2']
        sigma_beta = bc_params['sigma_beta']
        uc_val = bc_params['uc']
        
        # 1. Природні умови (Неймана та Робіна)
        for n1, n2, b_type in boundary_edges:
            L = np.linalg.norm(nodes[n2] - nodes[n1])
            if b_type == 2:
                B_mod[n1] += q2_val * L / 2.0
                B_mod[n2] += q2_val * L / 2.0
            elif b_type == 3:
                R_e = sigma_beta * (L / 6.0) * np.array([[2.0, 1.0], [1, 2.0]])
                P_e = sigma_beta * uc_val * (L / 2.0) * np.array([1.0, 1.0])
                idx_pair = [n1, n2]
                for i in range(2):
                    B_mod[idx_pair[i]] += P_e[i]
                    for j in range(2):
                        A_mod[idx_pair[i], idx_pair[j]] += R_e[i, j]
                        
        # 2. Головні умови (Діріхле)
        for idx, b_type in enumerate(boundaries):
            if b_type == 1:
                for row in range(len(nodes)):
                    if row != idx and boundaries[row] != 1:
                        B_mod[row] -= A_mod[row, idx] * u1_val
                A_mod[idx, :] = 0.0
                A_mod[:, idx] = 0.0
                A_mod[idx, idx] = 1.0
                B_mod[idx] = u1_val
                
        u_exact_nodes = None

    # 3. Розв'язання СЛАР
    U_sol = np.linalg.solve(A_mod, B_mod)
    return A_mod, B_mod, U_sol, u_exact_nodes

# ==========================================
# ІНТЕРФЕЙС STREAMLIT
# ==========================================

st.set_page_config(page_title="МСЕ: Повний цикл (ЛР №1–4)", layout="wide")
st.title("Метод Скінченних Елементів: Триангуляція, Матриці та Розв'язок (Варіант 12)")

st.sidebar.header("1. Параметри Триангуляції")
target_angle = st.sidebar.slider("Мінімальний кут (°)", 10.0, 45.0, 22.0, 1.0)
max_area = st.sidebar.number_input("Максимальна площа трикутника", 0.01, 2.0, 0.15, 0.02)
preset = st.sidebar.selectbox("Область:", ["Варіант 12 (4-кутник)", "Трикутник", "П'ятикутник"])

presets = {
    "Варіант 12 (4-кутник)": ([[1.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 1.0]], [2, 1, 2, 3]),
    "Трикутник": ([[0.0, 0.0], [2.0, 0.0], [1.0, 1.73]], [1, 2, 3]),
    "П'ятикутник": ([[0.0, 0.0], [2.0, 0.0], [2.5, 1.5], [1.0, 2.5], [-0.5, 1.5]], [1, 2, 2, 3, 2])
}
poly_default, b_types = presets[preset]

verts = np.array([[float(x) for x in st.sidebar.text_input(f"V{i+1}:", f"{p[0]}, {p[1]}").replace(',', ' ').split()[:2]] 
                  for i, p in enumerate(poly_default)])

if not check_convexity(verts):
    st.sidebar.warning("Фігура неопукла!")

st.sidebar.header("2. Параметри ДФР (Варіант 12)")
a11 = st.sidebar.number_input("a11", value=8.0)
a22 = st.sidebar.number_input("a22", value=2.0)
d_c = st.sidebar.number_input("d (коеф. реакції)", value=0.0)
f_c = st.sidebar.number_input("f (джерело)", value=1.0)

st.sidebar.header("3. Граничні умови (ЛР №4)")
bc_mode = st.sidebar.radio(
    "Режим крайових умов:",
    ["Аналітичний тест (Верифікація)", "Задані сталі значення (Варіант 12)"]
)

if bc_mode == "Аналітичний тест (Верифікація)":
    st.sidebar.info("Точний розв'язок: $u(x,y) = -\\frac{x^2}{20} - \\frac{y^2}{20} + 1$")
    sigma_beta = st.sidebar.number_input("Коефіцієнт Робіна (σ/β)", value=2.0)
    bc_params = {'mode': bc_mode, 'a11': a11, 'a22': a22, 'sigma_beta': sigma_beta}
else:
    u1_val = st.sidebar.number_input("Умова Діріхле (Г1): u =", value=0.0)
    q2_val = st.sidebar.number_input("Умова Неймана (Г2): потік Nu =", value=0.0)
    sigma_beta = st.sidebar.number_input("Умова Робіна (Г3): σ/β =", value=2.0)
    uc_val = st.sidebar.number_input("Умова Робіна (Г3): u_c =", value=1.0)
    bc_params = {
        'mode': bc_mode, 'u1': u1_val, 'q2': q2_val,
        'sigma_beta': sigma_beta, 'uc': uc_val
    }

# ВИКОНАННЯ ВСІХ ЕТАПІВ
nodes, elements, boundaries, boundary_edges = generate_mesh(verts, b_types, target_angle, max_area)
A, B, local_mats = build_fem_matrices(nodes, elements, a11, a22, d_c, f_c)
A_mod, B_mod, U_sol, u_exact = apply_bc_and_solve(A, B, nodes, boundaries, boundary_edges, bc_params)

angles = [get_triangle_data(nodes[s])[0] for s in elements]
min_deg_found = min(angles) if len(angles) > 0 else 0.0

# ВКЛАДКИ ДОДАТКУ
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Триангуляція", 
    "2. Локальні Матриці", 
    "3. Базова СЛАР", 
    "4. Граничні умови та Розв'язок (ЛР №4)"
])

with tab1:
    col1, col2 = st.columns([1.1, 0.9])
    with col1:
        fig, ax = plt.subplots(figsize=(6, 6))
        for idx, (s, ang) in enumerate(zip(elements, angles)):
            pts_tri = np.vstack([nodes[s], nodes[s[0]]])
            if ang < target_angle:
                ax.fill(pts_tri[:,0], pts_tri[:,1], color='red', alpha=0.35)
            ax.plot(pts_tri[:,0], pts_tri[:,1], 'k-', lw=0.7)
            c = np.mean(nodes[s], axis=0)
            ax.text(c[0], c[1], f"E{idx}", color='blue', fontsize=7, ha='center', va='center')
            
        colors = {0: 'gray', 1: 'red', 2: 'green', 3: 'purple'}
        for idx, (p, b) in enumerate(zip(nodes, boundaries)):
            ax.plot(p[0], p[1], 'o', color=colors.get(b, 'black'), ms=4)
            ax.text(p[0]+0.02, p[1]+0.02, str(idx), fontsize=7)
            
        ax.set_aspect('equal')
        ax.grid(True, ls=':', alpha=0.5)
        ax.set_title(f"Фактичний мін. кут: {min_deg_found:.1f}° (Ціль: {target_angle:.0f}°)")
        st.pyplot(fig)
        
    with col2:
        st.metric("Мінімальний кут", f"{min_deg_found:.2f}°", delta=f"{min_deg_found - target_angle:.2f}°")
        st.write(f"**Вузлів:** {len(nodes)} | **Елементів:** {len(elements)} | **Граничних ребер:** {len(boundary_edges)}")
        
        st.write("**Таблиця зв'язності (Topology)**")
        st.dataframe(pd.DataFrame(elements, columns=['N1', 'N2', 'N3']).assign(**{"Мін. кут (°)": np.round(angles, 1)}), height=200, use_container_width=True)
        
        st.write("**Таблиця вузлів та крайових міток**")
        b_map = {0: "0 (Внутрішній)", 1: "1 (Діріхле)", 2: "2 (Неймана)", 3: "3 (Робіна)"}
        st.dataframe(pd.DataFrame(nodes, columns=['X', 'Y']).assign(Маркер=boundaries, Умова=[b_map.get(b, str(b)) for b in boundaries]), height=200, use_container_width=True)

with tab2:
    st.subheader("Локальні матриці по кожному скінченному елементу")
    for e_idx, e_mats in local_mats.items():
        with st.expander(f"Елемент №{e_idx}", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.write(f"Матриця жорсткості **$K_{{{e_idx}}}$**")
            c1.dataframe(pd.DataFrame(e_mats['K']))
            c2.write(f"Матриця мас **$M_{{{e_idx}}}$**")
            c2.dataframe(pd.DataFrame(e_mats['M']))
            c3.write(f"Вектор навантаження **$Q_{{{e_idx}}}$**")
            c3.dataframe(pd.DataFrame(e_mats['Q'], columns=["Значення"]))

with tab3:
    st.subheader(f"Базова глобальна матриця СЛАР (Розмір: {A.shape[0]}x{A.shape[1]})")
    st.write("Базова симетрична матриця $A$ (до накладання крайових умов):")
    st.dataframe(pd.DataFrame(A), use_container_width=True)
    st.write("Базовий вектор правої частини $B$:")
    st.dataframe(pd.DataFrame(B, columns=["B"]), use_container_width=True)

with tab4:
    st.subheader("Результати розв'язання задачі МСЕ (ЛР №4)")
    
    # Метрики перевірки
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Мін. значення u(x,y)", f"{np.min(U_sol):.5f}")
    m2.metric("Макс. значення u(x,y)", f"{np.max(U_sol):.5f}")
    m3.metric("Визначник det(A_mod)", f"{np.linalg.det(A_mod):.2e}")
    
    if u_exact is not None:
        abs_err = np.abs(U_sol - u_exact)
        max_err = np.max(abs_err)
        l2_err = np.linalg.norm(abs_err) / np.linalg.norm(u_exact)
        m4.metric("Макс. абсолютна похибка", f"{max_err:.2e}")
        st.success(f"Верифікація з аналітичним розв'язком $u(x,y) = -\\frac{{x^2}}{{20}} - \\frac{{y^2}}{{20}} + 1$: максимальна абсолютна похибка = **{max_err:.6f}**, відносна $L_2$-похибка = **{l2_err:.4%}**.")
    else:
        m4.metric("Число обумовленості", f"{np.linalg.cond(A_mod):.1f}")

    # Візуалізація 2D та 3D
    col_vis1, col_vis2 = st.columns(2)
    with col_vis1:
        st.write("**2D Розподіл поля розв'язку $u(x, y)$ (Ізолінії)**")
        fig2d, ax2d = plt.subplots(figsize=(6, 5))
        tcf = ax2d.tricontourf(nodes[:,0], nodes[:,1], elements, U_sol, levels=20, cmap='viridis')
        ax2d.tricontour(nodes[:,0], nodes[:,1], elements, U_sol, levels=10, colors='k', linewidths=0.4, alpha=0.5)
        ax2d.triplot(nodes[:,0], nodes[:,1], elements, 'w-', lw=0.3, alpha=0.4)
        fig2d.colorbar(tcf, ax=ax2d, label='u(x, y)')
        ax2d.set_aspect('equal')
        ax2d.set_xlabel('x')
        ax2d.set_ylabel('y')
        st.pyplot(fig2d)

    with col_vis2:
        st.write("**3D Поверхня розв'язку $u(x, y)$**")
        fig3d = plt.figure(figsize=(6, 5))
        ax3d = fig3d.add_subplot(111, projection='3d')
        surf = ax3d.plot_trisurf(nodes[:,0], nodes[:,1], U_sol, triangles=elements, cmap='viridis', edgecolor='k', linewidth=0.2, alpha=0.9)
        fig3d.colorbar(surf, ax=ax3d, shrink=0.6, label='u(x, y)')
        ax3d.set_xlabel('x')
        ax3d.set_ylabel('y')
        ax3d.set_zlabel('u')
        ax3d.view_init(elev=28, azim=-45)
        st.pyplot(fig3d)

    # Таблиця вузлових значень та порівняння з аналітичним розв'язком
    st.write("**Таблиця знайденого розв'язку у вузлах сітки**")
    b_map = {0: "Внутрішній", 1: "Діріхле (Г1)", 2: "Неймана (Г2)", 3: "Робіна (Г3)"}
    res_df = pd.DataFrame({
        "Вузол": range(len(nodes)),
        "X": np.round(nodes[:, 0], 4),
        "Y": np.round(nodes[:, 1], 4),
        "Тип вузла": [b_map[b] for b in boundaries],
        "МСЕ розв'язок (U_fem)": np.round(U_sol, 6)
    })
    if u_exact is not None:
        res_df["Аналітичний (U_exact)"] = np.round(u_exact, 6)
        res_df["Абс. похибка |Δu|"] = np.round(np.abs(U_sol - u_exact), 6)
        
    st.dataframe(res_df, use_container_width=True, height=280)

    with st.expander("Переглянути модифіковану матрицю A_mod та вектор B_mod після накладання граничних умов"):
        c_m1, c_m2 = st.columns([2, 1])
        c_m1.write("**Модифікована матриця $A_{mod}$**")
        c_m1.dataframe(pd.DataFrame(A_mod), use_container_width=True)
        c_m2.write("**Модифікований вектор $B_{mod}$**")
        c_m2.dataframe(pd.DataFrame(B_mod, columns=["B_mod"]), use_container_width=True)
