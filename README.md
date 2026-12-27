# ARSAC-Robot2Env

Tài liệu này mô tả đầy đủ các công thức vật lý, động lực học, quỹ đạo, hàm thưởng và luồng hoạt động của SAC trong dự án robot phẳng hai khớp 2R.

Các công thức dưới đây được trích ra từ implementation trong `SAC/robot_2r_env.py`, `SAC/train_residual_sac.py` và `SAC/verify_lemniscate.py`.

## 1. Mục tiêu hệ thống

Dự án điều khiển hai khớp của robot phẳng 2R sao cho cặp góc khớp thực:

\[
q=[q_1,q_2]^T
\]

bám theo góc tham chiếu:

\[
q_\mathrm{ref}=[q_{1,\mathrm{ref}},q_{2,\mathrm{ref}}]^T
\]

trong khi hạn chế vận tốc, mô-men động cơ, thay đổi mô-men đột ngột và sai lệch vận tốc/gia tốc.

Quỹ đạo đầu cuối là lemniscate Descartes trong mặt phẳng XY. Quỹ đạo này được chuyển sang góc khớp bằng động học nghịch rồi truyền cho môi trường Gymnasium.

---

## 2. Thông số mô hình

Các thông số danh định được định nghĩa trong `robot_2r_env.py`.

| Nhóm | Ký hiệu | Giá trị danh định | Vai trò |
|---|---|---:|---|
| Khối lượng | \(m_1,m_2\) | `0.1362`, `0.082` kg | Khối lượng liên kết 1 và 2 |
| Khối lượng motor khớp 2 | \(m_{m2}\) | `0.105` kg | Thành phần quán tính của motor khớp 2 |
| Chiều dài liên kết | \(l_1,l_2\) | `0.20`, `0.15` m | Tọa độ động học và động lực học |
| Kích thước ngang | \(b_1,b_2\) | `0.04`, `0.03` m | Dùng tính mô-men quán tính khối |
| Ma sát nhớt | \(f_{v1},f_{v2}\) | Tính theo \(1.204 s_1,1.204 s_2\) | Tạo lực cản phụ thuộc vận tốc |
| Hệ số cản khí | \(C_{d1},C_{d2}\) | `1.15` | Tính lực cản khí động học |
| Trọng lực | \(g\) | `9.81 m/s²` | Tạo mô-men trọng lực |
| Mật độ không khí | \(\rho\) | `1.204 kg/m³` | Tính lực cản khí |

Khối lượng tham chiếu ở đầu cuối mặc định \(m_L=0\), do đó mô-men quán tính tải \(I_L=0\).

Khoảng cách đến tâm khối mỗi liên kết:

\[
l_{c1}=\frac{l_1}{2}, \qquad l_{c2}=\frac{l_2}{2}
\]

Mô-men quán tính của mỗi liên kết được xấp xỉ bằng thanh chữ nhật:

\[
I_1=\frac{m_1(l_1^2+b_1^2)}{12}
\]

\[
I_2=\frac{m_2(l_2^2+b_2^2)}{12}
\]

---

## 3. Quỹ đạo lemniscate Descartes

Bước mô phỏng là \(T_s=0.1\) s, thời gian một episode là 20 s, nên mỗi episode tối đa có 200 bước.

Pha quỹ đạo:

\[
\phi(t)=\omega t,\qquad \omega=\frac{2\pi}{T}
\]

Ở đây \(T=20\) s.

Tham số hình học sau khi đổi từ centimet sang mét:

\[
a=0.13\text{ m},\qquad b=0.06\text{ m},\qquad y_c=0.23\text{ m}
\]

Vị trí tham chiếu:

\[
x(t)=a\sin(\phi)
\]

\[
y(t)=y_c+b\sin(2\phi)
\]

Vai trò: tạo quỹ đạo lemniscate có dạng hình số tám trong không gian Descartes.

Vận tốc tham chiếu:

\[
\dot{x}(t)=a\omega\cos(\phi)
\]

\[
\dot{y}(t)=2b\omega\cos(2\phi)
\]

Gia tốc tham chiếu:

\[
\ddot{x}(t)=-a\omega^2\sin(\phi)
\]

\[
\ddot{y}(t)=-4b\omega^2\sin(2\phi)
\]

Các công thức đạo hàm này là tham chiếu vận tốc/gia tốc để đánh giá sai lệch của robot.

---

## 4. Động học nghịch robot 2R

Robot có hai liên kết liên tiếp. Tiến thêm động học thuận:

\[
x=l_1\cos(q_1)+l_2\cos(q_1+q_2)
\]

\[
y=l_1\sin(q_1)+l_2\sin(q_1+q_2)
\]

Đây là công thức kiểm tra quỹ đạo bằng động học thuận trong `verify_lemniscate.py`.

Động học nghịch dùng công thức:

\[
\cos(q_2)=
\frac{x^2+y^2-l_1^2-l_2^2}
{2l_1l_2}
\]

Sau đó:

\[
q_2=\operatorname{elbow}\cdot\cos^{-1}(\cos q_2)
\]

\[
q_1=\operatorname{atan2}(y,x)
-\operatorname{atan2}
\left(
l_2\sin(q_2),
l_1+l_2\cos(q_2)
\right)
\]

Dự án chọn nhánh `elbow="up"` để giữ nhất quán về cấu hình khớp.

---

## 5. Ma trận Jacobian và tham chiếu vận tốc/gia tốc khớp

Quan hệ giữa vận tốc Descartes và vận tốc khớp là:

\[
\dot p=
\begin{bmatrix}\dot x\\ \dot y\end{bmatrix}
=J(q)\dot q
\]

Mã nguồn dùng:

\[
J=
\begin{bmatrix}
-l_1\sin q_1-l_2\sin(q_1+q_2)
&
-l_2\sin(q_1+q_2)
\\
l_1\cos q_1+l_2\cos(q_1+q_2)
&
l_2\cos(q_1+q_2)
\end{bmatrix}
\]

Vận tốc góc tham chiếu:

\[
\dot q_\mathrm{ref}=J^{-1}\dot p_\mathrm{ref}
\]

Gia tốc Descartes:

\[
\ddot p=\dot J\dot q_\mathrm{ref}+J\ddot q_\mathrm{ref}
\]

suy ra:

\[
\ddot q_\mathrm{ref}
=J^{-1}
\left(
\ddot p-\dot J\dot q_\mathrm{ref}
\right)
\]

Vai trò của bộ ba \((q_\mathrm{ref},\dot q_\mathrm{ref},\ddot q_\mathrm{ref})\): tạo trạng thái tham chiếu đầy đủ cho môi trường và hàm thưởng.

---

## 6. Động lực học robot

### 6.1. Phương trình động lực học tổng quát

Mô hình robot tuân theo phương trình:

\[
M(q)\ddot q+C(q,\dot q)\dot q+G(q)+F(\dot q)=\tau
\]

Trong đó:

- \(M(q)\): ma trận quán tính.
- \(C(q,\dot q)\): ma trận Coriolis và lực ly tâm.
- \(G(q)\): mô-men trọng lực.
- \(F(\dot q)\): ma sát nhớt và lực cản khí.
- \(\tau=[\tau_1,\tau_2]^T\): mô-men động cơ sau bộ lọc.
- \(\ddot q=[\ddot q_1,\ddot q_2]^T\): gia tốc khớp cần tính.

Gia tốc khớp được giải:

\[
\ddot q=M(q)^{-1}
\left[
\tau-C(q,\dot q)\dot q-G(q)-F(\dot q)
\right]
\]

### 6.2. Ma trận quán tính

Ký hiệu:

\[
c_2=\cos(q_2),\qquad s_2=\sin(q_2)
\]

Các phần tử ma trận quán tính:

\[
M_{11}
=I_1+I_2+I_L+m_1l_{c1}^2
+m_2(l_1^2+l_{c2}^2+2l_1l_{c2}c_2)
+m_{m2}l_1^2
\]

\[
M_{12}=I_2+I_L+m_2(l_{c2}^2+l_1l_{c2}c_2)
\]

\[
M_{22}=I_2+I_L+m_2l_{c2}^2
\]

Ma trận cuối:

\[
M(q)=
\begin{bmatrix}
M_{11} & M_{12}\\
M_{12} & M_{22}
\end{bmatrix}
\]

Vai trò: mô tả độ trễ và liên kết quán tính giữa hai khớp.

### 6.3. Ma trận Coriolis và ly tâm

Đặt:

\[
h_c=m_2l_1l_{c2}+m_Ll_1l_2
\]

Trong mã nguồn:

\[
C=
\begin{bmatrix}
-h_c\dot q_2s_2 & -h_c(\dot q_1+\dot q_2)s_2\\
h_c\dot q_1s_2 & 0
\end{bmatrix}
\]

Vai trò: mô tả lực tương tác phụ thuộc vị trí và vận tốc các khớp.

### 6.4. Véctơ trọng lực

\[
G_1=
g\left[
(m_1l_{c1}+m_2l_1+m_{m2}l_1+m_Ll_1)\cos(q_1)
+(m_2l_{c2}+m_Ll_2)\cos(q_1+q_2)
\right]
\]

\[
G_2=g(m_2l_{c2}+m_Ll_2)\cos(q_1+q_2)
\]

\[
G=
\begin{bmatrix}
g\left((m_1l_{c1}+m_2l_1+m_{m2}l_1+m_Ll_1)\cos q_1
+(m_2l_{c2}+m_Ll_2)\cos(q_1+q_2)\right)
\\
g(m_2l_{c2}+m_Ll_2)\cos(q_1+q_2)
\end{bmatrix}
\]

Vai trò: mô-tả mô-men cần có để chống trọng lực.

### 6.5. Ma sát và lực cản khí

Ma sát nhớt:

\[
F_{\mathrm{vis},i}=f_{vi}\dot q_i
\]

Diện tích cản khí giả định:

\[
A_i=l_i\,0.05
\]

Lực cản khí bậc hai:

\[
F_{\mathrm{drag},i}
=\frac12\rho C_{di}A_i
\left(\frac{l_i^3}{3}\right)
\dot q_i|\dot q_i|
\]

Tổng lực cản:

\[
F_i=f_{vi}\dot q_i+
\frac12\rho C_{di}A_i
\left(\frac{l_i^3}{3}\right)
\dot q_i|\dot q_i|
\]

Vai trò: mô phỏng ma sát liên kết và lực cản không khí, làm mô hình thực tế hơn.

---

## 7. Tích phân trạng thái

Sau mỗi bước \(T_s=0.1\) s, môi trường dùng tích phân Euler:

\[
\dot q_{k+1}=\dot q_k+\ddot q_kT_s
\]

\[
q_{k+1}=q_k+\dot q_{k+1}T_s
\]

Không có tích phân gia tốc về phía trước một lần nữa tại dòng này; \(\dot q_{k+1}\) vừa tính được được dùng để cập nhật góc.

Hành vi này có thể làm mô phỏng trở thành semi-implicit Euler, trong đó trạng thái góc được cập nhật bằng vận tốc mới.

---

## 8. Bộ lọc mô-men động cơ

Giới hạn mô-men của từng khớp:

\[
\tau_{\max}=[0.7845,\ 0.49]^T\text{ N·m}
\]

SAC sinh hành động chuẩn hóa:

\[
a=[a_1,a_2]^T,\qquad -1\leq a_i\leq1
\]

Mô-men yêu cầu:

\[
\tau_{\mathrm{command},i}=a_i\tau_{\max,i}
\]

Bộ lọc thông thấp bậc nhất:

\[
\tau_k=
\tau_{k-1}
+\alpha(\tau_{\mathrm{command},k}-\tau_{k-1})
\]

Hệ số \(\alpha\) của dự án được tính theo công thức:

\[
\alpha=
1-(1-\alpha_\mathrm{ref})^{T_s/T_\mathrm{ref}}
\]

với:

\[
\alpha_\mathrm{ref}=0.2,\qquad
T_s=0.1,\qquad
T_\mathrm{ref}=0.01
\]

Do đó:

\[
\alpha=1-(0.8)^{10}\approx0.8926258176
\]

Sau lọc, mô-men vẫn được clip:

\[
\tau_i=\operatorname{clip}(\tau_i,-\tau_{\max,i},\tau_{\max,i})
\]

`tau_command` là mô-men yêu cầu từ SAC, còn `tau` là mô-men thực tế đã lọc và được dùng để tính động lực học cũng như hàm thưởng.

---

## 9. Sai lệch dùng trong hàm thưởng

Sai lệch góc:

\[
e_q=q-q_\mathrm{ref}
\]

Sai lệch vận tốc:

\[
e_{\dot q}=\dot q-\dot q_\mathrm{ref}
\]

Sai lệch gia tốc:

\[
e_{\ddot q}=\ddot q-\ddot q_\mathrm{ref}
\]

Môi trường quan sát có 14 số:

\[
o=
\left[
q^T,\dot q^T,\ddot q^T,
e_q^T,e_{\dot q}^T,e_{\ddot q}^T,
\left(\frac{\tau}{\tau_{\max}}\right)^T
\right]
\]

Đây là đầu vào 14 chiều của SAC sau bước chuẩn hóa quan sát bằng `VecNormalize`.

Mỗi quan sát cũng có thể bị thêm nhiễu Gaussian:

\[
q_\mathrm{m}=q+\mathcal N(0,\sigma_q^2),
\quad
\sigma_q=0.001
\]

\[
\dot q_\mathrm{m}=\dot q+\mathcal N(0,\sigma_{\dot q}^2),
\quad
\sigma_{\dot q}=0.001
\]

\[
\ddot q_\mathrm{m}=\ddot q+\mathcal N(0,0)
\]

---

## 10. Hàm thưởng

Hàm thưởng có hai cấu hình:

- `legacy`: cấu hình mặc định cũ.
- `corrected_v1`: cấu hình đang được huấn luyện trong `train_residual_sac.py`.

### 10.1. Chi phí sai lệch vị trí

\[
J_q=
w_q\sum_i
\left(
\frac{e_{q,i}}{s_{q,i}}
\right)^2
\]

Cấu hình `corrected_v1`:

\[
s_q=[0.25,\ 0.25],\qquad w_q=3
\]

Vai trò: phạt sai lệch góc khớp.

### 10.2. Chi phí sai lệch vận tốc

\[
J_{\dot q}=w_{\dot q}
\sum_i
\left(
\frac{e_{\dot q,i}}{|\dot q_{\max,i}|}
\right)^2
\]

Cấu hình `corrected_v1`:

\[
w_{\dot q}=2,\qquad
\dot q_{\max}=[3.6652,\ 2.618]\text{ rad/s}
\]

Vai trò: phạt sai lệch vận tốc so với quỹ đạo tham chiếu.

### 10.3. Chi phí sai lệch gia tốc

\[
J_{\ddot q}=w_{\ddot q}
\sum_i
\left(
\frac{e_{\ddot q,i}}{s_{\ddot q,i}}
\right)^2
\]

Cấu hình `corrected_v1`:

\[
s_{\ddot q}=[200,\ 400],\qquad w_{\ddot q}=0.1
\]

Vai trò: phạt sai lệch gia tốc mà không làm gia tốc chi phối quá mức.

### 10.4. Chi phí mô-men

\[
J_\tau=w_\tau
\sum_i
\left(
\frac{\tau_i}{\tau_{\max,i}}
\right)^2
\]

Cấu hình `corrected_v1`:

\[
w_\tau=0.001
\]

Vai trò: khuyến khích sử dụng mô-men thấp.

### 10.5. Chi phí độ mượt mô-men

\[
\Delta\tau_k=\tau_k-\tau_{k-1}
\]

\[
J_{\Delta\tau}
=w_{\Delta\tau}
\sum_i
\left(
\frac{\Delta\tau_{k,i}}{\tau_{\max,i}}
\right)^2
\]

Cấu hình `corrected_v1`:

\[
w_{\Delta\tau}=0.05
\]

Vai trò: phạt thay đổi mô-men giữa hai bước để giảm rung, giật và mô-men không mượt.

### 10.6. Chi phí vận tốc gần giới hạn

\[
v_i=\frac{|\dot q_i|}{|\dot q_{\max,i}|}
\]

\[
v_{\mathrm{margin},i}
=\max(v_i-f_v,0)
\]

\[
J_{v}
=w_v
\sum_i v_{\mathrm{margin},i}^2
\]

Cấu hình `corrected_v1`:

\[
f_v=0.6,\qquad w_v=5
\]

Vai trò: phạt trước khi vận tốc thực vượt ngưỡng vận tốc cho phép.

### 10.7. Tổng chi phí và phần thưởng

\[
J_\mathrm{total}
=J_q+J_{\dot q}+J_{\ddot q}
+J_\tau+J_{\Delta\tau}+J_v
\]

Ở cấu hình `corrected_v1`:

\[
b=0.2,\qquad
r_\mathrm{scale}=0.1
\]

\[
R=r_\mathrm{scale}(b-J_\mathrm{total})
\]

Khi vi phạm giới hạn vị trí hoặc vận tốc:

\[
R\leftarrow
R-r_\mathrm{scale}p_\mathrm{terminal}
\]

với:

\[
r_\mathrm{scale}=0.1,\qquad p_\mathrm{terminal}=40
\]

nên mức phạt terminal là \(0.1\times40=4.0\) đơn vị phần thưởng.

Vai trò tổng thể: reward càng cao khi robot bám tốt, vận tốc không nguy hiểm, gia tốc không lệch nhiều, mô-men nhỏ và mô-men biến đổi từ từ.

---

## 11. Điều kiện kết thúc episode

Episode kết thúc sớm khi:

\[
q_{k+1}<q_{\min}
\quad\text{hoặc}\quad
q_{k+1}>q_{\max}
\]

hoặc:

\[
|\dot q_{k+1}|>\dot q_{\max}
\]

Giới hạn góc:

\[
q_{\min}=[0,-\pi],\qquad q_{\max}=[\pi,\pi]
\]

Nếu không vi phạm và đủ 200 bước, episode được đánh dấu là truncated.

---

## 12. Luồng hoạt động tổng thể

```mermaid
flowchart TD
    A[Môi trường reset] --> B[Tạo quỹ đạo lemniscate]
    B --> C[Tính q_ref, dq_ref, ddq_ref]
    C --> D[Tạo quan sát 14 chiều]
    D --> E[VecNormalize chuẩn hóa quan sát]
    E --> F[SAC actor sinh 2 hành động chuẩn hóa]
    F --> G[action trong khoảng -1 đến 1]
    G --> H[Nhân action với giới hạn mô-men]
    H --> I[Bộ lọc low-pass mô-men]
    I --> J[Clip mô-men trong giới hạn]
    J --> K[Tính M, C, G, F]
    K --> L[Giải M ddq = tau - C dq - G - F]
    L --> M[Cập nhật dq và q bằng Euler]
    M --> N[Tính tham chiếu mới tại thời điểm kế tiếp]
    N --> O[Tính e_q, e_dq, e_ddq]
    O --> P[Tính các thành phần chi phí và reward]
    P --> Q{Vi phạm giới hạn?}
    Q -->|Có| R[Terminated và phạt terminal]
    Q -->|Không| S[Trả observation, reward, done, info]
    R --> S
    S --> T{Hết 200 bước?}
    T -->|Chưa| D
    T -->|Rồi| U[Episode completed]
    U --> A
```

---

## 13. Vai trò của SAC trong robot

### 13.1. SAC sinh chỉ số gì

Trong cấu hình huấn luyện hiện tại, SAC không sinh trực tiếp mô-men vật lý. Policy sinh hai hành động liên tục:

\[
a_1\in[-1,1],\qquad a_2\in[-1,1]
\]

Mỗi chỉ số tương ứng với:

- \(a_1\): mức điều khiển chuẩn hóa của khớp 1.
- \(a_2\): mức điều khiển chuẩn hóa của khớp 2.

Chúng được ánh xạ thành mô-men yêu cầu:

\[
\tau_{\mathrm{command},1}=a_1(0.7845)
\]

\[
\tau_{\mathrm{command},2}=a_2(0.49)
\]

Sau đó mô-men được lọc và giới hạn trước khi tác động vào robot.

### 13.2. SAC tác động đến robot như thế nào

Luồng tác động:

\[
\text{trạng thái robot}
\rightarrow
\text{quan sát 14 chiều}
\rightarrow
\text{SAC Actor}
\rightarrow
[a_1,a_2]
\rightarrow
\text{mô-men yêu cầu}
\rightarrow
\text{lọc mô-men}
\rightarrow
\text{động lực học robot}
\rightarrow
\text{góc và vận tốc mới}
\]

SAC không trực tiếp thay đổi \(q,\dot q,M,C,G,F\). Nó chỉ chọn mức mô-men cho hai khớp thông qua hai action.

### 13.3. Quan sát quyết định action

Quan sát gồm:

1. \(q_1,q_2\): góc thực.
2. \(\dot q_1,\dot q_2\): vận tốc thực.
3. \(\ddot q_1,\ddot q_2\): gia tốc thực.
4. \(e_{q1},e_{q2}\): sai lệch vị trí.
5. \(e_{\dot q1},e_{\dot q2}\): sai lệch vận tốc.
6. \(e_{\ddot q1},e_{\ddot q2}\): sai lệch gia tốc.
7. Hai giá trị mô-men áp dụng đã chuẩn hóa.

SAC học cách chọn action để giảm các sai lệch này và tối đa hóa phần thưởng.

### 13.4. SAC tối ưu mục tiêu nào

SAC tối đa hóa mục tiêu entropy:

\[
J(\pi)=
\mathbb E_{\tau\sim\pi}
\left[
\sum_t
\left(
r(s_t,a_t)+
\alpha_\mathrm{SAC}\mathcal H(\pi(\cdot|s_t))
\right)
\right]
\]

Trong đó:

- \(r(s_t,a_t)\) là reward của môi trường.
- \(\mathcal H(\pi(\cdot|s_t))\) là entropy của policy.
- `ent_coef="auto"` cho phép Stable-Baselines3/SAC tự điều chỉnh entropy coefficient.

Vai trò entropy: khuyến khích policy thử nhiều action hợp lệ thay vì nhanh chóng bám vào một hành vi kém linh hoạt.

SAC trong dự án sử dụng:

- Replay buffer: `1,000,000`.
- Batch size: `256`.
- Learning starts: `10,000` bước.
- Actor và critic mạng: `[256,256]`.
- Discount factor \(\gamma=0.99\).
- Soft update coefficient \(\tau_\mathrm{SAC}=0.005\).
- Learning rate: `3e-3`.
- Seed: `42`.
- Bước huấn luyện: `100×200=20,000` timestep.

---

## 14. Wrapper SAC–PD residual

Dự án cũng có `PDResidualActionWrapper`, nhưng `train_residual_sac.py` hiện tại huấn luyện trực tiếp `Robot2REnv` và chưa áp dụng wrapper này.

Khi sử dụng wrapper, bộ điều khiển PD cơ sở tính mô-men:

\[
\tau_\mathrm{PD}
=M(q_\mathrm{ref})\ddot q_\mathrm{ref}
+C(q_\mathrm{ref},\dot q_\mathrm{ref})\dot q_\mathrm{ref}
+G(q_\mathrm{ref})
+F(\dot q_\mathrm{ref})
+k_p(q_\mathrm{ref}-q)
+k_d(\dot q_\mathrm{ref}-\dot q)
\]

Sau đó thêm thành phần dư SAC:

\[
a_\mathrm{combined}
=a_\mathrm{PD}+r_\mathrm{scale}\,a_\mathrm{SAC}
\]

mặc định:

\[
k_p=1.0,\qquad k_d=0,\qquad r_\mathrm{scale}=0.2
\]

Hành động đầu ra sau đó được clip vào \([-1,1]\) rồi đưa vào môi trường.

Ý nghĩa: `a_SAC` không điều khiển toàn bộ mô-men trong chế độ này mà chỉ sửa một mô-men nền PD có tính an toàn và ổn định.

---

## 15. Quy trình huấn luyện và đánh giá

```mermaid
sequenceDiagram
    participant Env as Gym Environment
    participant SAC as SAC Policy
    participant RB as Replay Buffer
    participant CB as Training Callback
    participant Eval as Validation/Test

    SAC->>Env: reset
    loop Mỗi bước
        Env-->>SAC: Quan sát 14 chiều
        SAC->>Env: action [a1, a2]
        Env->>Env: lọc mô-men
        Env->>Env: tính động lực học
        Env-->>SAC: reward, next observation, done, info
        SAC->>RB: lưu transition
        SAC->>SAC: lấy batch và cập nhật actor/critics
    end
    CB->>CB: ghi log episode và checkpoint
    CB->>Eval: kiểm định định kỳ mô hình nominal
    Eval-->>CB: mean return và RMSE
    CB->>CB: lưu best_model nếu validation return cao nhất
```

Sau huấn luyện:

1. Lưu mô hình cuối.
2. Lưu thống kê chuẩn hóa quan sát.
3. Chọn mô hình có mean validation return tốt nhất.
4. Tải checkpoint tốt nhất.
5. Chạy đánh giá full Validation.
6. Chạy đánh giá Test chỉ sau bước chọn mô hình.

Validation và Test không được thêm vào replay buffer.

---

## 16. Các giới hạn vật lý quan trọng

- Giới hạn góc khớp:

\[
q_1\in[0,\pi],\qquad q_2\in[-\pi,\pi]
\]

- Giới hạn vận tốc:

\[
|\dot q_1|\leq3.6652,\qquad
|\dot q_2|\leq2.618
\]

- Giới hạn mô-men:

\[
|\tau_1|\leq0.7845,\qquad
|\tau_2|\leq0.49
\]

- Không gian lemniscate được kiểm tra:

\[
r>5\text{ cm},\qquad r\leq32\text{ cm},\qquad y>5\text{ cm}
\]

---

## 17. Kiểm tra quỹ đạo

`verify_lemniscate.py` lấy 20,001 mẫu trong chu kỳ 20 s và kiểm tra:

- Tất cả điểm \(y>5\) cm.
- Tất cả điểm nằm ngoài bán kính 5 cm.
- Tất cả điểm không vượt bán kính 32 cm.
- Góc \(q_1,q_2\) nằm trong giới hạn khớp.
- Vận tốc khớp nằm trong giới hạn.
- Quỹ đạo dùng một nhánh động học nghịch duy nhất.
- Không có bước nhảy khớp lớn.
- Động học thuận tính lại đúng tọa độ Descartes.
- Sai số đóng chu kỳ cận bằng 0.
- Không có giá trị \(q,\dot q,\ddot q\) vô hạn.

Các kết quả được lưu tại:

```text
SAC/results/trajectory_verification/verification_summary.json
SAC/results/trajectory_verification/lemniscate_trajectory_verification.png
```

---

## 18. Chạy dự án

Chạy huấn luyện:

```bash
cd SAC
python train_residual_sac.py
```

Kiểm tra quỹ đạo:

```bash
cd SAC
python verify_lemniscate.py
```

Kết quả huấn luyện mặc định được lưu dưới:

```text
SAC/results/CORRECTED_SAC/run_<YYYYMMDD_HHMMSS>/
```
