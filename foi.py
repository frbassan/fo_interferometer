# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate, correlation_lags

# ==========================================
# 1. PARÂMETROS FÍSICOS E DE SIMULAÇÃO
# ==========================================
c = 3.0e8          # Velocidade da luz no vácuo (m/s)
n = 1.468          # Índice de refração da fibra óptica de sílica
Fs = 10e6          # Taxa de amostragem: 10 MS/s
dt = 1.0 / Fs      # Intervalo de tempo entre amostras (0.1 us)

duracao = 0.05     # Duração do sinal simulado (s)
t = np.arange(0, duracao, dt)

# Características do laço e da bobina de atraso (TDF)
L_total = 10e3     # Comprimento total do laço (20 km)
L0 = 2e3           # Comprimento da bobina de atraso TDF (2 km)
tau0 = (n * L0) / c# Atraso fixo introduzido pelo TDF (s)

# Posição real da perturbação (vibração)
Lx_real = 5e3      # Perturbação a 5 km
tau_x = (n * Lx_real) / c

print(f"Atraso fixo TDF (tau0): {tau0*1e6:.2f} us")
print(f"Atraso da perturbação (tau_x): {tau_x*1e6:.2f} us")
print(f"Posição real da perturbação: {Lx_real/1e3} km")

# ==========================================
# 2. SIMULAÇÃO DA PERTURBAÇÃO (VIBRAÇÃO)
# ==========================================
f_vib = 1000.0
perturbacao = np.zeros_like(t)
inicio_evento = int(0.01 / dt)
fim_evento = int(0.02 / dt)
perturbacao[inicio_evento:fim_evento] = 50.0 * np.sin(2 * np.pi * f_vib * t[inicio_evento:fim_evento])

# ==========================================
# 3. DEMODULAÇÃO DE FASE (Equações 5 e 6 do artigo)
# ==========================================
def obter_sinal_atrasado(sinal, tempo_atraso, delta_t):
    indice_atraso = int(round(tempo_atraso / delta_t))
    sinal_atrasado = np.zeros_like(sinal)
    if indice_atraso < len(sinal) and indice_atraso >= 0:
        sinal_atrasado[indice_atraso:] = sinal[:-indice_atraso] if indice_atraso > 0 else sinal
    return sinal_atrasado

# Fase no Interferômetro de Sagnac - SI (Equação 6)
phi_si = obter_sinal_atrasado(perturbacao, 2*tau_x + tau0, dt) - perturbacao

# Fase no Interferômetro de Michelson - MI (Equação 5)
phi_mi = obter_sinal_atrasado(perturbacao, 2*tau_x, dt) + perturbacao

# ==========================================
# 4. PROCESSAMENTO DE SINAL (Adição e Subtração)
# ==========================================
phi_mi_atrasado = obter_sinal_atrasado(phi_mi, tau0, dt)

phi1 = phi_mi + phi_si
phi2 = phi_mi_atrasado - phi_si

# ==========================================
# 5. CORRELAÇÃO CRUZADA E LOCALIZAÇÃO
# ==========================================
correlacao = correlate(phi1, phi2, mode='full')
lags = correlation_lags(len(phi1), len(phi2), mode='full')

# Encontrar o atraso correspondente ao pico máximo da correlação
indice_pico = np.argmax(correlacao)
atraso_estimado_amostras = lags[indice_pico]
atraso_estimado_s = atraso_estimado_amostras * dt

tau_x_estimado = np.abs(atraso_estimado_s) / 2.0
Lx_estimado = (c * tau_x_estimado) / n

print(f"Posição estimada da perturbação: {Lx_estimado/1e3:.2f} km")
print(f"Erro de localização: {np.abs(Lx_real - Lx_estimado):.2f} metros")

# ==========================================
# 6. PLOTAGEM DE TODOS OS GRÁFICOS EM UMA FIGURA
# ==========================================
fig, axs = plt.subplots(5, 1, figsize=(11, 14))

# Painel 1: Didático do Enlace
enlace_x = np.linspace(0, L_total, 1000)
enlace_y = np.zeros_like(enlace_x)
axs[0].plot(enlace_x / 1e3, enlace_y, color='gray', lw=4, label='Enlace de Fibra')
# Marcação do TDF
axs[0].axvspan(0, L0 / 1e3, color='orange', alpha=0.3, label=f'Bobina de Atraso TDF (0 a {L0/1e3:.0f} km)')
axs[0].scatter([0, L_total / 1e3], [0, 0], color='black', zorder=5, label='Início / Fim do Enlace')
axs[0].scatter([Lx_real / 1e3], [0], color='red', marker='X', s=100, zorder=6, label=f'Perturbação (Event @ {Lx_real/1e3:.1f} km)')
axs[0].set_title("1. Esquema Didático do Enlace Óptico")
axs[0].set_xlabel("Distância do Enlace (km)")
axs[0].set_yticks([])
axs[0].grid(True)
axs[0].legend(loc='upper right', fontsize=9)

# Painel 2: Sinal de perturbação com Frequência
axs[1].plot(t, perturbacao, color='black', label=f'Sinal de perturbação (Freq: {f_vib:.0f} Hz)')
axs[1].set_title(f"2. Perturbação Mecânica no Cabo (Ocorre a {Lx_real/1e3:.1f} km)")
axs[1].set_xlabel("Tempo (s)")
axs[1].set_ylabel("Amplitude (u.a.)")
axs[1].grid(True)
axs[1].legend()

# Painel 3: Demodulação de fase SI e MI
axs[2].plot(t, phi_mi, color='blue', label=r'$\Delta\varphi_{MI}(t)$ - Michelson')
axs[2].plot(t, phi_si, color='red', linestyle='-.', label=r'$\Delta\varphi_{SI}(t)$ - Sagnac')
axs[2].set_title("3. Demodulação de Fase: Michelson vs. Sagnac")
axs[2].set_xlabel("Tempo (s)")
axs[2].set_ylabel("Amplitude (u.a.)")
axs[2].set_xlim(0.01, 0.04)  # Zoom na região do evento
axs[2].grid(True)
axs[2].legend(loc='upper right')

# Painel 4: Sinais de fase sobrepostos
axs[3].plot(t, phi1, color='blue', label=r'$\phi_1(t)$')
axs[3].plot(t, phi2, color='red', linestyle='--', label=r'$\phi_2(t)$')
axs[3].set_title(r"4. Sinais Superpostos $\phi_1$ e $\phi_2$ com Atraso Fixo")
axs[3].set_xlabel("Tempo (s)")
axs[3].set_ylabel("Amplitude (u.a.)")
axs[3].set_xlim(0.01, 0.04)
axs[3].grid(True)
axs[3].legend()

# Painel 5: Correlação cruzada
tempo_lags = lags * dt
axs[4].plot(tempo_lags, correlacao, color='purple')
axs[4].axvline(
    atraso_estimado_s, 
    color='green', 
    linestyle=':', 
    label=f'Pico: {atraso_estimado_s*1e6:.1f} us (Local: {Lx_estimado/1e3:.2f} km)'
)
axs[4].set_title(r"5. Correlação Cruzada entre $\phi_1$ e $\phi_2$")
axs[4].set_xlabel("Atraso de tempo (s)")
axs[4].set_ylabel("Valor de correlação")
axs[4].set_xlim(-0.001, 0.001)
axs[4].grid(True)
axs[4].legend(fontsize=10)

plt.tight_layout()
plt.show()
plt.savefig("FOI_simulacao_completa.png", dpi=1000)