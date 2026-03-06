import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import time

# --- PAGE CONFIG ---
st.set_page_config(page_title="DeepSC Simulation", layout="wide")
st.title("DeepSC: End-to-End Semantic Architecture")
st.markdown("Live tensor-level visualization of Joint Semantic-Channel Coding based on the DeepSC block diagram.")

# --- MOCK DATA & PARAMS ---
demo_sentence = "It is an important step towards equal rights for all passengers."
demo_words = demo_sentence.replace('.', '').split()
L = len(demo_words) # Sequence Length
B = 1               # Batch Size
E = 128             # Embedding Dimension
V = 128             # Transformer Output Dimension
N = 8               # Physical Symbols per word (2N = 16 for I/Q)

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Network & Channel Controls")
snr_db = st.sidebar.slider("Channel SNR (dB)", -10, 20, 8, help="Signal-to-Noise Ratio")
channel_type = st.sidebar.radio("Channel Model", ["AWGN", "Rayleigh Fading"])
st.sidebar.markdown("---")
st.sidebar.header("Loss Hyperparameters")
lam = st.sidebar.slider("Lambda (λ) for MI", 0.0, 1.0, 0.5, 0.1, help="Weight of Mutual Information in total loss")

if st.sidebar.button("Execute Forward Pass"):
    
    # ==========================================
    # STEP 1: SEMANTIC ENCODER
    # ==========================================
    st.header("1. Semantic Encoder ($S_\\beta$)")
    st.markdown(f"**Input Sequence (S):** {demo_sentence}")
    st.markdown(f"**Tensor Flow:** $B \\times L$ $\\rightarrow$ Embedding ($B \\times L \\times E$) $\\rightarrow$ Transformer ($B \\times L \\times V$)")
    
    col1, col2, col3 = st.columns([1, 1, 1])
    
    # 1A. Self-Attention
    attn_matrix = np.zeros((L, L))
    for i in range(L):
        attn_matrix[i, i] = 1.0
        if i > 0: attn_matrix[i, i-1] = 0.3
        if i < L-1: attn_matrix[i, i+1] = 0.3
    try:
        attn_matrix[demo_words.index("important"), demo_words.index("step")] = 0.85
        attn_matrix[demo_words.index("equal"), demo_words.index("rights")] = 0.95
    except: pass

    with col1:
        st.subheader("Multi-Head Self-Attention")
        fig_attn = px.imshow(attn_matrix, x=demo_words, y=demo_words, color_continuous_scale="magma", title="Attention Weights")
        st.plotly_chart(fig_attn, use_container_width=True)

    # 1B. Dense Semantic Features
    M_features = np.random.normal(0, 1, (L, V))
    # Inject "semantic" patterns
    M_features[:, 10:20] += np.sin(np.linspace(0, 3, L))[:, None] * 2

    with col2:
        st.subheader(f"Semantic Features ($\mathbf{{M}}$)")
        st.write(f"Shape: `[{B}, {L}, {V}]`")
        fig_M = px.imshow(M_features, aspect="auto", color_continuous_scale="viridis", title="Continuous Semantic Topology")
        st.plotly_chart(fig_M, use_container_width=True)
        
    # 1C. Channel Encoding (Dense)
    X_features = np.random.normal(0, 1, (L, 2*N)) # B x L x 2N
    with col3:
        st.subheader(f"Channel Encoded ($\mathbf{{X}}$)")
        st.write(f"Shape: `[{B}, {L}, {2*N}]`")
        fig_X = px.imshow(X_features, aspect="auto", color_continuous_scale="cividis", title="Dense Physical Mapping")
        st.plotly_chart(fig_X, use_container_width=True)

    st.divider()

    # ==========================================
    # STEP 2: PHYSICAL CHANNEL & MI MODEL
    # ==========================================
    st.header("2. Physical Layer & Mutual Information Estimation")
    st.markdown(f"**Tensor Flow:** Reshape to $B \\times NL \\times 2$ $\\rightarrow$ Add {channel_type} Noise $\\rightarrow$ Evaluate MINE ($f_T$)")
    
    col_anim, col_mine = st.columns(2)
    
    # Channel Math
    X_I = X_features[:, :N].flatten()
    X_Q = X_features[:, N:].flatten()
    snr_linear = 10 ** (snr_db / 10)
    noise_std = np.sqrt(np.mean(X_I**2 + X_Q**2) / (2 * snr_linear))
    h_gain = np.random.rayleigh(1.0) if channel_type == "Rayleigh Fading" else 1.0

    with col_anim:
        st.subheader(f"Transmission over {channel_type}")
        plot_spot = st.empty()
        
        # Animate the noise scattering
        for frame in range(1, 11):
            curr_std = noise_std * (frame / 10.0)
            Y_I = (X_I * h_gain) + np.random.normal(0, curr_std, len(X_I))
            Y_Q = (X_Q * h_gain) + np.random.normal(0, curr_std, len(X_Q))
            
            fig_const = go.Figure()
            fig_const.add_trace(go.Scatter(x=X_I, y=X_Q, mode='markers', name='Transmitted ($\mathbf{X}$)', marker=dict(color='blue', size=8)))
            fig_const.add_trace(go.Scatter(x=Y_I, y=Y_Q, mode='markers', name='Received ($\mathbf{Y}$)', marker=dict(color='red', size=6, symbol='x')))
            fig_const.update_layout(xaxis=dict(range=[-4, 4]), yaxis=dict(range=[-4, 4]), 
                                    margin=dict(l=0, r=0, t=30, b=0), height=350)
            plot_spot.plotly_chart(fig_const, use_container_width=True)
            time.sleep(0.05)

    with col_mine:
        st.subheader("MINE Model (Algorithm 1 & 2)")
        st.write("Estimating Mutual Information using Donsker-Varadhan representation.")
        
        # Simulate MINE Score Calculation
        est_mi = max(0.1, 0.5 * np.log2(1 + snr_linear)) # Theoretical capacity limit
        epochs = np.arange(1, 50)
        joint_scores = est_mi * (1 - np.exp(-epochs/10)) + np.random.normal(0, 0.05, len(epochs))
        marginal_scores = np.random.normal(0, 0.05, len(epochs))
        
        fig_mine = go.Figure()
        fig_mine.add_trace(go.Scatter(x=epochs, y=joint_scores, mode='lines', name='Joint $P(X,Y)$', line=dict(color='green')))
        fig_mine.add_trace(go.Scatter(x=epochs, y=marginal_scores, mode='lines', name='Marginal $P(X)P(Y)$', line=dict(color='red')))
        fig_mine.add_trace(go.Scatter(x=epochs, y=joint_scores - np.log(np.exp(marginal_scores)), mode='lines', name='Estimated MI Bound', line=dict(color='blue', dash='dash')))
        fig_mine.update_layout(xaxis_title="Training Epoch", yaxis_title="Network Output", height=350, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig_mine, use_container_width=True)

    st.divider()

    # ==========================================
    # STEP 3: DECODER & LOSS CALCULATION
    # ==========================================
    st.header("3. Receiver & Total Loss Calculation")
    
    col_dec1, col_dec2, col_loss = st.columns([1, 1, 1.5])
    
    degradation = max(0, (15 - snr_db) / 15.0)
    M_hat = M_features + np.random.normal(0, degradation, M_features.shape)
    cross_attn = attn_matrix + np.random.normal(0, degradation*0.3, attn_matrix.shape)
    cross_attn = np.clip(cross_attn, 0, 1)

    with col_dec1:
        st.subheader("Channel Decoder ($C_{\\delta}^{-1}$)")
        st.write(f"Recovered $\mathbf{{\hat{{M}}}}$ `[{B}, {L}, {V}]`")
        fig_M_hat = px.imshow(M_hat, aspect="auto", color_continuous_scale="viridis")
        fig_M_hat.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=300)
        st.plotly_chart(fig_M_hat, use_container_width=True)

    with col_dec2:
        st.subheader("Semantic Decoder ($S_{\\chi}^{-1}$)")
        st.write("Cross-Attention $\mathbf{\hat{M}}$ to Token Probs")
        fig_cross = px.imshow(cross_attn, x=demo_words, y=demo_words, color_continuous_scale="teal")
        fig_cross.update_layout(margin=dict(l=0, r=0, t=0, b=0), height=300)
        st.plotly_chart(fig_cross, use_container_width=True)

    with col_loss:
        st.subheader("Dual-Objective Loss Engine")
        
        # Calculate Mock Loss Values
        loss_ce = max(0.1, 5.0 - (snr_db * 0.3)) # CE goes down as SNR goes up
        loss_mi = np.mean(joint_scores[-5:]) - np.log(np.mean(np.exp(marginal_scores[-5:])))
        total_loss = loss_ce - (lam * loss_mi)

        st.latex(r"\mathcal{L}_{total} = \mathcal{L}_{CE}(S, \hat{S}) - \lambda \mathcal{L}_{MI}(X, Y)")
        
        st.markdown(f"""
        **Current Batch Backpropagation:**
        * **Cross-Entropy Loss ($\mathcal{{L}}_{{CE}}$):** `{loss_ce:.4f}` *(Measures word prediction error)*
        * **Mutual Information ($\mathcal{{L}}_{{MI}}$):** `{loss_mi:.4f}` *(Measures surviving channel capacity)*
        * **Lambda ($\lambda$):** `{lam:.2f}`
        
        ### **Total Loss Computed:** `{total_loss:.4f}`
        """)
        st.progress(max(0, min(100, int((loss_ce / 5.0) * 100))), text="Cross-Entropy Gradient Magnitude")

    st.divider()

    # ==========================================
    # STEP 4: FINAL METRICS & BER COMPARISON
    # ==========================================
    st.header("4. Performance Metrics: DeepSC vs. Traditional")
    
    # Logic for final outputs based on SNR
    if snr_db > 8:
        recovered = demo_sentence
        bleu = 1.0; sim = 1.0; trad_ber = 1e-5; trad_bleu = 1.0
    elif snr_db > 2:
        recovered = "It is an essential step towards our principles for all passengers."
        bleu = 0.65; sim = 0.92; trad_ber = 0.05; trad_bleu = 0.4
    elif snr_db > -4:
        recovered = "It is an essential way towards equal rights for people."
        bleu = 0.40; sim = 0.85; trad_ber = 0.15; trad_bleu = 0.0
    else:
        recovered = "It is essential way towards rights people."
        bleu = 0.15; sim = 0.60; trad_ber = 0.30; trad_bleu = 0.0

    st.markdown(f"**Target:** {demo_sentence}")
    st.markdown(f"**Recovered ($\mathbf{{\hat{{S}}}}$):** :green[{recovered}]" if snr_db > 2 else f"**Recovered ($\mathbf{{\hat{{S}}}}$):** :orange[{recovered}]")

    # Metrics Table
    metrics_data = {
        "Metric": ["Semantic Similarity (BERT)", "Syntactic BLEU Score", "Bit Error Rate (BER)"],
        "DeepSC (Proposed)": [f"{sim:.2f} (Meaning Preserved)", f"{bleu:.2f} ", "N/A (Symbol-level)"],
        "Huffman + Turbo (64-QAM)": [f"{1.0 if trad_bleu==1 else 0.1:.2f} ", f"{trad_bleu:.2f}", f"{trad_ber:.4f} "]
    }
    df_metrics = pd.DataFrame(metrics_data)
    
    st.table(df_metrics.set_index("Metric"))
