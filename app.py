import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

def simulate(I=10, gNa=120.0, gK=36.0, T=50, dt=0.01):
    t = np.arange(0, T, dt)
    C, gL = 1.0, 0.3
    ENa, EK, EL = 50.0, -77.0, -54.387

    a_m = lambda V: 0.1*(V+40)/(1-np.exp(-(V+40)/10))
    b_m = lambda V: 4*np.exp(-(V+65)/18)
    a_h = lambda V: 0.07*np.exp(-(V+65)/20)
    b_h = lambda V: 1/(1+np.exp(-(V+35)/10))
    a_n = lambda V: 0.01*(V+55)/(1-np.exp(-(V+55)/10))
    b_n = lambda V: 0.125*np.exp(-(V+65)/80)

    I_ext = np.where((t > 5) & (t < 30), I, 0.0)
    V = -65.0
    m = a_m(V)/(a_m(V)+b_m(V))
    h = a_h(V)/(a_h(V)+b_h(V))
    n = a_n(V)/(a_n(V)+b_n(V))

    trace = []
    for i in range(len(t)):
        I_Na = gNa * m**3 * h * (V - ENa)
        I_K  = gK  * n**4 * (V - EK)
        I_L  = gL  * (V - EL)
        V += dt * (I_ext[i] - I_Na - I_K - I_L) / C
        m += dt * (a_m(V)*(1-m) - b_m(V)*m)
        h += dt * (a_h(V)*(1-h) - b_h(V)*h)
        n += dt * (a_n(V)*(1-n) - b_n(V)*n)
        trace.append(V)
    return t, np.array(trace)

st.title("Hodgkin-Huxley Neuron Simulator")
st.write("Change the stimulus and ion channel strength to see how an action potential changes.")

I = st.slider("Stimulus current (µA/cm²)", 0.0, 30.0, 10.0)
gNa = st.slider("Na⁺ channel conductance (0 = blocked, like TTX)", 0.0, 120.0, 120.0)
gK = st.slider("K⁺ channel conductance", 0.0, 36.0, 36.0)

t, v = simulate(I=I, gNa=gNa, gK=gK)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t, v)
ax.set_xlabel("Time (ms)")
ax.set_ylabel("Membrane potential (mV)")
ax.set_ylim(-90, 60)
st.pyplot(fig)