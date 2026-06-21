"""
API de Otimização de Abate
==========================
Utiliza FastAPI para processar os cálculos via NumPy e expõe uma interface
estática em HTML/JS com Plotly para iteração do cliente.

Rodar:
    uvicorn api_abate:app --host 0.0.0.0 --port 8001
"""

from __future__ import annotations
import os

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Otimização de Abate API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# --- CARREGAMENTO E PRÉ-PROCESSAMENTO GLOBAL ---
# Carregamos os dados e calculamos o ajuste do MMQ na inicialização,
# pois a base de dados é fixa. Apenas o cálculo de lucro será refeito a cada requisição.

ARQUIVO_DADOS = "BaseDados.csv"

try:
    df = pd.read_csv(ARQUIVO_DADOS)
    t_data = df["t"].values
    M_data = df["M"].values
    R_data = df["R"].values

    # Ajustes polinomiais (grau 2) via MMQ
    coef_m = np.polyfit(t_data, M_data, 2)
    coef_r = np.polyfit(t_data, R_data, 2)
    massa_ajustada = np.poly1d(coef_m)
    racao_ajustada = np.poly1d(coef_r)

    # Vetores para plotagem suave
    t_fino = np.linspace(t_data.min(), t_data.max(), 200)
    t_futuro = np.linspace(t_data.min(), t_data.max() + 20, 600)

    # Projeções calculadas uma única vez
    M_fit = massa_ajustada(t_fino)
    R_fit = racao_ajustada(t_fino)
    M_futuro = massa_ajustada(t_futuro)
    R_futuro = racao_ajustada(t_futuro)

    DADOS_CARREGADOS = True
except Exception as e:
    DADOS_CARREGADOS = False
    ERRO_CARREGAMENTO = str(e)


class PedidoCalculo(BaseModel):
    preco_massa: float = Field(..., ge=0, description="Preço da massa em R$/kg")
    preco_racao: float = Field(..., ge=0, description="Custo da ração em R$/ton")


@app.get("/api/health")
def health():
    if not DADOS_CARREGADOS:
        return {"status": "error", "detail": ERRO_CARREGAMENTO}
    return {"status": "ok"}


@app.post("/api/otimizar")
def calcular_abate(p: PedidoCalculo):
    if not DADOS_CARREGADOS:
        raise HTTPException(status_code=500, detail=f"Erro na base de dados: {ERRO_CARREGAMENTO}")

    # Cálculo vetorizado da curva de lucro
    L_futuro = (p.preco_massa * M_futuro) - (p.preco_racao * R_futuro)
    
    idx_otimo = int(np.argmax(L_futuro))
    t_otimo = float(t_futuro[idx_otimo])
    lucro_otimo = float(L_futuro[idx_otimo])

    return {
        "otimo": {
            "t": t_otimo,
            "lucro": lucro_otimo
        },
        "grafico_ajustes": {
            "t_obs": t_data.tolist(),
            "M_obs": M_data.tolist(),
            "R_obs": R_data.tolist(),
            "t_fino": t_fino.tolist(),
            "M_fit": M_fit.tolist(),
            "R_fit": R_fit.tolist()
        },
        "grafico_lucro": {
            "t_futuro": t_futuro.tolist(),
            "L": L_futuro.tolist(),
            "t_max_dados": float(t_data.max())
        }
    }


PAGINA_HTML = """
<!doctype html>
<html lang="pt-br">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Otimização de Abate - MathWork Solutions</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { font-family: system-ui, sans-serif; max-width: 900px; margin: 30px auto;
         padding: 0 16px; background: #0f1115; color: #e6e1d6; }
  h1 { font-weight: 600; margin-bottom: 5px; }
  p { color: #9a948a; margin-top: 0; }
  label { display:block; margin: 10px 0 4px; font-size: 14px; color:#9a948a; }
  input { width: 100%; padding: 10px; background:#1a1d23; border:1px solid #2a2e36;
         color:#e6e1d6; border-radius:4px; box-sizing:border-box; font-size: 14px; }
  button { margin-top:16px; padding:12px 24px; background:#c2a15c; color:#0f1115;
         border:0; border-radius:4px; font-weight:bold; cursor:pointer; font-size: 14px; transition: 0.2s;}
  button:hover { background: #d4b36d; }
  .row { display:flex; gap:16px; } .row > div { flex:1; }
  .card { background:#1a1d23; border:1px solid #2a2e36; border-radius:6px; padding:20px; margin-top:20px; display: flex; gap: 40px; }
  .metric { display:inline-block; }
  .metric b { color:#c2a15c; font-size:28px; } .metric span { display:block; font-size:12px; color:#9a948a; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 4px; }
  #status { margin-top:12px; color:#c2a15c; font-size:13px; font-weight: bold; }
  .plot-container { margin-top:20px; }
</style>
</head>
<body>
  <h1>Otimização de Abate <span style="color:#c2a15c">Aplicada</span></h1>
  <p>Modelo operacional de maximização de lucros via projeção por MMQ.</p>

  <div class="card" style="display: block; gap: 0;">
      <div class="row">
        <div>
          <label>Preço da Massa (R$/kg)</label>
          <input id="preco_massa" type="number" step="0.5" value="8.0">
        </div>
        <div>
          <label>Custo da Ração (R$/ton)</label>
          <input id="preco_racao" type="number" step="0.1" value="0.5">
        </div>
      </div>
      <button onclick="calcular()">Otimizar Operação</button>
      <div id="status"></div>
  </div>

  <div id="resultado" style="display:none">
    <div class="card" id="metricas"></div>
    <div class="plot-container" id="g_lucro"></div>
    <div class="row">
        <div class="plot-container" id="g_massa"></div>
        <div class="plot-container" id="g_racao"></div>
    </div>
  </div>

<script>
async function calcular() {
  const status = document.getElementById('status');
  status.textContent = 'Processando matrizes...';
  
  const body = {
    preco_massa: parseFloat(document.getElementById('preco_massa').value),
    preco_racao: parseFloat(document.getElementById('preco_racao').value)
  };

  try {
    const r = await fetch('/api/otimizar', {
      method: 'POST', 
      headers: {'Content-Type': 'application/json'}, 
      body: JSON.stringify(body)
    });
    
    if (!r.ok) { 
        const e = await r.json(); 
        throw new Error(e.detail || r.status); 
    }
    
    const d = await r.json();
    render(d);
    status.textContent = '';
  } catch (e) { 
    status.textContent = 'Erro: ' + e.message; 
  }
}

function render(d) {
  document.getElementById('resultado').style.display = 'block';
  
  // Renderiza Métricas Principais
  document.getElementById('metricas').innerHTML =
    metric('Período Ideal de Abate (t)', d.otimo.t.toFixed(2)) +
    metric('Lucro Estimado no Ótimo', 'R$ ' + d.otimo.lucro.toLocaleString('pt-BR', {minimumFractionDigits: 2, maximumFractionDigits: 2}));

  const dark = {paper_bgcolor:'#1a1d23', plot_bgcolor:'#1a1d23', font:{color:'#e6e1d6'}, margin:{t:50,r:20,b:40,l:50}};
  
  // Gráfico de Lucro
  Plotly.newPlot('g_lucro', [
    { x: d.grafico_lucro.t_futuro, y: d.grafico_lucro.L, mode: 'lines', line: {color: '#3498db', width: 2}, name: 'Lucro Estimado L(t)' },
    { x: [d.otimo.t], y: [d.otimo.lucro], mode: 'markers', marker: {color: '#e74c3c', size: 10}, name: 'Ótimo' }
  ], {
    ...dark, 
    title: 'Curva de Lucro x Período', 
    xaxis: {title: 'Período (t)'}, 
    yaxis: {title: 'Lucro (R$)'},
    shapes: [
        { type: 'line', x0: d.otimo.t, x1: d.otimo.t, y0: 0, y1: 1, yref: 'paper', line: {color: '#7f8c8d', dash: 'dash', width: 1} },
        { type: 'line', x0: d.grafico_lucro.t_max_dados, x1: d.grafico_lucro.t_max_dados, y0: 0, y1: 1, yref: 'paper', line: {color: '#95a5a6', dash: 'dot', width: 1} }
    ],
    annotations: [{ x: d.grafico_lucro.t_max_dados, y: 1.05, yref: 'paper', text: 'Fim dos Dados', showarrow: false, font: {size: 10, color: '#95a5a6'} }]
  });

  // Gráfico Massa
  Plotly.newPlot('g_massa', [
    { x: d.grafico_ajustes.t_obs, y: d.grafico_ajustes.M_obs, mode: 'markers', marker: {color: '#2ecc71'}, name: 'Dados' },
    { x: d.grafico_ajustes.t_fino, y: d.grafico_ajustes.M_fit, mode: 'lines', line: {color: '#27ae60'}, name: 'Ajuste MMQ' }
  ], { ...dark, title: 'Ganho de Massa', xaxis: {title: 'Período (t)'}, yaxis: {title: 'Massa'} });

  // Gráfico Ração
  Plotly.newPlot('g_racao', [
    { x: d.grafico_ajustes.t_obs, y: d.grafico_ajustes.R_obs, mode: 'markers', marker: {color: '#e67e22'}, name: 'Dados' },
    { x: d.grafico_ajustes.t_fino, y: d.grafico_ajustes.R_fit, mode: 'lines', line: {color: '#d35400'}, name: 'Ajuste MMQ' }
  ], { ...dark, title: 'Consumo de Ração', xaxis: {title: 'Período (t)'}, yaxis: {title: 'Ração'} });
}

function metric(label, val) { 
    return '<div class="metric"><b>'+val+'</b><span>'+label+'</span></div>'; 
}

// Já calcula automaticamente com os dados padrão ao carregar
window.onload = calcular;
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def home():
    return PAGINA_HTML
