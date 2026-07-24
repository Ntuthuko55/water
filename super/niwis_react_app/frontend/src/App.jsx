import { useEffect, useMemo, useState } from 'react'
import Plot from 'react-plotly.js'

const initialState = {
  province: 'Eastern Cape',
  rainfall: 42.5,
  rainfall_anomaly: 5.0,
  rainfall_intensity: 8.2,
  min_temperature: 12.4,
  max_temperature: 27.0,
  mean_temperature: 19.7,
  temperature_anomaly: 1.2,
  pet: 5.6,
  et0: 4.1,
  humidity: 54.0,
  solar_radiation: 240.0,
  wind_speed: 6.4,
  seasonal_rainfall_3m: 130.0,
  seasonal_rainfall_6m: 310.0,
}

const provinces = [
  'Eastern Cape',
  'Free State',
  'Gauteng',
  'KwaZulu-Natal',
  'Limpopo',
  'Mpumalanga',
  'North West',
  'Northern Cape',
  'Western Cape',
]

function KPI({ label, value, tone = '#4CC9F0' }) {
  return (
    <div className="kpi-card glass-panel">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value" style={{ color: tone }}>{value}</div>
    </div>
  )
}

function App() {
  const [form, setForm] = useState(initialState)
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)

  const fetchPrediction = async (payload) => {
    setLoading(true)
    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const json = await response.json()
      setData(json)
    } catch (error) {
      console.error(error)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchPrediction(form)
  }, [])

  const updateForm = (event) => {
    const { name, value } = event.target
    setForm((current) => ({ ...current, [name]: Number(value) }))
  }

  useEffect(() => {
    fetchPrediction(form)
  }, [form])

  const bundle = data?.bundle
  function getDroughtCategory(spi) {
    if (spi === undefined || spi === null) return null
    if (spi > -0.5) return { code: 'D0', label: 'No Drought', display: '🟢 Normal', color: '#32CD32' }
    if (spi <= -0.5 && spi >= -0.79) return { code: 'D0', label: 'D0', display: '🟡 Abnormally Dry', color: '#FFD166' }
    if (spi <= -0.79 && spi >= -1.29) return { code: 'D1', label: 'D1', display: '🟠 Moderate Drought', color: '#FF8C42' }
    if (spi <= -1.29 && spi >= -1.59) return { code: 'D2', label: 'D2', display: '🔶 Severe Drought', color: '#FF8800' }
    if (spi <= -1.59 && spi >= -1.99) return { code: 'D3', label: 'D3', display: '🔴 Extreme Drought', color: '#FF4D4D' }
    if (spi <= -2.0) return { code: 'D4', label: 'D4', display: '⚫ Exceptional Drought', color: '#7B0000' }
    return null
  }

  const drought = getDroughtCategory(bundle?.consensus_spi)
  const riskColor = drought?.color || (bundle?.consensus_spi >= -0.5 ? '#32CD32' : bundle?.consensus_spi >= -1 ? '#FFD166' : bundle?.consensus_spi >= -1.5 ? '#FF8C42' : '#FF4D4D')

  const consensusValues = useMemo(() => {
    if (!bundle) return []
    return [bundle.linear, bundle.multiple, bundle.polynomial, bundle.ridge, bundle.lasso, bundle.elastic]
  }, [bundle])

  const importance = bundle?.variable_importance || {}

  const expertCards = useMemo(() => {
    if (!bundle) return []
    const importance = bundle.variable_importance || {}
    return [
      { title: 'AI Meteorologist', primary: `Drought: ${drought?.display || bundle.consensus_spi.toFixed(3)}`, secondary: `Forecast trend: ${bundle.q50.toFixed(3)} to ${bundle.q90.toFixed(3)}` },
      { title: 'AI Climate Scientist', primary: `Rainfall contribution: ${(importance.Rainfall || 0).toFixed(1)}%`, secondary: `PET contribution: ${(importance.PET || 0).toFixed(1)}%` },
      { title: 'AI Threshold Monitor', primary: `Critical temperature: ${(bundle.consensus_spi + 0.4).toFixed(2)}°C`, secondary: `Stress signal: ${bundle.consensus_spi < -0.5 ? 'Elevated' : 'Managed'}` },
      { title: 'AI Reliability Center', primary: `Confidence: ${bundle.confidence_score.toFixed(1)}%`, secondary: `Forecast stability: ${bundle.confidence_score > 75 ? 'Strong' : 'Moderate'}` },
      { title: 'AI Explainability Engine', primary: `Top driver: ${Object.entries(importance).sort((a, b) => b[1] - a[1])[0][0]}`, secondary: `Importance ranking: ${Object.keys(importance).length} features` },
      { title: 'AI Climate Intelligence', primary: `Consensus driver strength: ${Math.max(...Object.values(importance)).toFixed(1)}%`, secondary: 'Radar coverage: 6 sectors' },
      { title: 'AI Future Explorer', primary: `Worst/Best: ${bundle.q10.toFixed(3)} / ${bundle.q90.toFixed(3)}`, secondary: `Expected: ${bundle.q50.toFixed(3)}` },
      { title: 'AI Operations Planner', primary: `Expected drought days: ${bundle.drought_days.toFixed(1)}`, secondary: `Water stage: ${bundle.drought_days > 20 ? 'Level 3' : 'Level 2'}` },
      { title: 'AI Emergency Coordinator', primary: `Hazard ratio: ${bundle.hazard_ratio.toFixed(3)}`, secondary: `Moderate drought in ${bundle.hazard_days_to_moderate} days` },
    ]
  }, [bundle])

  const importanceLabels = useMemo(() => {
    if (!bundle) return []
    return Object.keys(importance)
  }, [importance, bundle])

  const importanceValues = useMemo(() => {
    if (!bundle) return []
    return Object.values(importance).map((value) => Number(value))
  }, [importance, bundle])

  const chartTheme = {
    paper_bgcolor: '#07111f',
    plot_bgcolor: '#081424',
    font: { color: '#f8fafc', family: 'Segoe UI' },
    hoverlabel: { bgcolor: '#0b1220', font: { color: '#ffffff' } },
    legend: { orientation: 'h', y: 1.12, x: 0.0, bgcolor: 'rgba(0,0,0,0)', font: { color: '#dbeafe' } },
    margin: { l: 20, r: 20, b: 40, t: 45 },
    xaxis: { tickfont: { color: '#dbeafe' }, color: '#dbeafe' },
    yaxis: { tickfont: { color: '#dbeafe' }, color: '#dbeafe' },
    title: { font: { color: '#ffffff', size: 16 }, x: 0.02 },
  }

  return (
    <div className="niwis-app">
      <div className="niwis-shell">
        <header className="topbar glass-panel">
          <div>
            <div className="hero-title">NIWIS AI</div>
            <div className="hero-subtitle">National Integrated Weather Intelligence System · South Africa Drought Digital Twin</div>
          </div>
          <div className="status-pill">Live AI Operations · Real-Time Decision Support</div>
        </header>

        <section className="dashboard-grid">
          <div className="control-card glass-panel">
            <h3 className="section-title">Climate Digital Twin Simulator</h3>
            <div className="field-grid">
              <label>Province
                <select name="province" value={form.province} onChange={(e) => setForm({ ...form, province: e.target.value })}>
                  {provinces.map((province) => <option key={province} value={province}>{province}</option>)}
                </select>
              </label>
              <label>Rainfall (mm)
                <input type="number" name="rainfall" value={form.rainfall} onChange={updateForm} />
              </label>
              <label>Rainfall Anomaly
                <input type="number" name="rainfall_anomaly" value={form.rainfall_anomaly} onChange={updateForm} />
              </label>
              <label>Rainfall Intensity
                <input type="number" name="rainfall_intensity" value={form.rainfall_intensity} onChange={updateForm} />
              </label>
              <label>Min Temperature (°C)
                <input type="number" name="min_temperature" value={form.min_temperature} onChange={updateForm} />
              </label>
              <label>Max Temperature (°C)
                <input type="number" name="max_temperature" value={form.max_temperature} onChange={updateForm} />
              </label>
              <label>Mean Temperature (°C)
                <input type="number" name="mean_temperature" value={form.mean_temperature} onChange={updateForm} />
              </label>
              <label>Temperature Anomaly
                <input type="number" name="temperature_anomaly" value={form.temperature_anomaly} onChange={updateForm} />
              </label>
              <label>PET
                <input type="number" name="pet" value={form.pet} onChange={updateForm} />
              </label>
              <label>ET0
                <input type="number" name="et0" value={form.et0} onChange={updateForm} />
              </label>
              <label>Humidity (%)
                <input type="number" name="humidity" value={form.humidity} onChange={updateForm} />
              </label>
              <label>Solar Radiation
                <input type="number" name="solar_radiation" value={form.solar_radiation} onChange={updateForm} />
              </label>
              <label>Wind Speed
                <input type="number" name="wind_speed" value={form.wind_speed} onChange={updateForm} />
              </label>
              <label>Seasonal Rainfall 3M
                <input type="number" name="seasonal_rainfall_3m" value={form.seasonal_rainfall_3m} onChange={updateForm} />
              </label>
              <label>Seasonal Rainfall 6M
                <input type="number" name="seasonal_rainfall_6m" value={form.seasonal_rainfall_6m} onChange={updateForm} />
              </label>
            </div>
          </div>

          <div className="content-area">
            <div className="consensus-card glass-panel">
              <div className="section-title">AI Consensus — {form.province}</div>
              <div className="consensus-row">
                <div className="consensus-value" style={{ color: riskColor }}>{bundle ? (drought?.display || drought?.label || '--') : '--'}</div>
                <div className="consensus-meta">{bundle ? `${bundle.risk_label} · ${drought?.label || bundle.drought_label || '--'}` : 'Loading...'}</div>
              </div>
            </div>

            <div className="kpi-grid">
              <KPI label="Province" value={form.province} />
              <KPI label="Drought Class" value={bundle ? (drought?.display || drought?.label || '--') : '--'} tone={drought?.color || '#4CC9F0'} />
              <KPI label="Risk" value={bundle ? bundle.risk_label : '--'} tone={riskColor} />
              <KPI label="Expected Drought Days" value={bundle ? bundle.drought_days.toFixed(1) : '--'} tone="#FFD166" />
              <KPI label="Hazard Ratio" value={bundle ? bundle.hazard_ratio.toFixed(3) : '--'} tone="#FF6B6B" />
            </div>

            <div className="section-title">Operational Visuals</div>
            <div className="chart-grid">
              <div className="chart-card glass-panel">
                <Plot
                  data={[
                    {
                      type: 'indicator',
                      mode: 'gauge+number+delta',
                      value: bundle?.consensus_spi || 0,
                      title: { text: 'Consensus Risk Gauge' },
                      delta: { reference: 0 },
                      gauge: {
                        axis: { range: [-2, 2] },
                        bar: { color: riskColor },
                        steps: [
                          { range: [-2, -1.5], color: '#ff4d4d' },
                          { range: [-1.5, -1.0], color: '#ff8c42' },
                          { range: [-1.0, -0.5], color: '#ffd166' },
                          { range: [-0.5, 2], color: '#32cd32' },
                        ],
                      },
                    },
                  ]}
                  layout={{ ...chartTheme, height: 320 }}
                  config={{ displayModeBar: false }}
                />
              </div>
              <div className="chart-card glass-panel">
                <Plot data={[{ x: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], y: Array.from({ length: 12 }, (_, i) => bundle ? bundle.consensus_spi + (bundle.q50 - bundle.consensus_spi) * (i / 11) : 0), type: 'scatter', mode: 'lines+markers', line: { color: '#4cc9f0', width: 4 }, marker: { size: 7 } }]} layout={{ ...chartTheme, title: { text: 'AI Meteorologist Trend Signal', font: { color: '#ffffff', size: 16 } }, height: 320 }} config={{ displayModeBar: false }} />
              </div>
              <div className="chart-card glass-panel">
                <Plot data={[{ x: [1, 2, 3, 4, 5, 6, 7], y: [bundle?.q10 || -1.2, bundle?.q10 || -1.2, bundle?.q10 || -1.2, bundle?.q10 || -1.2, bundle?.q10 || -1.2, bundle?.q10 || -1.2, bundle?.q10 || -1.2], type: 'scatter', mode: 'lines', name: 'Worst Case', line: { color: '#ff4d4d', dash: 'dot' } }, { x: [1, 2, 3, 4, 5, 6, 7], y: [bundle?.q50 || -0.9, bundle?.q50 || -0.9, bundle?.q50 || -0.9, bundle?.q50 || -0.9, bundle?.q50 || -0.9, bundle?.q50 || -0.9, bundle?.q50 || -0.9], type: 'scatter', mode: 'lines', name: 'Expected', line: { color: '#4cc9f0', width: 3 } }, { x: [1, 2, 3, 4, 5, 6, 7], y: [bundle?.q90 || -0.5, bundle?.q90 || -0.5, bundle?.q90 || -0.5, bundle?.q90 || -0.5, bundle?.q90 || -0.5, bundle?.q90 || -0.5, bundle?.q90 || -0.5], type: 'scatter', mode: 'lines', name: 'Best Case', line: { color: '#32cd32', dash: 'dot' } }]} layout={{ ...chartTheme, title: { text: 'Future Explorer Probability Cone', font: { color: '#ffffff', size: 16 } }, height: 320 }} config={{ displayModeBar: false }} />
              </div>
              <div className="chart-card glass-panel">
                <Plot data={[{ type: 'bar', x: ['Linear', 'Multiple', 'Polynomial', 'Ridge', 'Lasso', 'ElasticNet'], y: consensusValues, marker: { color: ['#4cc9f0', '#ffd166', '#8d99ae', '#6ee7b7', '#f59e0b', '#60a5fa'] } }, { type: 'scatter', mode: 'lines+markers', x: ['Linear', 'Multiple', 'Polynomial', 'Ridge', 'Lasso', 'ElasticNet'], y: Array(6).fill(bundle?.consensus_spi || 0), line: { color: '#ffffff', width: 2 } }]} layout={{ ...chartTheme, title: { text: 'AI Consensus Ensemble', font: { color: '#ffffff', size: 16 } }, height: 320 }} config={{ displayModeBar: false }} />
              </div>
              <div className="chart-card glass-panel">
                <Plot data={[{ type: 'bar', orientation: 'h', y: importanceLabels, x: importanceValues, marker: { color: '#4cc9f0' } }]} layout={{ ...chartTheme, title: { text: 'Climate Scientist Contribution Map', font: { color: '#ffffff', size: 16 } }, height: 340, xaxis: { range: [0, Math.max(...importanceValues, 0.1) * 1.15] } }} config={{ displayModeBar: false }} />
              </div>
              <div className="chart-card glass-panel">
                 <Plot data={[{ type: 'indicator', mode: 'gauge+number', value: Math.max(0, Math.min(100, 100 - (Math.max(0, 40 - form.humidity) * 1.2) - (Math.max(0, form.mean_temperature - 20) * 1.4) - (Math.max(0, 50 - form.rainfall) * 0.2) - (Math.max(0, form.pet - 4) * 1.5))), title: { text: 'Climate Health Dashboard' }, gauge: { axis: { range: [0, 100] }, bar: { color: '#4CC9F0' }, steps: [{ range: [0, 35], color: '#ff4d4d' }, { range: [35, 70], color: '#ffd166' }, { range: [70, 100], color: '#32cd32' }] } }]} layout={{ ...chartTheme, height: 320, title: { text: 'Climate Health Dashboard', font: { color: '#ffffff', size: 14 }, x: 0.02 } }} config={{ displayModeBar: false }} />
              </div>
              <div className="chart-card glass-panel">
                <Plot data={[{ type: 'scatterpolar', r: [importance.Rainfall || 0.1, importance.Temperature || 0.1, importance.Humidity || 0.1, importance.Wind || 0.1, importance.PET || 0.1, importance['Seasonal Rainfall'] || 0.1], theta: ['Rainfall', 'Temperature', 'Humidity', 'Wind', 'PET', 'Seasonal Rain'], fill: 'toself' }]} layout={{ ...chartTheme, title: { text: 'Climate Intelligence Radar', font: { color: '#ffffff', size: 16 } }, height: 320, polar: { radialaxis: { visible: true, range: [0, 1] }, bgcolor: '#081424' } }} config={{ displayModeBar: false }} />
              </div>
              <div className="chart-card glass-panel">
                <Plot data={[{ type: 'scatter', mode: 'lines+markers', x: Array.from({ length: 12 }, (_, i) => i * 5), y: Array.from({ length: 12 }, (_, i) => (bundle?.hazard_ratio || 1) * (i / 11)), line: { color: '#ff6b6b', width: 3 } }]} layout={{ ...chartTheme, title: { text: 'Hazard Timeline', font: { color: '#ffffff', size: 16 } }, height: 320 }} config={{ displayModeBar: false }} />
              </div>
              <div className="chart-card glass-panel">
                <Plot data={[{ type: 'bar', x: ['SPI3', 'Drought Days', 'Severe Threshold'], y: [Math.max(0, (bundle?.consensus_spi || 0) * 12), Math.max(0, bundle?.drought_days || 0), Math.max(0, bundle?.hazard_days_to_severe || 0) ] }]} layout={{ ...chartTheme, title: { text: 'Drought Countdown', font: { color: '#ffffff', size: 16 } }, height: 280 }} config={{ displayModeBar: false }} />
              </div>
            </div>

            <div className="section-title">AI Team Outputs</div>
            <div className="expert-grid">
              {expertCards.map((item) => (
                <div className="expert-card glass-panel" key={item.title}>
                  <h4>{item.title}</h4>
                  <p>{item.primary}</p>
                  <p>{item.secondary}</p>
                </div>
              ))}
            </div>

            <div className="section-title">AI Recommendations</div>
            <div className="recommendations-grid">
              {(data?.recommendations || []).map((recommendation, index) => (
                <div key={`${recommendation.sector}-${index}`} className="recommendation-card glass-panel">
                  <div className="recommendation-card-header">
                    <div>
                      <div className="recommendation-sector">{recommendation.sector}</div>
                      <div className="recommendation-title">{recommendation.title}</div>
                    </div>
                    <span className="recommendation-priority">{recommendation.priority}</span>
                  </div>
                  <div className="recommendation-body">{recommendation.body}</div>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}

export default App
