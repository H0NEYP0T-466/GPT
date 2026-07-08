import { useState } from 'react'
import './App.css'

function App() {
  const [response, setResponse] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [tokensInput, setTokensInput] = useState<string>("500")
  const [prompt, setPrompt] = useState("")
  const [temperature, setTemperature] = useState(0.8)

  const handleGenerate = async () => {
    setLoading(true)
    setError(null)
    setResponse(null)
    const tokens = Math.max(1, parseInt(tokensInput) || 500)
    try {
      const params = new URLSearchParams({
        tokens: String(tokens),
        prompt,
        temperature: String(temperature),
      })
      const res = await fetch(`http://localhost:8010/generate?${params}`)
      if (!res.ok) throw new Error(`Server error: ${res.status}`)
      const data = await res.json()
      const formatted = data.text.replace(/\\n/g, '\n')
      setResponse(formatted)
    } catch (err: any) {
      setError(err.message || 'Failed to generate')
    } finally {
      setLoading(false)
    }
  }

  const renderResponse = (text: string) => {
    return text.split('\n').map((line, i) => (
      <span key={i}>
        {line}
        {i < text.split('\n').length - 1 && <br />}
      </span>
    ))
  }

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <span className="logo-mark">✦</span>
            <span className="logo-text">GPT</span>
          </div>
          <span className="badge">Text Generator</span>
        </div>
      </header>

      <main className="main">
        <section className="hero">
          <h1 className="hero-title">Generate Text</h1>
          <p className="hero-subtitle">
            Provide a prompt and the model will continue from it.
          </p>
        </section>

        <section className="controls-section">
          <div className="prompt-input-group">
            <label className="prompt-label" htmlFor="prompt-input">
              Prompt
            </label>
            <textarea
              id="prompt-input"
              className="prompt-input"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Enter a prompt to start generation from..."
              rows={4}
            />
          </div>

          <div className="bottom-controls">
            <div className="tokens-input-group">
              <label className="tokens-label" htmlFor="tokens-input">
                Max Tokens
              </label>
              <input
                id="tokens-input"
                type="number"
                className="tokens-input"
                value={tokensInput}
                onChange={(e) => setTokensInput(e.target.value)}
                min="1"
                max="4096"
                placeholder="500"
              />
            </div>

            <div className="temperature-group">
              <label className="tokens-label" htmlFor="temperature-input">
                Temperature: {temperature.toFixed(1)}
              </label>
              <input
                id="temperature-input"
                type="range"
                className="temperature-input"
                value={temperature}
                onChange={(e) => setTemperature(parseFloat(e.target.value))}
                min="0.1"
                max="2.0"
                step="0.1"
              />
            </div>
          </div>

          <button
            className={`generate-btn ${loading ? 'loading' : ''}`}
            onClick={handleGenerate}
            disabled={loading}
          >
            {loading ? (
              <span className="btn-content">
                <span className="spinner"></span>
                Generating...
              </span>
            ) : (
              <span className="btn-content">
                <span className="btn-icon">✦</span>
                Generate Text
              </span>
            )}
          </button>
        </section>

        {error && (
          <div className="error-box">
            <span className="error-icon">⚠</span>
            <span>{error}</span>
          </div>
        )}

        {response && (
          <div className="response-card">
            <div className="response-header">
              <span className="response-dot"></span>
              <span className="response-label">Generated Text</span>
              <span className="response-meta">{tokensInput || 500} tokens max</span>
            </div>
            <div className="response-body">
              {renderResponse(response)}
            </div>
          </div>
        )}
      </main>

      <footer className="footer">
        <span>Powered by your custom GPT model</span>
      </footer>
    </div>
  )
}

export default App
